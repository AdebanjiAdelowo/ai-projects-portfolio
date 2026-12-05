"""External retrieval evaluation on TREC 2017 LiveQA-Med with MedQuAD relevance judgments.

Data (CC BY 4.0, not committed; clone and pass the paths):
  git clone https://github.com/abachaa/MedQuAD
  git clone https://github.com/abachaa/LiveQA_MedicalTask_TREC2017
  unzip MedQuAD/QA-TestSet-LiveQA-Med-Qrels-2479-Answers.zip -d <qrels-dir>

Queries are the 104 LiveQA consumer health questions (103 have judgments), a
different source from MedQuAD's templated questions, and nothing here is tuned:
BM25 uses fixed k1=1.5, b=0.75. Judgments (Ben Abacha & Demner-Fushman, 2019)
are mapped to grades Excellent=3, Incomplete=2, Related=1, Incorrect=0;
Excellent and Incomplete count as correct (min grade 2) for recall and MRR.

Two protocols, because MedQuAD removed the answers of its three MedlinePlus
subsets (ADAM, Drugs, Herbs) and only the *judged* answers from them are
available. Indexing just those would leak the judgments into the corpus.
  open   BM25 over every answer in the 9 subsets that still ship answers;
         judgments pointing outside that corpus are dropped, and queries left
         with no correct answer are excluded (counts reported).
  pool   per query, re-rank only that query's judged answers (all 11 sources);
         measures ranking quality given the candidates, not retrieval.

Example:
  python scripts/run_liveqa_eval.py --medquad ../data/MedQuAD \
      --liveqa ../data/LiveQA_MedicalTask_TREC2017 --qrels-dir ../data/liveqa_qrels \
      --output results/liveqa_bm25_v1.json
"""
import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from retrieval_baseline import BM25, bootstrap_ci, evaluate, question_fingerprint  # noqa: E402

GRADES = {"4-Excellent": 3, "3-Incomplete": 2, "2-Related": 1, "1-Incorrect": 0}
MIN_GRADE = 2
K = 10
QRELS_NAME = "All-qrels_LiveQAMed2017-TestQuestions_2479_Judged-Answers.txt"
ANSWERS_NAME = "All-2479-Answers-retrieved-from-MedQuAD.csv"
QUESTIONS_XML = "TestDataset/TREC-2017-LiveQA-Medical-Test-Questions-w-summaries.xml"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_head(path):
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], check=True,
                              capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def squash(text):
    return " ".join(str(text).split())


def load_medquad(root, corpus_version="v2"):
    """Return {answer_id: doc} for every non-empty answer, ids as in the qrels.

    Seven CancerGov files (0000013_2.xml, 0000013_2_1.xml ... _6.xml) share the
    document id 0000013_2, so their answers collide on the qrels-style id. v1
    let the last file overwrite the others (34 answers lost, none judged); v2
    keeps the first file's qrels-style id and gives later files their file stem.
    """
    docs = {}
    for xml_path in sorted(Path(root).glob("*/*.xml")):
        document = ET.parse(xml_path).getroot()
        source, doc_id = document.get("source"), document.get("id")
        focus = squash(document.findtext("Focus") or "")
        for pair in document.iter("QAPair"):
            answer = squash(pair.findtext("Answer") or "")
            if not answer:
                continue
            answer_id = f"{source}_{doc_id}_Sec{pair.get('pid')}.txt"
            if corpus_version == "v2" and answer_id in docs:
                answer_id = f"{source}_{xml_path.stem}_Sec{pair.get('pid')}.txt"
                if answer_id in docs:
                    raise ValueError(f"Duplicate MedQuAD answer id {answer_id}")
            docs[answer_id] = {"id": answer_id, "source_id": source,
                               "question": squash(pair.findtext("Question") or ""),
                               "answer": answer, "focus": focus,
                               "qtype": (pair.find("Question").get("qtype") or "").strip()}
    return docs


def parse_csv_answer(text):
    """'Question: ...\\nURL: ...\\nAnswer: ...' -> (question, answer)."""
    match = re.match(r"\s*Question:(.*?)\n\s*URL:.*?\n\s*Answer:(.*)\Z", text, re.S)
    if not match:
        return "", squash(text)
    return squash(match.group(1)), squash(match.group(2))


def load_pool_answers(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return {row["AnswerID"]: parse_csv_answer(row["Answer"]) for row in csv.DictReader(handle)}


def load_qrels(path, conflict_policy="max"):
    """Graded qrels. 168 (question, answer) pairs are judged twice with different
    labels; ``conflict_policy`` keeps the higher ("max") or lower ("min") grade."""
    judged = defaultdict(lambda: defaultdict(list))
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            number, label, answer_id = line.split()
            judged[f"TQ{number}"][answer_id].append(GRADES[label])
    pick = {"max": max, "min": min}[conflict_policy]
    qrels = {q: {a: pick(g) for a, g in answers.items()} for q, answers in judged.items()}
    conflicts = sum(len(set(g)) > 1 for answers in judged.values() for g in answers.values())
    lines = sum(len(g) for answers in judged.values() for g in answers.values())
    return qrels, {"lines": lines, "pairs": sum(len(a) for a in qrels.values()),
                   "conflicting_pairs": conflicts, "conflict_policy": conflict_policy}


def consistent(a, b):
    """Same answer text, allowing the CSV copy to be truncated or close a parenthesis."""
    a, b = a.rstrip(") "), b.rstrip(") ")
    return a == b or a.startswith(b) or b.startswith(a)


def load_questions(path):
    questions = {}
    for item in ET.parse(path).getroot():
        original = item.find("Original-Question")
        subject = squash(original.findtext("SUBJECT") or "")
        message = squash(original.findtext("MESSAGE") or "")
        questions[item.get("qid")] = {
            "original": squash(f"{subject} {message}"),
            "summary": squash(item.findtext("NLM-Summary") or item.findtext("NIST-PARAPHRASE") or ""),
        }
    return questions


def doc_text(question, answer, field):
    return answer if field == "answer" else f"{question} {answer}"


def with_ci(result, n_resamples):
    result = dict(result)
    result["bootstrap_95ci"] = {key: bootstrap_ci([r[key] for r in result["per_query"]], n_resamples)
                                for key in ("recall_at_k", "ndcg_at_k", "mrr_at_k")}
    result["per_query"] = [{k: v for k, v in r.items() if k != "retrieved_ids"}
                           for r in result["per_query"]]
    return result


def build_benchmark(medquad, liveqa, qrels_dir, conflict_policy="max", corpus_version="v2"):
    """Corpus, judged-answer mapping and graded qrels shared by every retriever."""
    medquad_docs = load_medquad(medquad, corpus_version)
    pool_answers = load_pool_answers(Path(qrels_dir) / ANSWERS_NAME)
    qrels, qrels_stats = load_qrels(Path(qrels_dir) / QRELS_NAME, conflict_policy)
    questions = load_questions(Path(liveqa) / QUESTIONS_XML)

    # Qrels ids look like {source}_{doc}_Sec{n}, but for some sources the section
    # numbers do not follow the released XML's pid order, so map each judged
    # answer to the XML answer of the same document whose text it matches.
    by_document = defaultdict(list)
    for doc in medquad_docs.values():
        by_document[doc["id"].rsplit("_Sec", 1)[0]].append(doc)
    alias, mapping = {}, Counter()
    for answer_id, (_, text) in pool_answers.items():
        candidates = by_document.get(answer_id.rsplit("_Sec", 1)[0], [])
        if not candidates:
            mapping["source_not_in_open_corpus"] += 1
            continue
        same_id = medquad_docs.get(answer_id)
        if same_id and consistent(text, same_id["answer"]):
            alias[answer_id] = answer_id
            mapping["matched_by_id"] += 1
            continue
        matches = [d["id"] for d in candidates if consistent(text, d["answer"])]
        if len(matches) == 1:
            alias[answer_id] = matches[0]
            mapping["remapped_by_text"] += 1
        else:
            mapping["unmatched" if not matches else "ambiguous"] += 1
    mapping["target_collisions"] = len(alias) - len(set(alias.values()))
    missing_text = [a for q in qrels.values() for a in q if a not in pool_answers]
    if missing_text:
        raise ValueError(f"{len(missing_text)} judged answers have no text")
    unknown_q = sorted(set(qrels) - set(questions))
    if unknown_q:
        raise ValueError(f"Judgments for unknown questions: {unknown_q[:5]}")

    medquad_q = {question_fingerprint(d["question"]) for d in medquad_docs.values()}
    overlap = {variant: sum(question_fingerprint(q[variant]) in medquad_q for q in questions.values())
               for variant in ("original", "summary")}

    data = {
        "medquad_commit": git_head(medquad), "liveqa_commit": git_head(liveqa),
        "qrels_sha256": sha256(Path(qrels_dir) / QRELS_NAME),
        "answers_csv_sha256": sha256(Path(qrels_dir) / ANSWERS_NAME),
        "questions_xml_sha256": sha256(Path(liveqa) / QUESTIONS_XML),
        "license": "CC BY 4.0 (MedQuAD and LiveQA-Med repositories)",
        "corpus_version": corpus_version,
        "medquad_answers_indexed": len(medquad_docs),
        "medquad_answers_by_source": dict(sorted(Counter(
            d["source_id"] for d in medquad_docs.values()).items())),
        "liveqa_questions": len(questions), "judged_questions": len(qrels),
        "qrels": qrels_stats,
        "judged_answer_mapping_to_open_corpus": dict(mapping),
        "exact_question_overlap_with_medquad": overlap,
    }

    open_questions = {}
    for qid, judged in sorted(qrels.items()):
        in_corpus = {}
        for answer_id, grade in judged.items():
            if answer_id in alias:  # if two judged ids share a target, keep the higher grade
                target = alias[answer_id]
                in_corpus[target] = max(grade, in_corpus.get(target, grade))
        if any(g >= MIN_GRADE for g in in_corpus.values()):
            open_questions[qid] = in_corpus
    data["open_questions_with_correct_answer_in_corpus"] = len(open_questions)
    return {"docs": medquad_docs, "pool_answers": pool_answers, "qrels": qrels,
            "questions": questions, "open_questions": open_questions, "data": data}


def run(medquad, liveqa, qrels_dir, n_resamples=2000, conflict_policy="max", corpus_version="v2"):
    bench = build_benchmark(medquad, liveqa, qrels_dir, conflict_policy, corpus_version)
    medquad_docs, pool_answers, qrels = bench["docs"], bench["pool_answers"], bench["qrels"]
    questions, open_questions = bench["questions"], bench["open_questions"]
    report = {
        "status": "measured", "k": K, "min_grade_correct": MIN_GRADE,
        "grades": GRADES, "bm25": {"k1": 1.5, "b": 0.75, "tuned": False},
        "data": bench["data"], "open": {}, "pool": {},
    }

    for field in ("question_and_answer", "answer"):
        index = BM25([{"id": d["id"], "text": doc_text(d["question"], d["answer"], field)}
                      for d in medquad_docs.values()])
        for variant in ("original", "summary"):
            evaluated = [{"id": qid, "question": questions[qid][variant], "relevance": grades}
                         for qid, grades in open_questions.items()]
            report["open"][f"bm25_{field}__{variant}_query"] = with_ci(
                evaluate(index, evaluated, k=K, min_grade=MIN_GRADE), n_resamples)

    pool_questions = {qid: j for qid, j in sorted(qrels.items())
                      if any(g >= MIN_GRADE for g in j.values())}
    report["data"]["pool_questions_with_correct_answer"] = len(pool_questions)
    for field in ("question_and_answer", "answer"):
        for variant in ("original", "summary"):
            per_query = []
            for qid, judged in pool_questions.items():
                index = BM25([{"id": a, "text": doc_text(*pool_answers[a], field)} for a in judged])
                per_query.extend(evaluate(index, [{"id": qid, "question": questions[qid][variant],
                                                   "relevance": judged}],
                                          k=K, min_grade=MIN_GRADE)["per_query"])
            merged = {"status": "measured", "k": K, "n": len(per_query), "min_grade": MIN_GRADE,
                      "per_query": per_query}
            for key in ("recall_at_k", "ndcg_at_k", "mrr_at_k"):
                merged[f"mean_{key}"] = sum(r[key] for r in per_query) / len(per_query)
            report["pool"][f"bm25_{field}__{variant}_query"] = with_ci(merged, n_resamples)
    # Reference point for the pool protocol: candidates in a fixed arbitrary order.
    per_query = []
    for qid, judged in pool_questions.items():
        order = sorted(judged, key=lambda a: hashlib.sha256(f"{qid}:{a}".encode()).hexdigest())
        fixed = type("Fixed", (), {"search": lambda self, q, k, o=order: [(a, 0) for a in o[:k]]})()
        per_query.extend(evaluate(fixed, [{"id": qid, "question": "", "relevance": judged}],
                                  k=K, min_grade=MIN_GRADE)["per_query"])
    merged = {"status": "measured", "k": K, "n": len(per_query), "per_query": per_query}
    for key in ("recall_at_k", "ndcg_at_k", "mrr_at_k"):
        merged[f"mean_{key}"] = sum(r[key] for r in per_query) / len(per_query)
    report["pool"]["hashed_random_order"] = with_ci(merged, n_resamples)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--medquad", type=Path, required=True)
    parser.add_argument("--liveqa", type=Path, required=True)
    parser.add_argument("--qrels-dir", type=Path, required=True,
                        help="Directory containing the unzipped qrels .txt and answers .csv")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--conflict-policy", choices=("max", "min"), default="max",
                        help="Grade kept for (question, answer) pairs judged twice differently")
    parser.add_argument("--corpus-version", choices=("v1", "v2"), default="v2",
                        help="v1 reproduces the 2026-10-20 results (34 colliding CancerGov answers lost)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    qrels_dir = args.qrels_dir
    nested = qrels_dir / "QA-TestSet-LiveQA-Med-Qrels-2479-Answers"
    if not (qrels_dir / QRELS_NAME).exists() and (nested / QRELS_NAME).exists():
        qrels_dir = nested
    report = run(args.medquad, args.liveqa, qrels_dir, args.bootstrap, args.conflict_policy,
                 args.corpus_version)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary = {name: {"n": r["n"], "ndcg@10": round(r["mean_ndcg_at_k"], 3),
                      "recall@10": round(r["mean_recall_at_k"], 3),
                      "mrr@10": round(r["mean_mrr_at_k"], 3)}
               for protocol in ("open", "pool") for name, r in
               ((f"{protocol}/{n}", r) for n, r in report[protocol].items())}
    print(json.dumps({"data": report["data"], "results": summary}, indent=2))


if __name__ == "__main__":
    main()
