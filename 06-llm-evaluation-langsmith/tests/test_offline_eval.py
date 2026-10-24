import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location(
    "offline_eval", Path(__file__).resolve().parents[1] / "offline_eval.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_exact_match():
    assert module.rouge_n_f1("cat sat mat", "cat sat mat", 1) == 1
    assert module.rouge_n_f1("cat sat mat", "cat sat mat", 2) == 1
    assert module.rouge_l_f1("cat sat mat", "cat sat mat") == 1


def test_lead3():
    assert module.lead3("One. Two. Three. Four.") == "One. Two. Three."


def test_evaluation():
    rows = [{"id": "a", "article": "A. B. C. D.", "reference": "A. B.",
             "predictions": {"model_x": "A. B."}}]
    result = module.evaluate(rows)
    assert result["n_articles"] == 1
    assert result["results"]["model_x"]["mean_rouge1_f1"] == 1
    assert "lead3" in result["results"]


def test_duplicate_articles_rejected():
    rows = [{"id": i, "article": "Same article.", "reference": "Summary."}
            for i in ("a", "b")]
    with pytest.raises(ValueError, match="Duplicate article"):
        module.evaluate(rows)


def test_incomplete_model_predictions_rejected():
    rows = [
        {"id": "a", "article": "Alpha.", "reference": "Alpha.",
         "predictions": {"model_x": "Alpha."}},
        {"id": "b", "article": "Beta.", "reference": "Beta."},
    ]
    with pytest.raises(ValueError, match="Every model"):
        module.evaluate(rows)


def test_cli_rejects_tuning_overlap(tmp_path):
    import json
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    heldout = tmp_path / "heldout.jsonl"
    tuning = tmp_path / "tuning.jsonl"
    output = tmp_path / "results.json"
    heldout.write_text(json.dumps({
        "id": "test", "article": "Repeated article text.",
        "reference": "Repeated."
    }) + "\n", encoding="utf-8")
    tuning.write_text(json.dumps({
        "id": "train", "article": "Repeated article text.",
        "reference": "Repeated."
    }) + "\n", encoding="utf-8")
    run = subprocess.run(
        [sys.executable, str(root / "offline_eval.py"), "--input", str(heldout),
         "--tuning-input", str(tuning), "--output", str(output)],
        capture_output=True, text=True,
    )
    assert run.returncode != 0
    assert "Article leakage" in run.stderr
    assert not output.exists()


def test_cli_heldout_report(tmp_path):
    import json
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    heldout = tmp_path / "heldout.jsonl"
    output = tmp_path / "results.json"
    heldout.write_text(json.dumps({
        "id": "test", "article": "Alpha. Beta. Gamma. Delta.",
        "reference": "Alpha. Beta.",
        "predictions": {"candidate": "Alpha. Beta."}
    }) + "\n", encoding="utf-8")
    subprocess.run(
        [sys.executable, str(root / "offline_eval.py"), "--input", str(heldout),
         "--output", str(output)],
        capture_output=True, text=True, check=True,
    )
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["n_articles"] == 1
    assert report["results"]["candidate"]["mean_rouge1_f1"] == 1.0


def test_cli_offline_jsonl(tmp_path):
    import json
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    input_path = tmp_path / "frozen.jsonl"
    output_path = tmp_path / "scores.json"
    records = [
        {"id": "one", "article": "Alpha. Beta. Gamma. Delta.",
         "reference": "Alpha. Beta.", "predictions": {"model_x": "Alpha. Beta."}},
        {"id": "two", "article": "Rain falls today. Wind blows tomorrow.",
         "reference": "Rain falls today.", "predictions": {"model_x": "Rain falls today."}},
    ]
    input_path.write_text("".join(json.dumps(row) + "\n" for row in records),
                          encoding="utf-8")
    subprocess.run(
        [sys.executable, str(root / "offline_eval.py"), "--input", str(input_path),
         "--output", str(output_path)],
        check=True, capture_output=True, text=True,
    )
    result = json.loads(output_path.read_text(encoding="utf-8"))
    assert result["n_articles"] == 2
    assert result["results"]["model_x"]["mean_rouge1_f1"] == 1
    assert len(result["per_article"]["lead3"]) == 2


def _lead3_module():
    script = Path(__file__).resolve().parents[1] / "scripts" / "cnndm_lead3_baseline.py"
    lead_spec = importlib.util.spec_from_file_location("cnndm_lead3_baseline", script)
    lead = importlib.util.module_from_spec(lead_spec)
    lead_spec.loader.exec_module(lead)
    return lead


def test_cnndm_integrity_counts_duplicates_and_overlap():
    import pandas as pd
    lead = _lead3_module()
    test = pd.DataFrame({"id": ["a", "b", "c"],
                         "article": ["One. Two.", "one two", "Three."],
                         "highlights": ["x", "y", "x"]})
    validation = pd.DataFrame({"id": ["z"], "article": ["Three!"], "highlights": ["q"]})
    report = lead.integrity(test, validation)
    assert report["duplicate_articles_normalized"] == 1
    assert report["duplicate_highlights_normalized"] == 1
    assert report["test_articles_also_in_validation"] == 1
    assert report["test_ids_also_in_validation"] == 0


def test_cnndm_lead3_scores_without_reference_package(monkeypatch):
    import builtins
    import pandas as pd
    lead = _lead3_module()
    real_import = builtins.__import__

    def no_rouge(name, *args, **kwargs):
        if name.startswith("rouge_score"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_rouge)
    test = pd.DataFrame({"article": ["A b. C d. E f. G h."], "highlights": ["A b.\nC d."]})
    scores, per_article = lead.score(test, n_resamples=20)
    assert scores["rouge_score_reference"].startswith("not_run")
    assert per_article["rouge1_f1"][0] == pytest.approx(module.rouge_n_f1("A b. C d. E f.", "A b. C d.", 1))
    assert lead.lead3_sentences("A. B. C. D.") == ["A.", "B.", "C."]


def test_cli_reads_jsonl_with_unicode_line_separators(tmp_path):
    import json
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    heldout = tmp_path / "heldout.jsonl"
    heldout.write_text(json.dumps({"id": "u", "article": "Alpha. Beta. Gamma.",
                                   "reference": "Alpha.", "predictions": {"m": "Alpha."}},
                                  ensure_ascii=False) + "\n", encoding="utf-8")
    out = tmp_path / "o.json"
    subprocess.run([sys.executable, str(root / "offline_eval.py"), "--input", str(heldout),
                    "--output", str(out)], check=True, capture_output=True)
    assert json.loads(out.read_text())["n_articles"] == 1


def _script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    script_spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(script_spec)
    script_spec.loader.exec_module(loaded)
    return loaded


def test_generation_sample_is_deterministic_and_deduplicated():
    import pandas as pd
    gen = _script("generate_summaries")
    frame = pd.DataFrame({"id": [f"a{i}" for i in range(20)],
                          "article": [f"Story {i}." for i in range(19)] + ["story 0"],
                          "highlights": ["x"] * 20})
    first = gen.select(frame, 10, seed=3)
    assert first["id"].tolist() == gen.select(frame.sample(frac=1, random_state=1), 10, seed=3)["id"].tolist()
    assert len(gen.select(frame, 50, seed=3)) == 19  # "story 0" duplicates "Story 0."
    assert gen.parse_model("m=org/model@abc") == ("m", "org/model", "abc")
    assert gen.parse_model("m=org/model") == ("m", "org/model", "main")
    with pytest.raises(ValueError):
        gen.parse_model("org/model")


def test_reference_rouge_scoring_with_paired_lead3_difference():
    scorer = _script("score_predictions")
    rows = [{"id": str(i), "article": f"Alpha {i} rose. Beta fell. Gamma held. Delta {i} closed.",
             "reference": f"Alpha {i} rose.\nBeta fell.",
             "predictions": {"copy": f"Alpha {i} rose. Beta fell.", "bad": "Unrelated words here."}}
            for i in range(12)]
    report = scorer.score(rows, n_resamples=50)
    models = report["models"]
    assert models["copy"]["rouge1"]["mean"] == pytest.approx(1.0)
    assert models["copy"]["minus_lead3"]["rougeLsum"]["ci95"][0] > 0
    assert models["bad"]["minus_lead3"]["rouge1"]["ci95"][1] < 0
    rows[0]["predictions"].pop("bad")
    with pytest.raises(ValueError, match="missing predictions"):
        scorer.score(rows, n_resamples=10)


def test_frozen_ids_select_in_order_and_reject_unknown():
    import pandas as pd
    gen = _script("generate_summaries")
    frame = pd.DataFrame({"id": ["a", "b", "c"], "article": ["A.", "B.", "C."], "highlights": ["x"] * 3})
    assert gen.select_ids(frame, ["c", "a"])["id"].tolist() == ["c", "a"]
    with pytest.raises(ValueError, match="Frozen ids"):
        gen.select_ids(frame, ["a", "zz"])
    with pytest.raises(ValueError, match="Frozen ids"):
        gen.select_ids(frame, ["a", "a"])


def test_scoring_reports_generation_metadata_and_pairwise_difference():
    scorer = _script("score_predictions")
    meta = {"input_tokens": 600, "truncated": True, "output_tokens": 128, "hit_max_new_tokens": True,
            "error": None}
    rows = [{"id": str(i), "article": f"Alpha {i} rose. Beta fell. Gamma held.",
             "reference": f"Alpha {i} rose.",
             "predictions": {"good": f"Alpha {i} rose.", "empty": ""},
             "generation": {"good": meta, "empty": {**meta, "truncated": False, "error": "OOM"}}}
            for i in range(10)]
    report = scorer.score(rows, n_resamples=20, status="smoke_not_evidence")
    assert report["status"] == "smoke_not_evidence"
    good, empty = report["models"]["good"]["generation"], report["models"]["empty"]["generation"]
    assert good["truncated_inputs"] == 10 and good["hit_max_new_tokens"] == 10 and good["failures"] == 0
    assert empty["failures"] == 10 and empty["empty_predictions"] == 10 and empty["truncated_inputs"] == 0
    assert report["models"]["empty"]["rouge1"]["mean"] == 0  # failures are scored, not dropped
    assert report["pairwise"]["empty_minus_good"]["rouge1"]["mean"] == pytest.approx(-1.0)
    rows[0].pop("generation")
    assert scorer.score(rows, n_resamples=5)["models"]["good"]["generation"] == "not_recorded"


def test_split_overlap_counts_exact_and_prefix_matches(tmp_path):
    import json
    import pandas as pd
    overlap = _script("cnndm_split_overlap")
    long = " ".join(f"w{i}" for i in range(80))
    pd.DataFrame({"id": ["t1", "t2", "t3"],
                  "article": ["Exact copy here.", long + " test ending", "Unique story."],
                  "highlights": ["Shared summary.", "h2", "h3"]}).to_parquet(tmp_path / "test.parquet")
    pd.DataFrame({"id": ["r1", "r2"], "article": ["exact COPY here", long + " train ending"],
                  "highlights": ["shared summary", "other"]}).to_parquet(tmp_path / "train.parquet")
    (tmp_path / "ids.txt").write_text("t2\nt3\n")
    overlap.main(["--test", str(tmp_path / "test.parquet"), "--train", str(tmp_path / "train.parquet"),
                  "--sample-ids", str(tmp_path / "ids.txt"), "--output", str(tmp_path / "out.json")])
    report = json.loads((tmp_path / "out.json").read_text())
    assert report["train"]["test_articles_exact"] == 1
    assert report["train"]["test_articles_same_first_60_tokens"] == 2
    assert report["train"]["test_highlights_exact"] == 1
    assert report["sample"]["flagged_vs_train"] == ["t2"]
