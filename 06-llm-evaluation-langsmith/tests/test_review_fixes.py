"""Synthetic, offline regression tests for overlap categories, id coverage and resumable generation."""
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SHA_A, SHA_B = "a" * 40, "b" * 40


@pytest.fixture(autouse=True)
def parquet_without_engine(monkeypatch):
    """CI installs pandas without pyarrow: store synthetic frames as pickles behind read_parquet."""
    def read(path, columns=None, **_):
        frame = pd.read_pickle(path)
        return frame[columns] if columns else frame
    monkeypatch.setattr(pd, "read_parquet", read)


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Overlap: each category is reported separately for the frozen sample.

@pytest.fixture
def overlap_files(tmp_path):
    long = " ".join(f"w{i}" for i in range(80))
    pd.DataFrame({"id": ["t1", "t2", "t3", "t4", "t5"],
                  "article": ["Exact copy here.", long + " test ending", "Story three.",
                              "Story four.", "Unique story."],
                  "highlights": ["h1", "h2", "h3", "Shared summary.", "h5"]}).to_pickle(tmp_path / "test.parquet")
    pd.DataFrame({"id": ["r1", "r2", "t3", "r4"],
                  "article": ["exact COPY here", long + " train ending", "Other text.", "Different."],
                  "highlights": ["x1", "x2", "x3", "shared summary"]}).to_pickle(tmp_path / "train.parquet")
    return tmp_path


def test_overlap_reports_each_category_for_full_test_and_sample(overlap_files):
    overlap = _script("cnndm_split_overlap")
    (overlap_files / "ids.txt").write_text("t2\nt3\nt4\nt5\n")
    overlap.main(["--test", str(overlap_files / "test.parquet"), "--train", str(overlap_files / "train.parquet"),
                  "--sample-ids", str(overlap_files / "ids.txt"), "--output", str(overlap_files / "out.json")])
    report = json.loads((overlap_files / "out.json").read_text())
    assert report["train"] == {"rows": 4, "test_articles_exact": 1, "test_articles_same_first_60_tokens": 2,
                               "test_ids_shared": 1, "test_highlights_exact": 1}
    sample = report["sample"]["vs_train"]
    assert sample["article_exact"] == {"count": 0, "ids": []}            # t1 is not in the sample
    assert sample["article_first_60_tokens"] == {"count": 1, "ids": ["t2"]}
    assert sample["id"] == {"count": 1, "ids": ["t3"]}
    assert sample["reference_summary_exact"] == {"count": 1, "ids": ["t4"]}  # omitted before the fix
    assert report["flagged_test_ids"]["train"]["article_exact"] == ["t1"]


def test_overlap_rejects_unknown_or_repeated_sample_ids(overlap_files):
    overlap = _script("cnndm_split_overlap")
    args = ["--test", str(overlap_files / "test.parquet"), "--train", str(overlap_files / "train.parquet"),
            "--sample-ids", str(overlap_files / "ids.txt"), "--output", str(overlap_files / "out.json")]
    for ids in ("t2\nnope\n", "t2\nt2\n"):
        (overlap_files / "ids.txt").write_text(ids)
        with pytest.raises(ValueError, match="Sample ids"):
            overlap.main(args)


# Scoring: duplicate prediction ids and coverage against the frozen ids.

def _rows(ids):
    return [{"id": i, "article": f"Alpha {i} rose. Beta fell.", "reference": f"Alpha {i} rose.",
             "predictions": {"m": f"Alpha {i} rose."}} for i in ids]


def test_scoring_rejects_duplicate_prediction_ids_even_without_frozen_ids():
    scorer = _script("score_predictions")
    with pytest.raises(ValueError, match="Duplicate prediction ids"):
        scorer.score(_rows(["a", "b", "a"]), n_resamples=5)


def test_scoring_requires_exact_coverage_of_frozen_ids():
    scorer = _script("score_predictions")
    with pytest.raises(ValueError, match="1 frozen ids missing"):
        scorer.score(_rows(["a", "b"]), n_resamples=5, ids=["a", "b", "c"])
    with pytest.raises(ValueError, match="1 unexpected ids"):
        scorer.score(_rows(["a", "b", "z"]), n_resamples=5, ids=["a", "b"])
    report = scorer.score(_rows(["b", "a"]), n_resamples=5, ids=["a", "b"])
    assert report["coverage"]["checked_against_frozen_ids"] is True
    assert report["coverage"]["n_expected"] == 2


def test_scoring_cli_limit_checks_first_frozen_ids(tmp_path):
    scorer = _script("score_predictions")
    (tmp_path / "ids.txt").write_text("a\nb\nc\n")
    (tmp_path / "in.jsonl").write_text("".join(json.dumps(r) + "\n" for r in _rows(["a", "b"])))
    base = ["--input", str(tmp_path / "in.jsonl"), "--ids", str(tmp_path / "ids.txt"), "--bootstrap", "5",
            "--output", str(tmp_path / "out.json")]
    with pytest.raises(ValueError, match="Coverage mismatch"):
        scorer.main(base)
    scorer.main(base + ["--limit", "2"])
    assert json.loads((tmp_path / "out.json").read_text())["coverage"]["n_rows"] == 2


def test_per_article_metrics_are_text_free_ordered_and_match_the_report(tmp_path):
    scorer = _script("score_predictions")
    rows = _rows(["b", "a"])
    for r in rows:
        r["generation"] = {"m": {"input_tokens": 9, "truncated": False, "output_tokens": 4,
                                 "hit_max_new_tokens": False, "error": None}}
    rows[0]["predictions"]["m"] = ""
    rows[0]["generation"]["m"]["error"] = "RuntimeError: boom"
    (tmp_path / "ids.txt").write_text("a\nb\n")
    (tmp_path / "in.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out, per = tmp_path / "out.json", tmp_path / "per.json"
    args = ["--input", str(tmp_path / "in.jsonl"), "--ids", str(tmp_path / "ids.txt"),
            "--bootstrap", "5", "--output", str(out), "--per-article", str(per)]
    scorer.main(args)
    data = json.loads(per.read_text())
    assert [a["id"] for a in data["articles"]] == ["a", "b"]  # frozen order, not input order
    text = per.read_text()
    for r in rows:
        assert r["article"] not in text and r["reference"] not in text
    assert "boom" not in text
    b = data["articles"][1]
    assert b["generation"]["m"] == {"input_tokens": 9, "truncated": False, "output_tokens": 4,
                                    "hit_max_new_tokens": False, "failed": True,
                                    "empty_prediction": True}
    assert b["rouge"]["m"]["rouge1"] == 0.0  # failed article kept as an empty prediction
    report = json.loads(out.read_text())
    for system in ("lead3", "m"):
        mean = sum(a["rouge"][system]["rouge1"] for a in data["articles"]) / 2
        assert mean == pytest.approx(report["models"][system]["rouge1"]["mean"])
    with pytest.raises(SystemExit):
        scorer.main(args)  # per-article file exists: refused
    assert json.loads(per.read_text()) == data


# Generation: duplicate source ids, checkpoints and validated resume (fake backend, no model).

class Crash(Exception):
    pass


@pytest.fixture
def gen(tmp_path, monkeypatch):
    module = _script("generate_summaries")
    calls = {"loads": 0, "batches": [], "crash_after": None}

    def fake_backend(model_id, revision, args):
        calls["loads"] += 1

        def summarize(batch):
            if calls["crash_after"] is not None and len(calls["batches"]) >= calls["crash_after"]:
                raise Crash()
            calls["batches"].append(len(batch))
            return [(f"{model_id} {text.split()[2]}", {"input_tokens": 5, "truncated": False,
                                                       "output_tokens": 3, "hit_max_new_tokens": False,
                                                       "error": None}) for text in batch]
        return summarize, {"resolved_revision": module.resolve_revision(model_id, revision),
                           "device": "cpu", "torch": "fake", "transformers": "fake", "threads": 1}

    monkeypatch.setattr(module, "load_backend", fake_backend)
    ids = [f"id{i}" for i in range(7)]
    pd.DataFrame({"id": ids, "article": [f"Story s{i}. More." for i in range(7)],
                  "highlights": [f"Ref {i}." for i in range(7)]}).to_pickle(tmp_path / "test.parquet")
    (tmp_path / "ids.txt").write_text("\n".join(reversed(ids)) + "\n")
    module.calls = calls
    module.base = ["--test", str(tmp_path / "test.parquet"), "--ids", str(tmp_path / "ids.txt"),
                   "--batch-size", "2", "--output", str(tmp_path / "out" / "pred.jsonl")]
    module.tmp = tmp_path
    return module


def _ckpt(gen, name="m"):
    return gen.tmp / "out" / "pred.checkpoints" / f"{name}.jsonl"


def test_crash_then_resume_generates_each_article_once(gen):
    model = ["--model", f"m=org/model@{SHA_A}"]
    gen.calls["crash_after"] = 2
    with pytest.raises(Crash):
        gen.main(gen.base + model)
    assert len(_ckpt(gen).read_text().splitlines()) == 4          # two batches checkpointed
    gen.calls["crash_after"] = None
    gen.main(gen.base + model + ["--resume"])
    assert gen.calls["batches"] == [2, 2, 2, 1]                     # 7 articles, none twice
    rows = [json.loads(line) for line in (gen.tmp / "out" / "pred.jsonl").read_text().splitlines()]
    assert [r["id"] for r in rows] == [f"id{i}" for i in reversed(range(7))]
    assert rows[0]["predictions"]["m"] == "org/model s6."
    manifest = json.loads((gen.tmp / "out" / "pred.manifest.json").read_text())
    run = manifest["runs"]["m"]
    assert run["resolved_revision"] == SHA_A and run["revision"] == SHA_A
    assert [s["resumed_at"] for s in run["sessions"]] == [0, 4]
    assert manifest["decoding"]["num_beams"] == 4 and manifest["batch_size"] == 2
    saved = json.loads((gen.tmp / "out" / "pred.checkpoints" / "m.config.json").read_text())["config"]
    assert saved["decoding"] == manifest["decoding"] and saved["ids_sha256"] == manifest["ids_sha256"]
    loads = gen.calls["loads"]
    gen.main(gen.base + model + ["--resume"])                       # complete: no model load
    assert gen.calls["loads"] == loads


def test_existing_checkpoint_is_not_overwritten_without_resume(gen):
    gen.main(gen.base + ["--model", f"m=org/model@{SHA_A}", "--limit", "2"])
    with pytest.raises(ValueError, match="--resume"):
        gen.main(gen.base + ["--model", f"m=org/model@{SHA_A}", "--limit", "2"])


@pytest.mark.parametrize("change", [["--num-beams", "2"], ["--batch-size", "3"], ["--limit", "5"],
                                    ["--model", f"m=org/model@{SHA_B}"], ["--model", f"m=org/other@{SHA_A}"]])
def test_resume_refuses_changed_settings_revision_or_sample(gen, change):
    gen.calls["crash_after"] = 1
    with pytest.raises(Crash):
        gen.main(gen.base + ["--model", f"m=org/model@{SHA_A}"])
    gen.calls["crash_after"] = None
    model = [] if "--model" in change else ["--model", f"m=org/model@{SHA_A}"]
    args = gen.base + model + change + ["--resume"]
    if "--batch-size" in change:
        args = [a for i, a in enumerate(args) if not (a == "--batch-size" and i < len(gen.base))]
        args.remove("2")
    with pytest.raises(ValueError, match="cannot resume"):
        gen.main(args)


def test_resume_refuses_unverifiable_revision(gen, monkeypatch):
    gen.calls["crash_after"] = 1
    with pytest.raises(Crash):
        gen.main(gen.base + ["--model", f"m=org/model@{SHA_A}"])
    gen.calls["crash_after"] = None
    config = gen.tmp / "out" / "pred.checkpoints" / "m.config.json"
    saved = json.loads(config.read_text())
    saved["config"]["revision"] = "main"
    config.write_text(json.dumps(saved))
    monkeypatch.setattr(gen, "resolve_revision", lambda model_id, revision: None)
    with pytest.raises(ValueError, match="cannot be verified"):
        gen.main(gen.base + ["--model", "m=org/model@main", "--resume"])


def test_torn_final_line_is_regenerated(gen):
    model = ["--model", f"m=org/model@{SHA_A}"]
    gen.calls["crash_after"] = 2
    with pytest.raises(Crash):
        gen.main(gen.base + model)
    path = _ckpt(gen)
    path.write_text(path.read_text() + '{"id": "id2", "predic')       # crash mid-write
    gen.calls["crash_after"] = None
    gen.main(gen.base + model + ["--resume"])
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 7 and len({r["id"] for r in rows}) == 7


@pytest.mark.parametrize("damage", ["corrupt_middle", "duplicate", "reorder", "missing_config"])
def test_resume_refuses_damaged_checkpoint(gen, damage):
    model = ["--model", f"m=org/model@{SHA_A}"]
    gen.calls["crash_after"] = 2
    with pytest.raises(Crash):
        gen.main(gen.base + model)
    gen.calls["crash_after"] = None
    path = _ckpt(gen)
    lines = path.read_text().splitlines()
    if damage == "corrupt_middle":
        lines[1] = "{not json"
    elif damage == "duplicate":
        lines.append(lines[0])
    elif damage == "reorder":
        lines[0], lines[1] = lines[1], lines[0]
    else:
        (path.parent / "m.config.json").unlink()
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError):
        gen.main(gen.base + model + ["--resume"])


def test_generation_rejects_duplicate_source_ids(gen):
    frame = pd.read_parquet(gen.tmp / "test.parquet")
    frame.loc[3, "id"] = "id0"
    with pytest.raises(ValueError, match="Duplicate ids in the source split"):
        gen.select_ids(frame, ["id0", "id1"])
    with pytest.raises(ValueError, match="Duplicate ids in the source split"):
        gen.select(frame, 3, seed=0)


def test_duplicate_model_names_rejected(gen):
    with pytest.raises(SystemExit):
        gen.main(gen.base + ["--model", f"m=a@{SHA_A}", "--model", f"m=b@{SHA_A}"])


# Prompt-template hash and atomic replacement of checkpoint files.

def _crash_after_two_batches(gen, model):
    gen.calls["crash_after"] = 2
    with pytest.raises(Crash):
        gen.main(gen.base + model)
    gen.calls["crash_after"] = None


def test_resume_refuses_changed_prompt_template_text(gen, monkeypatch):
    import hashlib
    model = ["--model", f"m=org/model@{SHA_A}"]
    _crash_after_two_batches(gen, model)
    config = json.loads((gen.tmp / "out" / "pred.checkpoints" / "m.config.json").read_text())["config"]
    assert config["prompt_template_sha256"] == hashlib.sha256(b"summarize: {article}").hexdigest()
    # Same --prompt name, different template text: the name alone would not catch this.
    monkeypatch.setitem(gen.PROMPTS, "default", "Summarize: {article}")
    with pytest.raises(ValueError, match="cannot resume"):
        gen.main(gen.base + model + ["--resume"])
    assert len(_ckpt(gen).read_text().splitlines()) == 4


@pytest.mark.parametrize("target", ["m.jsonl", "m.config.json"])
def test_interrupted_replacement_preserves_original_checkpoint(gen, monkeypatch, target):
    model = ["--model", f"m=org/model@{SHA_A}"]
    _crash_after_two_batches(gen, model)
    directory = gen.tmp / "out" / "pred.checkpoints"
    path = _ckpt(gen)
    path.write_text(path.read_text() + '{"id": "id2", "predic')  # torn line forces a rewrite
    before = {p.name: p.read_bytes() for p in directory.iterdir()}
    real_replace = gen.os.replace

    def interrupted(src, dst):
        if Path(dst).name == target:
            raise OSError("simulated interruption before rename")
        return real_replace(src, dst)

    monkeypatch.setattr(gen.os, "replace", interrupted)
    with pytest.raises(OSError, match="simulated"):
        gen.main(gen.base + model + ["--resume"])
    assert path.read_bytes() == before["m.jsonl"]                   # original checkpoint intact
    if target == "m.config.json":
        assert (directory / target).read_bytes() == before[target]
    assert sorted(p.name for p in directory.iterdir()) == sorted(before)  # no temporary files left
    json.loads((directory / "m.config.json").read_text())
    monkeypatch.setattr(gen.os, "replace", real_replace)
    gen.main(gen.base + model + ["--resume"])                       # still resumable afterwards
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["id"] for r in rows] == [f"id{i}" for i in reversed(range(7))]
    assert gen.calls["batches"] == [2, 2, 2, 1]                     # each article generated once


def test_atomic_write_keeps_old_file_when_writing_fails(gen, monkeypatch, tmp_path):
    target = tmp_path / "file.json"
    target.write_text("old")

    def broken_fsync(fd):
        raise OSError("disk full")

    monkeypatch.setattr(gen.os, "fsync", broken_fsync)
    with pytest.raises(OSError, match="disk full"):
        gen.atomic_write(target, "new")
    assert target.read_text() == "old"
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".file.json")] == []


def test_resume_without_checkpoint_starts_fresh(gen):
    """gpu_jobs/run_job.sh always passes --resume, so a first run must not need a checkpoint."""
    gen.main(gen.base + ["--model", f"m=org/model@{SHA_A}", "--limit", "3", "--resume"])
    assert gen.calls["batches"] == [2, 1]
    assert [s["resumed_at"] for s in json.loads(
        (gen.tmp / "out" / "pred.checkpoints" / "m.config.json").read_text())["sessions"]] == [0]
