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
