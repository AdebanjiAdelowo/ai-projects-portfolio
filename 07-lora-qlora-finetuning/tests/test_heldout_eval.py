import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location(
    "heldout_eval", Path(__file__).resolve().parents[1] / "heldout_eval.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_split_keeps_duplicate_prompts_together():
    rows = [
        {"id": "a", "prompt": "Explain LoRA.", "reference": "Adapters."},
        {"id": "b", "prompt": "explain lora", "reference": "Adapters."},
        {"id": "c", "prompt": "What is QLoRA?", "reference": "Quantization."},
        {"id": "d", "prompt": "Define PEFT", "reference": "Efficient tuning."},
        {"id": "e", "prompt": "What is NF4?", "reference": "Quantization."},
    ]
    train, test = mod.split_examples(rows, seed=42)
    assert train and test
    assert not ({mod.normalize(r["prompt"]) for r in train} &
                {mod.normalize(r["prompt"]) for r in test})
    assert len(train) + len(test) == len(rows)


def test_reference_token_f1():
    assert mod.token_f1("LoRA adapter", "lora adapter") == 1
    assert mod.token_f1("unrelated", "adapter") == 0


def test_score_rejects_missing_predictions():
    rows = [{"id": "a", "reference": "adapter",
             "predictions": {"base": "adapter"}}]
    with pytest.raises(ValueError, match="Missing"):
        mod.evaluate(rows, ["base", "lora"])


def test_scores_complete_predictions():
    rows = [{"id": "a", "reference": "adapter",
             "predictions": {"base": "unrelated", "lora": "adapter"}}]
    result = mod.evaluate(rows, ["base", "lora"])
    assert result["scores"]["lora"] == 1
    assert result["scores"]["base"] == 0


def test_split_and_score_cli(tmp_path):
    import json
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    source = tmp_path / "examples.jsonl"
    output_dir = tmp_path / "splits"
    examples = [
        {"id": "a", "prompt": "Explain LoRA", "reference": "Adapters"},
        {"id": "b", "prompt": "explain lora", "reference": "Adapters"},
        {"id": "c", "prompt": "Define QLoRA", "reference": "Quantized adapters"},
        {"id": "d", "prompt": "Explain NF4", "reference": "Quantization"},
        {"id": "e", "prompt": "Define PEFT", "reference": "Efficient tuning"},
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in examples),
                      encoding="utf-8")
    command = [sys.executable, str(root / "heldout_eval.py")]
    subprocess.run(command + ["split", "--input", str(source),
                              "--output-dir", str(output_dir)],
                   check=True, capture_output=True, text=True)
    train = mod.read_jsonl(output_dir / "train.jsonl")
    test = mod.read_jsonl(output_dir / "test.jsonl")
    assert train and test
    assert not ({mod.normalize(x["prompt"]) for x in train} &
                {mod.normalize(x["prompt"]) for x in test})
    assert len(train) + len(test) == len(examples)

    for row in test:
        row["predictions"] = {"base": "unrelated", "lora": row["reference"],
                              "qlora": row["reference"]}
    predictions = tmp_path / "predictions.jsonl"
    mod.write_jsonl(predictions, test)
    scores_path = tmp_path / "scores.json"
    subprocess.run(command + ["score", "--input", str(predictions),
                              "--output", str(scores_path)],
                   check=True, capture_output=True, text=True)
    scores = json.loads(scores_path.read_text(encoding="utf-8"))
    assert scores["n_examples"] == len(test)
    assert scores["scores"]["lora"] == 1.0
    assert scores["scores"]["qlora"] == 1.0


def test_score_cli_rejects_missing_model(tmp_path):
    import json
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    source = tmp_path / "predictions.jsonl"
    source.write_text(json.dumps({"id": "a", "reference": "adapter",
                                  "predictions": {"base": "adapter"}}) + "\n",
                      encoding="utf-8")
    output = tmp_path / "scores.json"
    completed = subprocess.run(
        [sys.executable, str(root / "heldout_eval.py"), "score",
         "--input", str(source), "--output", str(output)],
        capture_output=True, text=True)
    assert completed.returncode != 0
    assert "Missing text prediction" in completed.stderr
    assert not output.exists()


def test_score_rejects_training_overlap(tmp_path):
    import json
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    train = tmp_path / "train.jsonl"
    test = tmp_path / "test.jsonl"
    train.write_text(json.dumps({"id": "t", "prompt": "Act as a coach!", "reference": "x"}) + "\n")
    test.write_text(json.dumps({"id": "h", "prompt": "act as a COACH", "reference": "y",
                                "predictions": {"base": "y", "lora": "y", "qlora": "y"}}) + "\n")
    run = subprocess.run([sys.executable, str(root / "heldout_eval.py"), "score", "--input", str(test),
                          "--train", str(train), "--output", str(tmp_path / "o.json")],
                         capture_output=True, text=True)
    assert run.returncode != 0 and "also occur in training data" in run.stderr


def test_jsonl_with_unicode_line_separator_roundtrips(tmp_path):
    rows = [{"id": "a", "prompt": "line one line two", "reference": "r s"}]
    path = tmp_path / "rows.jsonl"
    mod.write_jsonl(path, rows)
    assert mod.read_jsonl(path) == rows
