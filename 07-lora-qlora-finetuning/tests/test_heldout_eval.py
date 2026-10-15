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
