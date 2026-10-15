import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location(
    "external_holdout_eval", Path(__file__).resolve().parents[1] / "external_holdout_eval.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def example(id, text, label, baseline, student):
    return {"id": id, "text": text, "label": label,
            "baseline_pred": baseline, "student_pred": student}


def test_paired_scores():
    rows = [example("a", "Shares rose", 0, 0, 0),
            example("b", "Losses widened", 1, 1, 0),
            example("c", "Results unchanged", 2, 2, 2)]
    result = mod.evaluate(rows)
    assert result["baseline"]["accuracy"] == 1
    assert result["baseline"]["macro_f1"] == 1
    assert result["student"]["accuracy"] == pytest.approx(2 / 3)
    assert result["paired_disagreements"] == 1


def test_duplicate_text_rejected():
    with pytest.raises(ValueError, match="Duplicate test text"):
        mod.evaluate([example("a", "Shares rose", 0, 0, 0),
                      example("b", "shares rose!", 0, 0, 0)])


def test_invalid_label_rejected():
    with pytest.raises(ValueError, match="class IDs"):
        mod.evaluate([example("a", "Shares rose", 3, 0, 0)])
