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
