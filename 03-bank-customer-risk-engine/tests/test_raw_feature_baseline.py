"""Synthetic smoke tests; not a substitute for real held-out evaluation."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location(
    "raw_feature_baseline",
    Path(__file__).resolve().parents[1] / "raw_feature_baseline.py")
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)


def make_data(tmp_path):
    rng = np.random.default_rng(42)
    n = 120
    frame = pd.DataFrame({
        "customer_id": [f"customer_{i // 2}" for i in range(n)],
        "income": rng.integers(20000, 150000, size=n),
        "credit_score": rng.integers(300, 850, size=n),
        "employment_type": ["employed" if i % 3 else "self-employed" for i in range(n)],
    })
    frame["approved"] = (frame["credit_score"] >= 570).astype(int)
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)
    return path


def test_group_disjoint_baselines(tmp_path):
    result = baseline.run(make_data(tmp_path), "approved", "customer_id")
    assert result["train_customers"] + result["test_customers"] == 60
    assert set(result["scores"]) == {"majority", "raw_logistic"}
    assert 0 <= result["scores"]["raw_logistic"]["balanced_accuracy"] <= 1


def test_reject_leakage(tmp_path):
    path = make_data(tmp_path)
    frame = pd.read_csv(path)
    frame["approval_probability"] = frame["approved"]
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="leakage"):
        baseline.run(path, "approved", "customer_id")
