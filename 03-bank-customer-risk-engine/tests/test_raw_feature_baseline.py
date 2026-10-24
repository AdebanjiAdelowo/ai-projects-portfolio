"""Synthetic smoke tests; not a substitute for real held-out evaluation."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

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
    assert {"majority", "raw_logistic"} <= set(result["scores"])
    assert 0 <= result["scores"]["raw_logistic"]["balanced_accuracy"] <= 1


def test_reject_leakage(tmp_path):
    path = make_data(tmp_path)
    frame = pd.read_csv(path)
    frame["approval_probability"] = frame["approved"]
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="leakage"):
        baseline.run(path, "approved", "customer_id")


@pytest.mark.parametrize("column", ["adj_rate", "client_idx", "transaction_id"])
def test_rule_outputs_and_identifiers_rejected(tmp_path, column):
    path = make_data(tmp_path)
    frame = pd.read_csv(path)
    frame[column] = range(len(frame))
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="leakage"):
        baseline.run(path, "approved", "customer_id")
    assert baseline.run(path, "approved", "customer_id", exclude=[column])["status"] == "measured"


def test_non_binary_target_rejected(tmp_path):
    path = make_data(tmp_path)
    frame = pd.read_csv(path)
    frame["approved"] = frame["approved"].map({0: "no", 1: "yes"})
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="0/1 target"):
        baseline.run(path, "approved", "customer_id")


def test_holdout_reports_calibration_and_tree_baselines(tmp_path):
    scores = baseline.run(make_data(tmp_path), "approved", "customer_id")["scores"]
    assert set(scores) == {"majority", "prior", "raw_logistic", "raw_tree_depth4", "raw_hist_gbm"}
    for name in ("raw_logistic", "raw_hist_gbm"):
        assert 0 <= scores[name]["brier"] <= 1 and 0 <= scores[name]["ece_10_bins"] <= 1
    # The label is a single credit-score threshold, which a shallow tree recovers.
    assert scores["raw_tree_depth4"]["balanced_accuracy"] > 0.9


def test_grouped_cv_is_deterministic(tmp_path):
    path = make_data(tmp_path)
    first = baseline.run_grouped_cv(path, "approved", "customer_id", repeats=2)
    assert first == baseline.run_grouped_cv(path, "approved", "customer_id", repeats=2)
    assert first["customers"] == 60 and first["fold_seeds"] == [0, 1]


def test_expected_calibration_error():
    assert baseline.expected_calibration_error([0, 1], [0.0, 1.0]) == 0
    assert baseline.expected_calibration_error([0, 0], [0.9, 0.9]) == pytest.approx(0.9)


def test_prior_is_the_calibrated_reference(tmp_path):
    scores = baseline.run(make_data(tmp_path), "approved", "customer_id")["scores"]
    # Base-rate probabilities score p(1-p)-ish Brier; hard majority votes score the error rate.
    assert scores["prior"]["brier"] < scores["majority"]["brier"]
    assert scores["prior"]["roc_auc"] is None


def test_cluster_bootstrap_keeps_groups_together():
    y = np.array([0, 1] * 20)
    groups = np.repeat(np.arange(20), 2)  # each group holds one negative and one positive
    low, high = baseline.cluster_bootstrap_ci(y, y * 0.8 + 0.1, groups, roc_auc_score, 200)
    assert low == high == 1.0


def test_grouped_cv_bootstrap_intervals(tmp_path):
    result = baseline.run_grouped_cv(make_data(tmp_path), "approved", "customer_id",
                                     repeats=1, bootstrap=50)
    ci = result["customer_bootstrap_95ci_fold_seed_0"]
    assert ci["resamples"] == 50 and ci["prior"]["roc_auc"] is None
    low, high = ci["raw_logistic"]["roc_auc"]
    assert 0 <= low <= high <= 1
