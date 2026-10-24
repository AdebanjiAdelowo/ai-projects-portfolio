"""Offline tests of the real-data harness on small synthetic tables in each source's layout."""
import importlib.util
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location(
    "real_credit_eval", Path(__file__).resolve().parents[1] / "scripts" / "real_credit_eval.py")
real = importlib.util.module_from_spec(spec)
spec.loader.exec_module(real)


def taiwan_like(n=400, seed=0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"ID": np.arange(1, n + 1),
                          "LIMIT_BAL": rng.integers(1, 50, n) * 10_000,
                          "SEX": rng.integers(1, 3, n), "EDUCATION": rng.integers(0, 7, n),
                          "MARRIAGE": rng.integers(0, 4, n), "AGE": rng.integers(21, 70, n)})
    for k in ("0", "2", "3", "4", "5", "6"):
        frame[f"PAY_{k}"] = rng.integers(-2, 4, n)
    risk = 1 / (1 + np.exp(-(frame["PAY_0"] - 1)))
    frame["default payment next month"] = (rng.random(n) < risk).astype(int)
    # Two rows with identical features must land in the same partition.
    frame.loc[1, frame.columns[1:-1]] = frame.loc[0, frame.columns[1:-1]].to_numpy()
    return frame


def south_german_like(n=300, seed=0):
    rng = np.random.default_rng(seed)
    columns = ["laufkont", "laufzeit", "moral", "verw", "hoehe", "sparkont", "beszeit", "rate",
               "famges", "buerge", "wohnzeit", "verm", "alter", "weitkred", "wohn", "bishkred",
               "beruf", "pers", "telef", "gastarb"]
    frame = pd.DataFrame({c: rng.integers(1, 5, n) for c in columns})
    frame["laufzeit"] = rng.integers(4, 72, n)
    frame["kredit"] = (rng.random(n) < 1 / (1 + np.exp(frame["laufzeit"] / 12 - 3))).astype(int)
    return frame


@pytest.fixture(autouse=True)
def small_grid(monkeypatch):
    monkeypatch.setattr(real, "LOGISTIC_C", (0.1, 1.0))
    monkeypatch.setattr(real, "GBM_GRID", [(0.1, 15, 20, 0.0), (0.1, 15, 100, 1.0)])


@pytest.fixture(params=[("taiwan", taiwan_like), ("south_german", south_german_like)])
def table(request):
    return request.param[0], request.param[1]()


def test_target_means_default(table):
    dataset, raw = table
    _, y, _, _ = real.prepare(dataset, raw)
    if dataset == "south_german":
        assert (y == (raw["kredit"] == 0)).all()  # kredit 0 = bad credit
    else:
        assert (y == raw["default payment next month"]).all()


def test_ids_and_target_never_features(table):
    dataset, raw = table
    features, _, _, _ = real.prepare(dataset, raw)
    assert not {"ID", "default payment next month", "kredit"} & set(features)


def test_drop_protected(table):
    dataset, raw = table
    features, _, _, _ = real.prepare(dataset, raw, drop_protected=True)
    assert not set(real.DATASETS[dataset]["protected"]) & set(features)


def test_split_is_frozen_disjoint_and_complete(table, tmp_path):
    dataset, raw = table
    _, y, row_id, groups = real.prepare(dataset, raw)
    manifest = tmp_path / "split.json"
    first = real.frozen_split(manifest, dataset, y, row_id, groups)
    again = real.frozen_split(manifest, dataset, y, row_id, groups)
    for name in first:
        assert sorted(first[name]) == sorted(again[name])
    assert sum(map(len, first.values())) == len(raw)
    assert abs(len(first["test"]) / len(raw) - 0.2) < 0.05
    saved = json.loads(manifest.read_text())
    assert set(saved["row_ids"]) == {"train", "validation", "test"}


def test_duplicate_feature_rows_share_a_partition():
    raw = taiwan_like()
    _, y, row_id, groups = real.prepare("taiwan", raw)
    assert groups.iloc[0] == groups.iloc[1]
    parts = real.make_split(y, groups)
    where = {name: {0, 1} & set(rows) for name, rows in parts.items()}
    assert sum(bool(v) for v in where.values()) == 1


def test_manifest_for_other_data_rejected(tmp_path):
    raw = south_german_like()
    _, y, row_id, groups = real.prepare("south_german", raw)
    manifest = tmp_path / "split.json"
    real.frozen_split(manifest, "south_german", y, row_id, groups)
    with pytest.raises(ValueError, match="different data"):
        real.frozen_split(manifest, "taiwan", y, row_id, groups)


def test_test_labels_do_not_influence_selection(tmp_path):
    raw = south_german_like()
    first = real.run("south_german", raw, tmp_path / "split.json", resamples=20)
    test_rows = np.array(json.loads((tmp_path / "split.json").read_text())["row_ids"]["test"]) - 1
    shuffled = raw.copy()
    shuffled.loc[test_rows, "kredit"] = np.random.default_rng(1).permutation(
        shuffled.loc[test_rows, "kredit"].to_numpy())
    second = real.run("south_german", shuffled, tmp_path / "split.json", resamples=20)
    for family in ("logistic", "hist_gbm"):
        assert first["results"][family]["selected_params"] == second["results"][family]["selected_params"]
        assert first["results"][family]["validation_log_loss"] == second["results"][family]["validation_log_loss"]


def test_reports_baselines_with_intervals(tmp_path):
    result = real.run("taiwan", taiwan_like(), tmp_path / "split.json", resamples=30)["results"]
    assert {"majority", "prior", "logistic", "hist_gbm"} <= set(result)
    assert result["prior"]["test"]["roc_auc"] is None
    low, high = result["logistic"]["test_95ci"]["roc_auc"]
    assert low <= result["logistic"]["test"]["roc_auc"] <= high
    assert result["prior"]["test"]["brier"] < result["majority"]["test"]["brier"]
    diff = result["paired_hist_gbm_minus_logistic"]["roc_auc"]
    assert diff["95ci"][0] <= diff["point"] <= diff["95ci"][1]


def test_unpinned_source_rejected(tmp_path):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("SouthGermanCredit.asc", "kredit\n1\n")
    path = tmp_path / "fake.zip"
    path.write_bytes(buffer.getvalue())
    with pytest.raises(ValueError, match="pinned"):
        real.read_member("south_german", path)
