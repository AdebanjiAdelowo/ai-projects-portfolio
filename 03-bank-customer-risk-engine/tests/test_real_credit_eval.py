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
    for prefix in ("BILL_AMT", "PAY_AMT"):
        for i in range(1, 7):
            frame[f"{prefix}{i}"] = rng.integers(0, 50_000, n)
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


def frozen(dataset, raw, tmp_path):
    _, y, row_id, groups = real.prepare(dataset, raw)
    manifest = tmp_path / "split.json"
    real.frozen_split(manifest, dataset, y, row_id, groups)
    return manifest, y, row_id, groups


def rewrite(manifest, edit):
    saved = json.loads(manifest.read_text())
    edit(saved["row_ids"])
    manifest.write_text(json.dumps(saved))


def test_replacing_a_test_id_with_another_existing_id_rejected(tmp_path):
    manifest, y, row_id, groups = frozen("south_german", south_german_like(), tmp_path)

    def replace(ids):
        ids["test"][0] = ids["train"][0]  # an existing id, now in two partitions; one row dropped
    rewrite(manifest, replace)
    with pytest.raises(ValueError, match="shares row ids"):
        real.frozen_split(manifest, "south_german", y, row_id, groups)


@pytest.mark.parametrize("edit, message", [
    (lambda ids: ids.pop("validation"), "exactly"),
    (lambda ids: ids.update(holdout=[1]), "exactly"),
    (lambda ids: ids.update(validation=[]), "nonempty"),
    (lambda ids: ids["test"].append(10**9), "not in the data"),
    (lambda ids: ids["test"].__setitem__(0, True), "non-integer"),
    (lambda ids: ids["test"].__setitem__(0, str(ids["test"][0])), "non-integer"),
    (lambda ids: ids["test"].append(ids["test"][0]), "repeats"),
    (lambda ids: ids["test"].pop(), "unassigned"),
])
def test_malformed_manifest_rejected(tmp_path, edit, message):
    manifest, y, row_id, groups = frozen("south_german", south_german_like(), tmp_path)
    rewrite(manifest, edit)
    with pytest.raises(ValueError, match=message):
        real.frozen_split(manifest, "south_german", y, row_id, groups)


def test_manifest_splitting_a_duplicate_group_rejected(tmp_path):
    raw = taiwan_like()  # IDs 1 and 2 have identical features
    manifest, y, row_id, groups = frozen("taiwan", raw, tmp_path)

    def separate(ids):
        home = next(name for name in ids if 1 in ids[name])
        other = next(name for name in ids if name != home)
        ids[home].remove(2) if 2 in ids[home] else None
        ids[other].append(2) if 2 not in ids[other] else None
        # keep coverage exact: move one id the other way
        donor = next(r for r in ids[other] if r not in (1, 2))
        ids[other].remove(donor)
        ids[home].append(donor)
    rewrite(manifest, separate)
    with pytest.raises(ValueError, match="group split"):
        real.frozen_split(manifest, "taiwan", y, row_id, groups)


def test_categories_are_learned_from_training_rows_only(tmp_path):
    raw = south_german_like()
    manifest, y, row_id, groups = frozen("south_german", raw, tmp_path)
    parts = real.frozen_split(manifest, "south_german", y, row_id, groups)
    raw.loc[parts["test"][:5], "verw"] = 99  # a purpose code that only the test rows have
    result = real.run("south_german", raw, manifest, resamples=20)
    assert result["unseen_category_rows"] == {"validation": 0, "test": 5}
    features, y, _, _ = real.prepare("south_german", raw)
    family, params, model = next(c for c in real.candidates(features) if c[0] == "hist_gbm")
    fitted = model.fit(features.iloc[parts["train"]], y.iloc[parts["train"]])
    encoder = fitted.named_steps["preprocess"].named_transformers_["nominal"]
    assert "99" not in encoder.categories_[encoder.feature_names_in_.tolist().index("verw")]
    probability = real.baseline.positive_probability(fitted, features.iloc[parts["test"]])
    assert np.isfinite(probability).all()


def test_test_only_feature_values_do_not_change_selection(tmp_path):
    raw = south_german_like()
    manifest, y, row_id, groups = frozen("south_german", raw, tmp_path)
    parts = real.frozen_split(manifest, "south_german", y, row_id, groups)
    first = real.run("south_german", raw, manifest, resamples=20)["results"]
    changed = raw.copy()
    changed.loc[parts["test"], "verw"] = 99
    second = real.run("south_german", changed, manifest, resamples=20)["results"]
    for family in ("logistic", "hist_gbm"):
        assert first[family]["validation_log_loss"] == second[family]["validation_log_loss"]


def full_size(dataset):
    spec = real.DATASETS[dataset]
    raw = (taiwan_like(spec["rows"]) if dataset == "taiwan" else south_german_like(spec["rows"]))
    target = raw[spec["target"]]
    raw[spec["target"]] = 1 - spec["positive_value"]
    raw.loc[raw.index[:spec["positives"]], spec["target"]] = spec["positive_value"]
    assert target.dtype == raw[spec["target"]].dtype
    return raw


@pytest.mark.parametrize("dataset", ["taiwan", "south_german"])
def test_declared_counts_enforced(dataset):
    spec = real.DATASETS[dataset]
    raw = full_size(dataset)
    real.validate_source(dataset, raw)
    raw.loc[raw.index[0], spec["target"]] = 1 - spec["positive_value"]
    with pytest.raises(ValueError, match="positives"):
        real.validate_source(dataset, raw)
    with pytest.raises(ValueError, match="positives"):
        real.validate_source(dataset, full_size(dataset).iloc[:-1])


@pytest.mark.parametrize("dataset, make", [("taiwan", taiwan_like),
                                           ("south_german", south_german_like)])
def test_schema_enforced(dataset, make):
    raw = make()
    with pytest.raises(ValueError, match="schema"):
        real.prepare(dataset, raw.drop(columns=raw.columns[3]))
    with pytest.raises(ValueError, match="schema"):
        real.prepare(dataset, raw.assign(extra=0))
    with pytest.raises(ValueError, match="schema"):
        real.prepare(dataset, raw[list(reversed(raw.columns))])
    with pytest.raises(ValueError, match="missing values"):
        missing = raw.astype(float)
        missing.iloc[0, 1] = np.nan
        real.prepare(dataset, missing)
    with pytest.raises(ValueError, match="integer"):
        real.prepare(dataset, raw.astype({raw.columns[2]: float}))


def test_interval_scope_reported(tmp_path):
    result = real.run("south_german", south_german_like(), tmp_path / "split.json", resamples=20)
    assert "excludes refitting and hyperparameter-selection" in result["interval_scope"]


@pytest.fixture
def inputs(tmp_path):
    source = tmp_path / "data" / "south_german.zip"
    source.parent.mkdir()
    source.write_bytes(b"archive")
    manifest = tmp_path / "splits" / "split.json"
    return tmp_path, source, manifest


def alias_cases(tmp_path, source, manifest):
    manifest.parent.mkdir(exist_ok=True)
    (tmp_path / "source_link").symlink_to(source)
    (tmp_path / "data_dir_link").symlink_to(source.parent, target_is_directory=True)
    (tmp_path / "splits_dir_link").symlink_to(manifest.parent, target_is_directory=True)
    existing = tmp_path / "results" / "old.json"
    existing.parent.mkdir()
    existing.write_text("{}")
    (tmp_path / "result_link").symlink_to(existing)
    (tmp_path / "dangling").symlink_to(tmp_path / "nowhere.json")
    return {
        "source itself": source,
        "symlink to source": tmp_path / "source_link",
        "via symlinked directory": tmp_path / "data_dir_link" / source.name,
        "dot-dot alias": tmp_path / "results" / ".." / "data" / source.name,
        "case variant of source": source.with_name(source.name.upper()),
        "manifest not yet written": manifest,
        "manifest via symlinked directory": tmp_path / "splits_dir_link" / manifest.name,
        "case variant of manifest": manifest.with_name("SPLIT.JSON"),
        "existing result": existing,
        "symlink to existing result": tmp_path / "result_link",
        "dangling symlink": tmp_path / "dangling",
    }


def test_output_aliases_rejected(inputs):
    tmp_path, source, manifest = inputs
    for name, output in alias_cases(tmp_path, source, manifest).items():
        with pytest.raises(ValueError):
            real.check_paths(source, manifest, output)
        assert source.read_bytes() == b"archive", name


def test_output_aliasing_an_existing_manifest_rejected(inputs):
    tmp_path, source, manifest = inputs
    manifest.parent.mkdir()
    manifest.write_text("{}")
    (tmp_path / "manifest_link").symlink_to(manifest)
    for output in (manifest, tmp_path / "manifest_link"):
        with pytest.raises(ValueError, match="exists|resolves"):
            real.check_paths(source, manifest, output)
    assert manifest.read_text() == "{}"


def test_manifest_aliasing_source_rejected(inputs):
    tmp_path, source, manifest = inputs
    (tmp_path / "hard").hardlink_to(source)
    for alias in (source, tmp_path / "data" / ".." / "data" / source.name, tmp_path / "hard"):
        with pytest.raises(ValueError, match="Manifest"):
            real.check_paths(source, alias, tmp_path / "new.json")


def test_fresh_output_accepted(inputs):
    tmp_path, source, manifest = inputs
    real.check_paths(source, manifest, tmp_path / "results" / "real_v1.json")


def test_write_new_never_replaces(tmp_path):
    target = tmp_path / "kept.json"
    target.write_text("original")
    (tmp_path / "link").symlink_to(target)
    for path in (target, tmp_path / "link"):
        with pytest.raises(FileExistsError):
            real.write_new(path, "new")
    assert target.read_text() == "original"


def test_main_refuses_before_reading_or_fitting(inputs, monkeypatch):
    tmp_path, source, manifest = inputs

    def forbidden(*args, **kwargs):
        raise AssertionError("work started before the output path was checked")
    for name in ("read_member", "parse", "validate_source", "run"):
        monkeypatch.setattr(real, name, forbidden)
    for output in alias_cases(tmp_path, source, manifest).values():
        with pytest.raises(SystemExit) as error:
            real.main(["--dataset", "south_german", "--source", str(source),
                       "--manifest", str(manifest), "--output", str(output)])
        assert error.value.code == 2
    assert source.read_bytes() == b"archive"


def test_main_writes_result_once(inputs, monkeypatch):
    tmp_path, source, manifest = inputs
    monkeypatch.setattr(real, "read_member", lambda dataset, path: b"")
    monkeypatch.setattr(real, "parse", lambda dataset, member: south_german_like())
    monkeypatch.setattr(real, "validate_source", lambda dataset, raw: None)
    output = tmp_path / "results" / "real_v1.json"
    argv = ["--dataset", "south_german", "--source", str(source), "--manifest", str(manifest),
            "--output", str(output), "--bootstrap", "20"]
    real.main(argv)
    assert json.loads(output.read_text())["status"] == "measured" and manifest.exists()
    first = output.read_text()
    with pytest.raises(SystemExit):
        real.main(argv)  # rerunning into the same file is refused
    assert output.read_text() == first and source.read_bytes() == b"archive"
