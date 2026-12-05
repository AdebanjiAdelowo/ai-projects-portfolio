"""embedding_check.py: model pinning and provenance (mocked modules), development-only
guards, copy controls and report safety. CPU, synthetic; no model is loaded or downloaded."""
import csv
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("embedding_check", ROOT / "scripts" / "embedding_check.py")
emb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(emb)


# ── Mocked transformers / torch / huggingface_hub ─────────────────────────────

@pytest.fixture
def mocked_stack(monkeypatch, tmp_path):
    calls = []
    config_file = tmp_path / "config.json"
    config_file.write_text('{"model_type": "siglip"}')

    class Processor:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            calls.append(("processor", model_id, kwargs))
            return cls()

        def to_dict(self):
            return {"size": {"height": 224, "width": 224}}

    class Model:
        def __init__(self, commit):
            self.config = types.SimpleNamespace(_commit_hash=commit)

        def eval(self):
            return self

    class AutoModel:
        commit = emb.DEFAULT_REVISION

        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            calls.append(("model", model_id, kwargs))
            return Model(cls.commit)

    transformers = types.ModuleType("transformers")
    transformers.__version__ = "mock"
    transformers.AutoImageProcessor, transformers.AutoModel = Processor, AutoModel
    torch = types.ModuleType("torch")
    torch.__version__ = "mock"
    hub = types.ModuleType("huggingface_hub")
    hub.try_to_load_from_cache = lambda repo, filename, revision=None: (
        calls.append(("cache", repo, filename, revision)) or (str(config_file) if filename == "config.json" else None))
    for name, module in (("transformers", transformers), ("torch", torch), ("huggingface_hub", hub)):
        monkeypatch.setitem(sys.modules, name, module)
    return calls, AutoModel, config_file


def test_revision_and_offline_flag_reach_both_loaders(mocked_stack):
    calls, _, config_file = mocked_stack
    _, provenance = emb.load_embedder("org/model", revision=emb.DEFAULT_REVISION, local_files_only=True)
    loaders = [c for c in calls if c[0] in ("processor", "model")]
    assert [c[0] for c in loaders] == ["processor", "model"]
    assert all(c[1] == "org/model" and c[2] == {"revision": emb.DEFAULT_REVISION, "local_files_only": True}
               for c in loaders)
    assert {c[3] for c in calls if c[0] == "cache"} == {emb.DEFAULT_REVISION}
    assert provenance["revision_requested"] == provenance["resolved_commit"] == emb.DEFAULT_REVISION
    assert provenance["local_files_only"] is True
    assert provenance["processor_class"] == "Processor" and provenance["model_class"] == "Model"
    assert provenance["files_sha256"]["config.json"] == emb.sha256_file(config_file)
    assert provenance["files_sha256"]["model.safetensors"] is None  # not cached: recorded, not invented
    assert len(provenance["processor_config_sha256"]) == 64


def test_allow_download_is_explicit(mocked_stack):
    calls, _, _ = mocked_stack
    emb.load_embedder("org/model", revision="main", local_files_only=False)
    assert all(c[2]["local_files_only"] is False for c in calls if c[0] in ("processor", "model"))


def test_commit_mismatch_is_rejected(mocked_stack):
    _, auto_model, _ = mocked_stack
    auto_model.commit = "f" * 40
    with pytest.raises(ValueError, match="Loaded commit"):
        emb.load_embedder("org/model", revision=emb.DEFAULT_REVISION)


def test_commit_falls_back_to_cache_snapshot(mocked_stack, monkeypatch, tmp_path):
    # transformers 5 leaves config._commit_hash unset; the cache path names the snapshot.
    _, auto_model, _ = mocked_stack
    auto_model.commit = None
    snapshot = tmp_path / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    monkeypatch.setattr(sys.modules["huggingface_hub"], "try_to_load_from_cache",
                        lambda repo, filename, revision=None: str(snapshot / "config.json")
                        if filename == "config.json" else None)
    _, provenance = emb.load_embedder("org/model", revision="a" * 40)
    assert provenance["resolved_commit"] == "a" * 40
    with pytest.raises(ValueError, match="Loaded commit"):
        emb.load_embedder("org/model", revision="b" * 40)


def test_local_model_directory_provenance(mocked_stack, tmp_path):
    local = tmp_path / "local_model"
    local.mkdir()
    (local / "preprocessor_config.json").write_text("{}")
    _, provenance = emb.load_embedder(str(local), revision=None)
    assert provenance["files_sha256"]["preprocessor_config.json"] == emb.sha256_file(local / "preprocessor_config.json")


# ── CLI propagation, development-only guard, report safety ────────────────────

def colour_embedder(items):
    """Deterministic stand-in: normalised mean colour of a 2x2 thumbnail."""
    vectors = []
    for item in items:
        image = item if isinstance(item, Image.Image) else Image.open(item)
        v = np.asarray(image.convert("RGB").resize((2, 2)), dtype=float).ravel() + 1.0
        vectors.append(v / np.linalg.norm(v))
    return np.stack(vectors)


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.fixture
def dev_and_test(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for p in range(4):
        base = rng.integers(0, 255, 3)
        for v in range(2):
            canvas = np.full((48, 64, 3), 255, dtype=np.uint8)
            canvas[8 + 10 * v:30 + 10 * v, 6 + 12 * p:30 + 12 * p] = base
            path = tmp_path / f"p{p}_v{v}.png"
            Image.fromarray(canvas).save(path)
            rows.append({"product_id": f"P{p}", "image_path": str(path)})
    dev = write_csv(tmp_path / "dev.csv", rows[:6])
    test = write_csv(tmp_path / "test.csv", rows[6:])
    return dev, test, tmp_path


@pytest.fixture
def captured(monkeypatch):
    seen = {}

    def fake_loader(model, revision, local_files_only=True):
        seen.update(model=model, revision=revision, local_files_only=local_files_only)
        return colour_embedder, {"model_id": model, "revision_requested": revision,
                                 "local_files_only": local_files_only}

    monkeypatch.setattr(emb, "load_embedder", fake_loader)
    return seen


def test_cli_passes_model_revision_and_offline_flag(captured, dev_and_test):
    dev, test, tmp = dev_and_test
    emb.main(["describe", "--metadata", str(dev), "--holdout-csv", str(test), "--output", str(tmp / "a.json"),
              "--model", "org/m", "--revision", "abc123"])
    assert captured == {"model": "org/m", "revision": "abc123", "local_files_only": True}
    emb.main(["describe", "--metadata", str(dev), "--holdout-csv", str(test), "--output", str(tmp / "b.json"),
              "--allow-download"])
    assert captured == {"model": emb.DEFAULT_MODEL, "revision": emb.DEFAULT_REVISION, "local_files_only": False}
    report = json.loads((tmp / "a.json").read_text())
    assert report["embedding_model"]["revision_requested"] == "abc123"
    assert report["status"] == "descriptive" and report["includes_holdout_products"] is False


def test_holdout_products_are_refused_before_loading(captured, dev_and_test):
    dev, test, tmp = dev_and_test
    everything = write_csv(tmp / "all.csv", list(csv.DictReader(dev.open())) + list(csv.DictReader(test.open())))
    for command in ("describe", "controls"):
        with pytest.raises(ValueError, match="held-out products"):
            emb.main([command, "--metadata", str(everything), "--holdout-csv", str(test),
                      "--output", str(tmp / f"{command}.json")])
    assert captured == {}, "no model may be loaded for a refused run"
    with pytest.raises(ValueError, match="needs --holdout-csv"):
        emb.main(["controls", "--metadata", str(dev), "--output", str(tmp / "c.json")])
    emb.main(["describe", "--metadata", str(everything), "--holdout-csv", str(test), "--include-holdout-products",
              "--output", str(tmp / "labelled.json")])
    assert json.loads((tmp / "labelled.json").read_text())["includes_holdout_products"] is True


def test_reports_are_never_overwritten(captured, dev_and_test):
    dev, test, tmp = dev_and_test
    existing = tmp / "evidence.json"
    existing.write_text('{"earlier": true}')
    with pytest.raises(FileExistsError):
        emb.main(["describe", "--metadata", str(dev), "--holdout-csv", str(test), "--output", str(existing)])
    assert existing.read_text() == '{"earlier": true}' and captured == {}


# ── Copy controls ─────────────────────────────────────────────────────────────

def test_make_controls_is_deterministic_and_complete(tmp_path):
    image = Image.fromarray(np.random.default_rng(1).integers(0, 255, (40, 60, 3), dtype=np.uint8))
    a, b = emb.make_controls(image), emb.make_controls(image)
    assert set(a) == {"jpeg_q60", "resize_50pct", "center_crop_90pct", "hflip", "rotate_5deg", "brightness_115pct"}
    assert all(np.array_equal(np.asarray(a[k]), np.asarray(b[k])) for k in a)
    assert a["resize_50pct"].size == (30, 20) and a["center_crop_90pct"].size == (60, 40)


def test_control_rates_and_threshold_choice():
    thresholds = [0.90, 0.95, 0.99]
    rates = emb.control_rates({"known_copy": [1.0, 1.0], "jpeg": [0.97, 0.93]},
                              {"known_copy": [True, True], "jpeg": [True, False]},
                              distinct_same=[0.96, 0.80], distinct_different=[0.70], thresholds=thresholds)
    assert [r["detected_known_copy"] for r in rates] == [1.0, 1.0, 1.0]
    # The second JPEG copy's nearest reference is not its source, so it never counts.
    assert [r["detected_jpeg"] for r in rates] == [0.5, 0.5, 0.0]
    assert [r["false_flag_same_product"] for r in rates] == [0.5, 0.5, 0.0]
    assert emb.lowest_threshold_without_false_flags(rates, "false_flag_same_product")["threshold"] == 0.99
    assert emb.lowest_threshold_without_false_flags(rates, "false_flag_different_product")["threshold"] == 0.90


def test_controls_command_end_to_end(captured, dev_and_test):
    dev, test, tmp = dev_and_test
    emb.main(["controls", "--metadata", str(dev), "--holdout-csv", str(test), "--thresholds", "0.9", "1.0", "0.05",
              "--output", str(tmp / "controls.json")])
    report = json.loads((tmp / "controls.json").read_text())
    assert report["status"] == "exploratory_development_only" and "not a validated" in report["thresholds_status"]
    assert report["copy_nearest_is_source"]["known_copy"] == 1.0
    assert report["copy_similarity"]["known_copy"]["min"] == pytest.approx(1.0)
    assert [r["threshold"] for r in report["rates"]] == [0.9, 0.95, 1.0]
    assert report["images"] == 6 and report["products"] == 3


def test_screen_report_states_limits(captured, dev_and_test):
    dev, _, tmp = dev_and_test
    generated = tmp / "generated"
    generated.mkdir()
    Image.open(list(csv.DictReader(dev.open()))[0]["image_path"]).save(generated / "copy.png")
    emb.main(["screen", "--generated", str(generated), "--training-csv", str(dev), "--threshold", "0.999",
              "--output", str(tmp / "screen.json")])
    report = json.loads((tmp / "screen.json").read_text())
    assert report["flagged"] == 1 and report["status"] == "exploratory_screen"
    assert "not shown to be free of memorization" in report["thresholds_status"]
