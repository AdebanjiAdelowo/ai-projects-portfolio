"""evaluate_heldout.py: input verification and output protection on synthetic data.

No network, weights or real dataset: a three-row dataset is written per test.
"""

import importlib.util
import io
import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.evaluation import inputs
from src.evaluation.inputs import InputVerificationError, encode_mask_png, sha256

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_heldout.py"


@pytest.fixture(scope="module")
def evaluate():
    spec = importlib.util.spec_from_file_location("evaluate_heldout", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_dataset(root: Path, n: int = 3) -> Path:
    """Write images, masks and a version-2 manifest the way the exporter does."""
    data = root / "data"
    (data / "images").mkdir(parents=True)
    (data / "masks").mkdir()
    records = []
    for i in range(n):
        image = np.full((24, 32, 3), 230, np.uint8)
        image[6:18, 8:24] = (40, 80, 160)
        buf = io.BytesIO()
        Image.fromarray(image).save(buf, format="PNG")
        mask = np.zeros((24, 32), bool)
        mask[6:18, 8:24] = True
        mask_png = encode_mask_png(mask)
        stem = f"fg_{i:03d}"
        (data / "images" / f"{stem}.png").write_bytes(buf.getvalue())
        (data / "masks" / f"{stem}.png").write_bytes(mask_png)
        records.append({
            "stem": stem, "row": i, "image_sha256": sha256(buf.getvalue()),
            "image_file": f"images/{stem}.png", "image_file_sha256": sha256(buf.getvalue()),
            "mask_file": f"masks/{stem}.png", "mask_file_sha256": sha256(mask_png),
            "source_mask_sha256": "0" * 64, "width": 32, "height": 24,
            "bbox_xyxy": [8, 6, 24, 18], "cluster": i, "image_group": i,
        })
    manifest = {"manifest_version": 2, "dataset": inputs.REPO, "revision": inputs.REVISION,
                "parquet_sha256": inputs.PARQUET_SHA256, "license": "MIT (dataset card)",
                "records": records}
    (data / "manifest.json").write_text(json.dumps(manifest))
    return data


def snapshot(directory: Path) -> dict[str, bytes]:
    return {str(p.relative_to(directory)): p.read_bytes()
            for p in sorted(directory.rglob("*")) if p.is_file()}


@pytest.fixture
def loads(evaluate, monkeypatch):
    """Record every predictor (model) construction."""
    calls = []
    real = evaluate.build_predictor
    monkeypatch.setattr(evaluate, "build_predictor",
                        lambda name, device: calls.append(name) or real(name, device))
    return calls


def run(evaluate, data: Path, output: Path):
    evaluate.main(["--data", str(data), "--protocol", "box", "--methods", "box_fill",
                   "center_rectangle", "--n-boot", "50", "--output", str(output)])


def test_clean_run_records_verified_inputs(evaluate, tmp_path, loads):
    data = make_dataset(tmp_path)
    out = tmp_path / "results" / "r.json"
    run(evaluate, data, out)
    result = json.loads(out.read_bytes())
    assert loads == ["box_fill", "center_rectangle"]
    assert result["dataset"]["verified_files"] == 6
    assert result["dataset"]["manifest_sha256"] == sha256((data / "manifest.json").read_bytes())
    assert result["summary"]["box_fill"]["iou"]["mean"] == pytest.approx(16 * 12 / (18 * 14), abs=1e-6)  # box + 1 px per side
    assert not list(out.parent.glob(".*.tmp"))


# ---------------------------------------------------------------------------
# Corrupted inputs: rejected before any model is constructed
# ---------------------------------------------------------------------------

def corrupt_image_byte(data):
    path = data / "images" / "fg_001.png"
    raw = bytearray(path.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    path.write_bytes(bytes(raw))


def replace_mask_with_valid_png(data):
    """A well-formed mask with different content: only the hash can catch it."""
    path = data / "masks" / "fg_002.png"
    path.write_bytes(encode_mask_png(np.ones((24, 32), bool)))


def delete_mask(data):
    (data / "masks" / "fg_000.png").unlink()


def symlink_image(data):
    path = data / "images" / "fg_000.png"
    target = data.parent / "elsewhere.png"
    target.write_bytes(path.read_bytes())
    path.unlink()
    path.symlink_to(target)


def edit_manifest(change):
    def apply(data):
        manifest = json.loads((data / "manifest.json").read_text())
        change(manifest)
        (data / "manifest.json").write_text(json.dumps(manifest))
    return apply


@pytest.mark.parametrize("corrupt, message", [
    (corrupt_image_byte, "SHA-256"),
    (replace_mask_with_valid_png, "SHA-256"),
    (delete_mask, "missing"),
    (symlink_image, "not a regular file"),
    (edit_manifest(lambda m: m.pop("manifest_version")), "version"),
    (edit_manifest(lambda m: m.update(revision="main")), "revision"),
    (edit_manifest(lambda m: m["records"][0].update(mask_file="../../x.png")), "not allowed"),
    (edit_manifest(lambda m: m["records"][0].update(image_file="/etc/hosts")), "not allowed"),
    (edit_manifest(lambda m: m["records"][1].update(mask_file_sha256="f" * 64)), "SHA-256"),
])
def test_corrupted_inputs_are_rejected_before_loading(evaluate, tmp_path, loads, corrupt, message):
    data = make_dataset(tmp_path)
    corrupt(data)
    out = tmp_path / "r.json"
    with pytest.raises(InputVerificationError, match=message):
        run(evaluate, data, out)
    assert loads == [] and not os.path.lexists(out)


def test_limit_verifies_exactly_the_scored_rows(evaluate, tmp_path, loads):
    data = make_dataset(tmp_path)
    (data / "masks" / "fg_002.png").unlink()  # row 2 only
    out = tmp_path / "first_two.json"
    evaluate.main(["--data", str(data), "--methods", "box_fill", "--limit", "2",
                   "--n-boot", "10", "--output", str(out)])
    assert json.loads(out.read_bytes())["dataset"]["verified_files"] == 4
    with pytest.raises(InputVerificationError, match="missing"):
        evaluate.main(["--data", str(data), "--methods", "box_fill",
                       "--n-boot", "10", "--output", str(tmp_path / "all.json")])


# ---------------------------------------------------------------------------
# Output protection: existing files and inputs are never written
# ---------------------------------------------------------------------------

def test_existing_output_is_preserved(evaluate, tmp_path, loads):
    data = make_dataset(tmp_path)
    out = tmp_path / "evidence.json"
    out.write_bytes(b"earlier measured result")
    with pytest.raises(evaluate.OutputPathError, match="already exists"):
        run(evaluate, data, out)
    assert out.read_bytes() == b"earlier measured result" and loads == []


@pytest.mark.parametrize("target", ["manifest.json", "masks/fg_000.png", "images/new.json", "."])
def test_output_inside_inputs_is_rejected(evaluate, tmp_path, loads, target):
    data = make_dataset(tmp_path)
    before = snapshot(data)
    with pytest.raises(evaluate.OutputPathError):
        run(evaluate, data, data / target)
    assert snapshot(data) == before and loads == []


def test_output_through_symlinked_directory_into_inputs_is_rejected(evaluate, tmp_path, loads):
    data = make_dataset(tmp_path)
    before = snapshot(data)
    (tmp_path / "results").symlink_to(data / "masks")
    with pytest.raises(evaluate.OutputPathError, match="inside the input"):
        run(evaluate, data, tmp_path / "results" / "new.json")
    assert snapshot(data) == before and loads == []


@pytest.mark.parametrize("dangling", [False, True])
def test_symlink_output_is_rejected(evaluate, tmp_path, loads, dangling):
    data = make_dataset(tmp_path)
    before = snapshot(data)
    link = tmp_path / "out.json"
    link.symlink_to(tmp_path / "nowhere.json" if dangling else data / "masks" / "fg_000.png")
    with pytest.raises(evaluate.OutputPathError, match="already exists"):
        run(evaluate, data, link)
    assert snapshot(data) == before and loads == []
    assert not (tmp_path / "nowhere.json").exists()


def test_output_created_during_run_is_not_replaced(evaluate, tmp_path, monkeypatch):
    """The start-up check passes, another writer creates the file, publishing must fail."""
    data = make_dataset(tmp_path)
    out = tmp_path / "r.json"
    real = evaluate.build_predictor

    def racing(name, device):
        if not out.exists():
            out.write_bytes(b"other writer")
        return real(name, device)

    monkeypatch.setattr(evaluate, "build_predictor", racing)
    with pytest.raises(evaluate.OutputPathError, match="appeared during the run"):
        run(evaluate, data, out)
    assert out.read_bytes() == b"other writer"
    (kept,) = tmp_path.glob(".r.json.*.tmp")  # the computed result is not lost
    assert json.loads(kept.read_bytes())["summary"]
