"""Quick-start tools refuse their known hazards (CPU, Pillow only).

curate_dataset.py: inputs sharing a filename, or outputs that already exist, stop
the run before anything is written. generate_captions.py: the split strategy must
be chosen explicitly, and the per-image split warns that it leaks products.
"""
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CURATE = ROOT / "scripts" / "curate_dataset.py"


def image(path, seed):
    rng = np.random.default_rng(seed)
    canvas = np.full((600, 600, 3), 255, dtype=np.uint8)
    canvas[100:400, 50 + 40 * seed:350 + 40 * seed] = rng.integers(0, 200, 3)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(path)
    return path


def curate(src, out):
    return subprocess.run([sys.executable, str(CURATE), "--input", str(src), "--output", str(out),
                           "--resolution", "64"], capture_output=True, text=True)


def test_curate_refuses_filename_collisions_before_writing(tmp_path):
    image(tmp_path / "raw" / "brand_a" / "front.jpg", 0)
    image(tmp_path / "raw" / "brand_b" / "front.jpg", 3)
    result = curate(tmp_path / "raw", tmp_path / "processed")
    assert result.returncode == 1 and "more than one input folder" in result.stderr
    assert not (tmp_path / "processed").exists()


def test_curate_never_overwrites_existing_outputs(tmp_path):
    image(tmp_path / "raw" / "front.jpg", 0)
    out = tmp_path / "processed"
    out.mkdir()
    (out / "front.jpg").write_bytes(b"earlier curated output")
    result = curate(tmp_path / "raw", out)
    assert result.returncode == 1 and "already exist" in result.stderr
    assert (out / "front.jpg").read_bytes() == b"earlier curated output"


def test_curate_clean_run_still_works(tmp_path):
    image(tmp_path / "raw" / "a" / "front.jpg", 0)
    image(tmp_path / "raw" / "b" / "side.jpg", 3)
    result = curate(tmp_path / "raw", tmp_path / "processed")
    assert result.returncode == 0, result.stderr
    assert sorted(p.name for p in (tmp_path / "processed").iterdir()) == ["front.jpg", "side.jpg"]


@pytest.fixture
def captions(monkeypatch):
    # torch/transformers are blocked: the guards must act before either is imported.
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "transformers", None)
    spec = importlib.util.spec_from_file_location("generate_captions", ROOT / "scripts" / "generate_captions.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_caption_split_strategy_is_required(captions, capsys):
    with pytest.raises(SystemExit) as exit_info:
        captions.main(["--image_dir", "x", "--output", "y.csv"])
    assert exit_info.value.code == 2 and "--split" in capsys.readouterr().err


def test_per_image_split_warns_before_loading_models(captions, capsys):
    with pytest.raises(ImportError):  # reached only after the warning
        captions.main(["--image_dir", "x", "--output", "y.csv", "--split", "image"])
    assert "per image, not per product" in capsys.readouterr().err
    assert captions.parse_args(["--image_dir", "x", "--output", "y", "--split", "none"]).split == "none"
