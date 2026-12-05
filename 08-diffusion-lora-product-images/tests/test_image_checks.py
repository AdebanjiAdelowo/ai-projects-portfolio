"""CPU tests for image fingerprints, cross-partition leakage and memorization screening."""
import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ih = load("image_hash")
split = load("split_products")
mem = load("memorization_check")


def product_image(path, seed, size=(64, 48)):
    rng = np.random.default_rng(seed)
    canvas = np.full((size[1], size[0], 3), 255, dtype=np.uint8)
    top, left = rng.integers(0, size[1] // 2), rng.integers(0, size[0] // 2)
    canvas[top:top + size[1] // 2, left:left + size[0] // 3] = rng.integers(0, 200, 3)
    canvas[rng.integers(0, size[1]), :] = rng.integers(0, 255, 3)
    Image.fromarray(canvas).save(path)
    return path


@pytest.fixture
def catalogue(tmp_path):
    rows = []
    for p in range(10):
        for v in range(2):
            path = product_image(tmp_path / f"p{p}_v{v}.png", seed=100 * p + v)
            rows.append({"product_id": f"P{p}", "image_path": str(path), "caption": f"item {p}"})
    return tmp_path, rows


def test_dhash_survives_resize_and_reencode(tmp_path):
    original = product_image(tmp_path / "a.png", 1)
    Image.open(original).resize((192, 144)).convert("RGB").save(tmp_path / "b.jpg", quality=80)
    a, b = ih.fingerprint(original), ih.fingerprint(tmp_path / "b.jpg")
    assert a["sha256"] != b["sha256"]
    assert ih.is_near_duplicate(a, b)
    other = ih.fingerprint(product_image(tmp_path / "c.png", 2))
    assert not ih.is_near_duplicate(a, other)


def test_same_layout_different_colour_is_not_a_duplicate(tmp_path):
    for name, colour in (("red", (220, 20, 20)), ("blue", (20, 20, 220))):
        canvas = np.full((48, 64, 3), 255, dtype=np.uint8)
        canvas[:, :40] = colour
        Image.fromarray(canvas).save(tmp_path / f"{name}.png")
    red, blue = ih.fingerprint(tmp_path / "red.png"), ih.fingerprint(tmp_path / "blue.png")
    assert ih.hamming(red["dhash"], blue["dhash"]) <= 4  # dHash alone would collide
    assert not ih.is_near_duplicate(red, blue)


def test_distinct_products_pass_content_check(catalogue):
    _, rows = catalogue
    report = split.check_image_content(split.split_rows(rows, seed=1))
    assert report["images_checked"] == 20 and report["near_duplicates_crossing_partitions"] == 0


def test_same_image_under_another_product_in_another_partition_is_rejected(catalogue):
    tmp_path, rows = catalogue
    partitions = split.split_rows(rows, seed=1)
    test_image = partitions["test"][0]["image_path"]
    copy = tmp_path / "relisted.jpg"
    Image.open(test_image).resize((128, 96)).convert("RGB").save(copy, quality=85)
    partitions["train"].append({"product_id": "P_relisted", "image_path": str(copy), "caption": "x"})
    with pytest.raises(ValueError, match="Image leakage"):
        split.check_image_content(partitions)
    report = split.check_image_content(partitions, on_near="warn")
    assert report["near_duplicates_crossing_partitions"] == 1
    # A byte-identical copy is rejected even in warn mode.
    partitions["train"][-1]["image_path"] = test_image
    with pytest.raises(ValueError, match="Image leakage"):
        split.check_image_content(partitions, on_near="warn")


def test_split_cli_writes_content_report(catalogue):
    tmp_path, rows = catalogue
    metadata = tmp_path / "meta.csv"
    with metadata.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["product_id", "image_path", "caption"])
        writer.writeheader()
        writer.writerows(rows)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "split_products.py"), "--metadata",
                    str(metadata), "--output-dir", str(tmp_path / "splits"), "--check-image-content"],
                   check=True, capture_output=True)
    manifest = json.loads((tmp_path / "splits" / "split_manifest.json").read_text())
    assert manifest["image_content_check"]["images_checked"] == 20


def test_memorization_screen_flags_copies_only(catalogue):
    tmp_path, rows = catalogue
    training = [r["image_path"] for r in rows[:10]]
    generated = tmp_path / "generated"
    generated.mkdir()
    Image.open(training[3]).resize((256, 192)).convert("RGB").save(generated / "copy.jpg", quality=80)
    product_image(generated / "novel.png", seed=999)
    report = mem.check(sorted(generated.iterdir()), training)
    flagged = {Path(r["generated"]).name: r["flagged"] for r in report["per_image"]}
    assert flagged == {"copy.jpg": True, "novel.png": False}
