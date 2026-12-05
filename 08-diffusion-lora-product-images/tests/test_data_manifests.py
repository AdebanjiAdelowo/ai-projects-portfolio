"""CPU tests for dataset manifests, metadata validation, matched prompts and the
embedding threshold logic. Fixtures are fabricated; no network, model or GPU."""
import gzip
import importlib.util
import json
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


abo = load("build_abo_manifest")
db = load("build_dreambooth_manifest")
vm = load("validate_metadata")
prompts = load("make_eval_prompts")
emb = load("embedding_check")


def listing(item_id, brand, model, name, images, product_type="EYEWEAR", colour=None):
    out = {"item_id": item_id, "brand": [{"value": brand}], "item_name": [{"value": name}],
           "product_type": [{"value": product_type}], "main_image_id": images[0],
           "other_image_id": images[1:]}
    if model:
        out["model_number"] = [{"value": model}]
    if colour:
        out["color"] = [{"value": colour, "language_tag": "fr_FR"}]
    return out


# ── ABO ───────────────────────────────────────────────────────────────────────

def test_obsidian_colourways_share_a_frame_family():
    a = listing("A", "Obsidian Sunglasses", "OB 04 013P", "Polarized Square Frame 04", ["i1"])
    b = listing("B", "Obsidian Sunglasses", "OB 04 015P", "Polarized Square Frame 04", ["i2"])
    c = listing("C", "Obsidian Sunglasses", "OB 12 026N", "Oversized Round Frame 12", ["i3"])
    assert abo.frame_family(a) == abo.frame_family(b) == "obsidian-ob04"
    assert abo.frame_family(c) == "obsidian-ob12"


def test_non_eyewear_and_test_listings_are_excluded():
    dress = listing("D", "find.", "AN7465", "Women's Midi Shirt Dress With Slit", ["i"], "SUNGLASSES")
    test = listing("T", "Obsidian Sunglasses", "TEST001", "Obsidian - Gafas de sol para mujer", ["j"])
    ok = listing("O", "Naivo", "Sunglases_001", "naivo anteojos de sol", ["k"])
    assert "mislabelled" in abo.exclusion_reason(dress)
    assert "test" in abo.exclusion_reason(test)
    assert abo.exclusion_reason(ok) is None


def test_shared_packaging_image_is_dropped_not_merged():
    meta = {i: {"path": f"{i[:2]}/{i}.jpg", "width": "1000", "height": "800"}
            for i in ("case01", "f1a", "f1b", "f2a", "f2b", "dup01")}
    listings = [
        listing("A", "Obsidian Sunglasses", "OB 01 001P", "Sunglasses Aviator Frame 01", ["f1a", "case01", "dup01"]),
        listing("A2", "Obsidian Sunglasses", "OB 01 004P", "Sunglasses Aviator Frame 01", ["f1b", "dup01"]),
        listing("B", "Obsidian Sunglasses", "OB 02 009N", "Sunglasses Square Frame 02", ["f2a", "f2b", "case01"]),
    ]
    rows, excluded = abo.build(listings, meta, "/data")
    groups = {r["image_id"]: r["product_id"] for r in rows}
    # case01 spans two frame designs: excluded, so OB01 and OB02 stay separate groups.
    assert "case01" not in groups
    assert any(e.get("image_id") == "case01" for e in excluded)
    assert groups["f1a"] == groups["f1b"] == "obsidian-ob01" and groups["f2a"] == "obsidian-ob02"
    # An image shared within one family is kept once.
    assert [r["image_id"] for r in rows].count("dup01") == 1


def test_images_shared_across_brands_merge_groups():
    groups = abo.merge_shared_images({"A": "g1", "B": "g2", "C": "g3"},
                                     {"A": ["x"], "B": ["x", "y"], "C": ["z"]})
    assert groups["A"] == groups["B"] != groups["C"]


def test_abo_caption_uses_english_colour_part():
    item = listing("A", "Générique", "3218", "Sunglasses Istanbul Montures de lunettes, square", ["i"],
                   colour="Noir (Matt Black/Smoke 001)")
    assert abo.colour_of(item) == "matt black/smoke"
    assert abo.caption("sks", abo.shape_of(item), abo.colour_of(item)) == \
        "a product photo of sks sunglasses, matt black/smoke square frame, white background"


def test_load_listings_reads_gzipped_json_lines(tmp_path):
    folder = tmp_path / "listings" / "listings" / "metadata"
    folder.mkdir(parents=True)
    with gzip.open(folder / "listings_0.json.gz", "wt") as handle:
        handle.write(json.dumps({"item_id": "A"}) + "\n" + json.dumps({"item_id": "B"}) + "\n")
    assert [r["item_id"] for r in abo.load_listings(tmp_path)] == ["A", "B"]


# ── DreamBooth ────────────────────────────────────────────────────────────────

REFERENCES = """DreamBooth Dataset - References and Licenses

backpack:
(credit: https://unsplash.com/@laurachouette)
00: https://unsplash.com/photos/McufHC16mNg
01: https://unsplash.com/photos/9w8FA2Wwe9s

candle: Photos taken by Nataniel Ruiz

red_cartoon: Art by Someone (credit: https://example.org) - all permission to distribute and modify secured.
"""
CLASSES = "Classes\n\nsubject_name,class\nbackpack,backpack\ncandle,candle\nred_cartoon,cartoon\n"


def test_licence_parser_distinguishes_sources():
    entries = db.parse_licences(REFERENCES)
    assert entries["backpack"]["license"] == "Unsplash"
    assert entries["backpack"]["urls"] == {"00": "https://unsplash.com/photos/McufHC16mNg",
                                           "01": "https://unsplash.com/photos/9w8FA2Wwe9s"}
    assert entries["candle"]["license"] == "CC-BY-4.0" and "Nataniel Ruiz" in entries["candle"]["attribution"]
    assert entries["red_cartoon"]["license"] is None
    assert "00" not in entries  # URL lines are not subjects


@pytest.fixture
def dreambooth_dir(tmp_path):
    (tmp_path / "references_and_licenses.txt").write_text(REFERENCES)
    (tmp_path / "prompts_and_classes.txt").write_text(CLASSES)
    for subject, n in (("backpack", 2), ("candle", 2), ("red_cartoon", 1)):
        (tmp_path / subject).mkdir()
        for k in range(n):
            Image.new("RGB", (600, 600), (40 * k, 90, 200)).save(tmp_path / subject / f"{k:02d}.jpg")
    return tmp_path


def test_dreambooth_manifest_rows(dreambooth_dir):
    rows = db.build(dreambooth_dir, ["backpack", "candle"])
    assert {r["caption"] for r in rows} == {"a photo of sks backpack", "a photo of sks candle"}
    assert rows[0]["source_url"] == "https://unsplash.com/photos/McufHC16mNg"
    assert all(len(r["sha256"]) == 64 for r in rows)


def test_dreambooth_rejects_unvetted_or_unlisted_images(dreambooth_dir):
    with pytest.raises(ValueError, match="no vetted licence"):
        db.build(dreambooth_dir, ["red_cartoon"])
    Image.new("RGB", (600, 600)).save(dreambooth_dir / "backpack" / "02.jpg")  # no URL listed
    with pytest.raises(ValueError, match="no Unsplash source URL"):
        db.build(dreambooth_dir, ["backpack"])


# ── Metadata validation ───────────────────────────────────────────────────────

def photo(path, seed, size=(640, 600)):
    rng = np.random.default_rng(seed)
    canvas = np.full((size[1], size[0], 3), 255, dtype=np.uint8)
    top, left = rng.integers(0, size[1] // 2), rng.integers(0, size[0] // 2)
    canvas[top:top + size[1] // 3, left:left + size[0] // 3] = rng.integers(0, 200, 3)
    Image.fromarray(canvas).save(path)
    return str(path)


def row(product, path, **overrides):
    base = {"product_id": product, "image_path": path, "caption": f"a photo of sks {product}",
            "source": "test", "license": "CC-BY-4.0", "attribution": "fixture"}
    return base | overrides


def test_clean_manifest_passes(tmp_path):
    rows = [row(f"P{p}", photo(tmp_path / f"{p}_{v}.png", 10 * p + v)) for p in range(3) for v in range(2)]
    report = vm.validate(rows, trigger="sks", min_views=2)
    assert report["status"] == "ok", report["errors"]
    assert report["products"] == 3 and report["views_per_product"] == {"min": 2, "max": 2}


def test_validation_errors(tmp_path):
    good = photo(tmp_path / "a.png", 1)
    Image.open(good).resize((320, 300)).save(tmp_path / "small.png")
    (tmp_path / "broken.png").write_bytes(b"not an image")
    rows = [
        row("P0", good),
        row("P1", good),                                              # duplicate path
        row("P2", str(tmp_path / "small.png")),                       # too small + copy of P0
        row("P3", str(tmp_path / "broken.png")),                      # unreadable
        row("P4", photo(tmp_path / "b.png", 2), license="All rights reserved"),
        row("P5", photo(tmp_path / "c.png", 3), caption="a photo of a lamp"),  # no trigger
        row("P6", photo(tmp_path / "d.png", 4), attribution=""),
    ]
    errors = "\n".join(vm.validate(rows, trigger="sks", min_side=512)["errors"])
    for expected in ("duplicate image_path", "short side 300", "unreadable image", "licence",
                     "lacks trigger", "empty ['attribution']", "near-duplicate across products"):
        assert expected in errors, expected


def test_missing_columns_fail_fast():
    report = vm.validate([{"product_id": "P", "image_path": "x"}])
    assert report["status"] == "error" and "Missing columns" in report["errors"][0]


# ── Matched prompts ───────────────────────────────────────────────────────────

def test_identity_prompts_align_with_class_only_base():
    lora, base = prompts.identity_prompts("sneaker")
    assert len(lora) == len(base) == 25
    assert lora[0] == "a sks sneaker in the jungle" and base[0] == "a sneaker in the jungle"
    assert all("sks" not in b for b in base)


def test_category_prompts_strip_trigger_and_deduplicate():
    lora, base = prompts.category_prompts(["a photo of sks sunglasses, round", "a photo of sks sunglasses, round",
                                           "a photo of sks sunglasses, square"])
    assert lora == ["a photo of sks sunglasses, round", "a photo of sks sunglasses, square"]
    assert base == ["a photo of sunglasses, round", "a photo of sunglasses, square"]
    with pytest.raises(ValueError, match="lack the trigger"):
        prompts.category_prompts(["a photo of sunglasses"])


# ── Embedding descriptive statistics (synthetic unit vectors) ────────────────
# Fuller embedding_check tests, including model pinning and copy controls, are in
# test_embedding_check.py.

def unit(*v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def test_describe_reports_maxima_without_deriving_thresholds():
    embeddings = np.stack([unit(1, 0.1, 0), unit(1, 0.2, 0), unit(0, 1, 0.1), unit(0.1, 1, 0)])
    report = emb.describe(embeddings, ["A", "A", "B", "B"])
    within = embeddings @ embeddings.T
    assert report["max_same_product_similarity"] == pytest.approx(max(within[0, 1], within[2, 3]))
    assert report["max_different_product_similarity"] == pytest.approx(within[[0, 0, 1, 1], [2, 3, 2, 3]].max())
    assert not any(k.startswith("threshold_") for k in report)
    assert "exploratory" in report["thresholds_status"]
    generated = np.stack([embeddings[1], unit(1, 1, 1)])  # an exact copy, and a novel image
    nearest, best, flagged = emb.screen(generated, embeddings, report["max_same_product_similarity"])
    assert nearest[0] == 1 and flagged.tolist() == [True, False]
