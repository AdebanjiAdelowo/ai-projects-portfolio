import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location(
    "split_products", Path(__file__).resolve().parents[1] / "scripts/split_products.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def rows():
    return [{"product_id": f"sku-{i}", "image_path": f"img-{i}-{j}.jpg"}
            for i in range(12) for j in range(2)]


def test_disjoint_deterministic_splits():
    a = mod.split_rows(rows(), seed=42)
    b = mod.split_rows(list(reversed(rows())), seed=42)
    assert mod.validate_no_product_overlap(a)
    assert {name: {r["product_id"] for r in part} for name, part in a.items()} == {
        name: {r["product_id"] for r in part} for name, part in b.items()}
    assert sum(len(part) for part in a.values()) == 24


def test_duplicate_image_rejected():
    data = rows()
    data.append(dict(data[0]))
    with pytest.raises(ValueError, match="Duplicate"):
        mod.split_rows(data)


def test_leakage_rejected():
    partitions = {"train": [{"product_id": "sku1"}],
                  "validation": [{"product_id": "sku1"}], "test": []}
    with pytest.raises(ValueError, match="leakage"):
        mod.validate_no_product_overlap(partitions)


def test_split_cli_preserves_caption_and_product_groups(tmp_path):
    import csv
    import json
    import subprocess
    import sys

    project = Path(__file__).resolve().parents[1]
    metadata = tmp_path / "metadata.csv"
    data = [{**row, "caption": f"Photo of {row['product_id']}"}
            for row in rows()]
    with metadata.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["product_id", "image_path", "caption"])
        writer.writeheader()
        writer.writerows(data)
    output = tmp_path / "splits"
    subprocess.run([sys.executable, str(project / "scripts/split_products.py"),
                    "--metadata", str(metadata), "--output-dir", str(output),
                    "--seed", "42", "--training-metadata", str(tmp_path / "trainer.csv")], check=True, capture_output=True, text=True)
    partitions = {}
    for name in ("train", "validation", "test"):
        with (output / f"{name}.csv").open(newline="", encoding="utf-8") as handle:
            partitions[name] = list(csv.DictReader(handle))
        assert partitions[name]
        assert all(item["caption"].startswith("Photo of ") for item in partitions[name])
    assert mod.validate_no_product_overlap(partitions)
    with (tmp_path / "trainer.csv").open(newline="", encoding="utf-8") as handle:
        training = list(csv.DictReader(handle))
    assert {r["split"] for r in training} == {"train", "val"}
    assert {r["file_path"] for r in training}.isdisjoint(
        {r["image_path"] for r in partitions["test"]})
    assert len(training) == len(partitions["train"]) + len(partitions["validation"])
    manifest = json.loads((output / "split_manifest.json").read_text())
    assert manifest["seed"] == 42
    assert sum(item["images"] for item in manifest["partitions"].values()) == len(data)


def test_split_cli_rejects_invalid_schema(tmp_path):
    import csv
    import subprocess
    import sys

    project = Path(__file__).resolve().parents[1]
    metadata = tmp_path / "metadata.csv"
    with metadata.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file_path", "caption"])
        writer.writeheader()
        writer.writerow({"file_path": "one.png", "caption": "Product"})
    output = tmp_path / "splits"
    result = subprocess.run(
        [sys.executable, str(project / "scripts/split_products.py"),
         "--metadata", str(metadata), "--output-dir", str(output)],
        capture_output=True, text=True)
    assert result.returncode != 0
    assert "product_id and image_path" in result.stderr
    assert not output.exists()
