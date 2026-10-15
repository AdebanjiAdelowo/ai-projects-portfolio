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
