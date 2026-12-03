"""Subject-role and adaptation-input guards, stdlib only, without models."""
import copy
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("prepare_identity_protocol",
                                            ROOT / "scripts/prepare_identity_protocol.py")
protocol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(protocol)


@pytest.fixture
def fixture(tmp_path):
    data = tmp_path / "images"
    rows = []
    for name in ("object_a", "object_b", "object_c", "pink_sunglasses"):
        (data / name).mkdir(parents=True)
        for index in range(4):
            image = data / name / f"{index}.jpg"
            image.write_bytes(f"synthetic integrity fixture:{name}:{index}".encode())
            rows.append({"product_id": name, "image_path": str(image), "class_noun": "toy",
                         "caption": "a photo of sks toy", "license": "CC-BY-4.0",
                         "source_url": "https://example.invalid/test", "attribution": "fixture",
                         "sha256": hashlib.sha256(image.read_bytes()).hexdigest()})
    metadata = tmp_path / "metadata.csv"
    with metadata.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return metadata, data, protocol.read_inventory(metadata, data)


def registry(inventory):
    return protocol.freeze(inventory, n_development=2)


def test_subject_roles_are_complete_deterministic_and_reserved(fixture):
    _, _, inventory = fixture
    frozen = registry(inventory)
    assert frozen == registry(dict(reversed(list(inventory.items()))))
    dev, final = map(set, frozen["roles"].values())
    assert not dev & final and dev | final == set(inventory)
    assert "pink_sunglasses" in final
    assert frozen["training_approved"] is False
    protocol.validate_registry(frozen)


@pytest.mark.parametrize("damage", ["overlap", "missing", "duplicate", "swapped", "wrong_task"])
def test_invalid_subject_registry_is_rejected(fixture, damage):
    frozen = registry(fixture[2])
    if damage == "overlap":
        frozen["roles"]["final"].append(frozen["roles"]["development"][0])
    elif damage == "missing":
        frozen["roles"]["final"].pop()
    elif damage == "duplicate":
        frozen["roles"]["development"].append(frozen["roles"]["development"][0])
    elif damage == "swapped":
        a, b = frozen["roles"]["development"], frozen["roles"]["final"]
        a[0], b[0] = b[0], a[0]
    else:
        frozen["task"] = "category_style"
    with pytest.raises(ValueError):
        protocol.validate_registry(frozen)


def test_modified_image_is_rejected(fixture):
    metadata, data, _ = fixture
    (data / "object_a/0.jpg").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        protocol.read_inventory(metadata, data)


def test_image_root_escape_is_rejected(fixture, tmp_path):
    metadata, _, _ = fixture
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(ValueError, match="outside"):
        protocol.read_inventory(metadata, other)


def test_unknown_license_is_rejected_before_preparation(fixture):
    metadata, data, _ = fixture
    metadata.write_text(metadata.read_text().replace("CC-BY-4.0", "unknown"))
    with pytest.raises(ValueError, match="licence"):
        protocol.read_inventory(metadata, data)


def test_prepare_one_subject_uses_own_views_only_and_no_validation_pool(fixture, tmp_path):
    _, data, inventory = fixture
    frozen = registry(inventory)
    subject = frozen["roles"]["development"][0]
    folder = tmp_path / "request"
    request = protocol.prepare_development(frozen, inventory, subject, data, folder)
    with (folder / "metadata.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4
    assert {r["product_id"] for r in rows} == {subject}
    assert {r["split"] for r in rows} == {"train"}
    assert request["validation_loader"] is None and request["training_approved"] is False
    assert request["base_revision"] is None and request["training_budget"] is None
    assert request["random_flip"] is False and request["prompt_pairs"] == 25
    assert request["evaluation_noise_seeds"] == [0, 1, 2, 3]
    for name, sha in request["files_sha256"].items():
        assert protocol.digest((folder / name).read_bytes()) == sha
    assert not list(folder.glob("*.yaml"))  # no executable training config


def test_final_subject_preparation_is_blocked(fixture, tmp_path):
    _, data, inventory = fixture
    folder = tmp_path / "request"
    with pytest.raises(ValueError, match="Only development"):
        protocol.prepare_development(registry(inventory), inventory, "pink_sunglasses", data, folder)
    assert not folder.exists()


def test_changed_inventory_cannot_be_used_with_frozen_registry(fixture, tmp_path):
    _, data, inventory = fixture
    frozen = registry(inventory)
    changed = copy.deepcopy(inventory)
    changed["object_a"]["class_noun"] = "another class"
    with pytest.raises(ValueError, match="inventory differs"):
        protocol.prepare_development(frozen, changed, frozen["roles"]["development"][0],
                                     data, tmp_path / "request")


def test_existing_run_is_preserved(fixture, tmp_path):
    _, data, inventory = fixture
    folder = tmp_path / "request"
    folder.mkdir()
    sentinel = folder / "existing.txt"
    sentinel.write_bytes(b"preserve")
    with pytest.raises(ValueError, match="must be new"):
        protocol.prepare_development(registry(inventory), inventory,
                                     registry(inventory)["roles"]["development"][0], data, folder)
    assert sentinel.read_bytes() == b"preserve"


def test_registry_write_is_exclusive_and_does_not_enter_dataset(fixture, tmp_path):
    _, data, _ = fixture
    target = tmp_path / "registry.json"
    protocol.write_new(target, "original")
    with pytest.raises(ValueError, match="already exists"):
        protocol.write_new(target, "replacement")
    with pytest.raises(ValueError, match="inside"):
        protocol.write_new(data / "new.json", "replacement", protected=(data,))
    assert target.read_text() == "original"


def test_missing_reserved_subject_is_rejected(fixture):
    inventory = dict(fixture[2])
    inventory.pop("pink_sunglasses")
    with pytest.raises(ValueError, match="absent"):
        registry(inventory)


def test_frozen_registry_is_text_only(fixture):
    frozen = registry(fixture[2])
    text = json.dumps(frozen)
    assert str(fixture[1]) not in text
    assert "synthetic integrity fixture" not in text
    assert frozen["image_count"] == 16
