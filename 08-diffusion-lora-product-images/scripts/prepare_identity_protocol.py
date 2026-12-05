"""Freeze subject roles and prepare development inputs; never load a model or train.

Subject personalization trains one adapter on its own subject's adaptation photos.
Final subjects are excluded from protocol tuning, not from their own adaptation.
The registry contains relative paths and hashes, not image bytes. Preparation of
final subjects is deliberately disabled until development choices are frozen.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = ROOT / "configs/eval/dreambooth_object_prompts.txt"
SEED = 20261027
LICENSES = {"CC-BY-4.0", "Unsplash"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_inventory(metadata, image_root):
    """Verify every recorded image hash; return a portable subject inventory.

    This checks provenance/integrity, not image quality or the legal validity of
    a source's licence assertion. Use validate_metadata.py before any training.
    """
    image_root = Path(image_root).resolve(strict=True)
    raw = Path(metadata).read_bytes()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    fields = {"product_id", "image_path", "caption", "class_noun", "license", "sha256",
              "source_url", "attribution"}
    require(fields <= set(reader.fieldnames or []), "Metadata lacks required provenance columns")
    subjects, paths, image_hashes = {}, set(), set()
    for row in reader:
        subject = row["product_id"].strip()
        require(subject and all(c.isalnum() or c == "_" for c in subject), "Invalid subject name")
        noun = row["class_noun"].strip()
        require(noun and "\n" not in noun and "\r" not in noun, "Invalid class noun")
        require(row["license"] in LICENSES, "Subject has no vetted licence category")
        require(row["source_url"].strip() and row["attribution"].strip(), "Missing source/attribution")
        require(row["caption"] == f"a photo of sks {noun}", "Unexpected adaptation caption")
        path = Path(row["image_path"]).resolve(strict=True)
        require(path.is_relative_to(image_root) and path.is_file(), "Image lies outside the dataset root")
        relative = path.relative_to(image_root).as_posix()
        require(relative not in paths, "Repeated image path")
        sha = digest(path.read_bytes())
        require(sha == row["sha256"], f"Image checksum mismatch: {relative}")
        require(sha not in image_hashes, "Exact duplicate image in subject inventory")
        paths.add(relative)
        image_hashes.add(sha)
        entry = subjects.setdefault(subject, {"class_noun": noun, "license": row["license"], "images": []})
        require(entry["class_noun"] == noun and entry["license"] == row["license"],
                "Conflicting subject class/licence metadata")
        entry["images"].append({"path": relative, "sha256": sha,
                                "source_url": row["source_url"], "attribution": row["attribution"]})
    require(bool(subjects), "Empty inventory")
    for entry in subjects.values():
        require(4 <= len(entry["images"]) <= 6, "Expected 4-6 adaptation views per subject")
        entry["images"].sort(key=lambda r: r["path"])
    return dict(sorted(subjects.items()))


def freeze(inventory, n_development=10, seed=SEED, reserved_final=("pink_sunglasses",)):
    require(isinstance(n_development, int) and not isinstance(n_development, bool)
            and 0 < n_development < len(inventory), "Invalid development subject count")
    require(len(set(reserved_final)) == len(reserved_final), "Repeated reserved subject")
    require(set(reserved_final) <= set(inventory), "Reserved final subject is absent")
    order = sorted((s for s in inventory if s not in reserved_final),
                   key=lambda s: (digest(f"{seed}:{s}".encode()), s))
    require(n_development <= len(order), "Reserved final subjects leave too few development subjects")
    development = sorted(order[:n_development])
    final = sorted(set(inventory) - set(development))
    return {"schema_version": 1, "task": "subject_identity_personalization",
            "task_selected_by_owner": "2026-10-27", "seed": seed,
            "partition_rule": "reserved eyewear subject final; remaining subjects sorted by SHA-256(seed:subject)",
            "reserved_final": sorted(reserved_final),
            "roles": {"development": development, "final": final},
            "subjects": inventory,
            "image_count": sum(len(s["images"]) for s in inventory.values()),
            "status": "subject roles frozen; development/training settings not yet selected",
            "training_approved": False,
            "caveat": "historical descriptive image similarities included all subjects; not a previously unseen blind split"}


def validate_registry(registry):
    require(registry.get("schema_version") == 1 and
            registry.get("task") == "subject_identity_personalization", "Wrong registry schema/task")
    roles = registry.get("roles", {})
    require(set(roles) == {"development", "final"}, "Wrong subject roles")
    for ids in roles.values():
        require(isinstance(ids, list) and ids and all(isinstance(x, str) for x in ids)
                and len(ids) == len(set(ids)), "Empty/repeated/invalid subject roles")
    development, final = set(roles["development"]), set(roles["final"])
    require(not development & final and development | final == set(registry["subjects"]),
            "Overlapping or incomplete subject roles")
    expected = freeze(registry["subjects"], len(development), registry["seed"], registry["reserved_final"])
    require(roles == expected["roles"], "Subject assignments differ from deterministic rule")
    require(registry.get("image_count") == expected["image_count"], "Registry image count differs")


def write_new(path, text, protected=()):
    path = Path(path)
    target = path.resolve()
    require(not path.exists() and not path.is_symlink(), "Output already exists or is a symlink")
    for root in protected:
        require(not target.is_relative_to(Path(root).resolve()), "Output lies inside an input directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as handle:
        handle.write(text)


def prepare_development(registry, inventory, subject, image_root, run_dir, templates=TEMPLATES):
    validate_registry(registry)
    require(subject in registry["roles"]["development"],
            "Only development subjects may be prepared; final protocol/training approval is pending")
    require(inventory == registry["subjects"], "Dataset inventory differs from the frozen registry")
    run_dir = Path(run_dir)
    require(not run_dir.exists() and not run_dir.is_symlink(), "Run directory must be new")
    require(not run_dir.resolve().is_relative_to(Path(image_root).resolve()), "Run directory lies in image inputs")
    entry = inventory[subject]
    template_bytes = Path(templates).read_bytes()
    patterns = [line.strip() for line in template_bytes.decode().splitlines()
                if line.strip() and not line.startswith("#")]
    require(len(patterns) == 25, "Expected the 25 frozen DreamBooth prompt templates")
    adapted = [p.format(token="sks", cls=entry["class_noun"]) for p in patterns]
    base = [" ".join(p.format(token="", cls=entry["class_noun"]).split()) for p in patterns]
    metadata = io.StringIO(newline="")
    writer = csv.DictWriter(metadata, fieldnames=["product_id", "file_path", "caption", "split", "sha256"],
                            lineterminator="\n")
    writer.writeheader()
    for image in entry["images"]:
        writer.writerow({"product_id": subject, "file_path": str(Path(image_root).resolve() / image["path"]),
                         "caption": f"a photo of sks {entry['class_noun']}", "split": "train",
                         "sha256": image["sha256"]})
    outputs = {"metadata.csv": metadata.getvalue(),
               "final_subjects.csv": "product_id\n" + "\n".join(registry["roles"]["final"]) + "\n",
               "lora_prompts.txt": "\n".join(adapted) + "\n",
               "base_prompts.txt": "\n".join(base) + "\n"}
    request = {"task": registry["task"], "subject": subject, "role": "development",
               "training_approved": False, "execution_status": "NOT_STARTED",
               "random_flip": False, "one_adapter_per_subject": True,
               "adaptation_views": len(entry["images"]), "validation_loader": None,
               "checkpoint_selection": "fixed step budget to be selected on development subjects only",
               "template_sha256": digest(template_bytes), "evaluation_noise_seeds": [0, 1, 2, 3],
               "prompt_pairs": len(adapted),
               "prompt_groups": {"scene_generalization": list(range(20)),
                                 "attribute_stress": list(range(20, 25))},
               "base_model": "stabilityai/stable-diffusion-xl-base-1.0",
               "base_revision": None, "platform": None, "training_budget": None,
               "pending": ["pinned base revision", "owner platform/resource approval",
                           "development candidate settings", "executed development-only copy controls"],
               "files_sha256": {name: digest(text.encode()) for name, text in outputs.items()}}
    # No executable training config is emitted: the model revision, platform and
    # budget have not been approved. Every image stays with its own adapter.
    outputs["request.json"] = json.dumps(request, indent=2) + "\n"
    run_dir.mkdir(parents=True, exist_ok=False)
    for name, text in outputs.items():
        write_new(run_dir / name, text)
    return request


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    frozen = sub.add_parser("freeze")
    frozen.add_argument("--output", type=Path, required=True)
    frozen.add_argument("--development-subjects", type=int, default=10)
    frozen.add_argument("--seed", type=int, default=SEED)
    frozen.add_argument("--reserved-final", nargs="+", default=["pink_sunglasses"])
    prepared = sub.add_parser("prepare-development")
    prepared.add_argument("--registry", type=Path, required=True)
    prepared.add_argument("--subject", required=True)
    prepared.add_argument("--run-dir", type=Path, required=True)
    for command in (frozen, prepared):
        command.add_argument("--metadata", type=Path, required=True)
        command.add_argument("--image-root", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "freeze":
        # Refuse overwrite before reading image data.
        require(not args.output.exists() and not args.output.is_symlink(), "Registry output already exists")
        inventory = read_inventory(args.metadata, args.image_root)
        registry = freeze(inventory, args.development_subjects, args.seed, args.reserved_final)
        validate_registry(registry)
        write_new(args.output, json.dumps(registry, indent=2) + "\n",
                  protected=(args.image_root,))
        print(json.dumps({"subjects": len(inventory), "images": registry["image_count"],
                          "roles": registry["roles"], "training_approved": False}, indent=2))
    else:
        registry = json.loads(args.registry.read_text())
        validate_registry(registry)
        require(args.subject in registry["roles"]["development"], "Final subjects cannot be prepared yet")
        request = prepare_development(registry, read_inventory(args.metadata, args.image_root),
                                      args.subject, args.image_root, args.run_dir)
        print(json.dumps(request, indent=2))


if __name__ == "__main__":
    main()
