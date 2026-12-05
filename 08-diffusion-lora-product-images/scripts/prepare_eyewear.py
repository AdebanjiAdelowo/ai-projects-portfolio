"""Materialize the frozen one-product experiment without copying any photos."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--training-images-only", action="store_true",
                        help="Use after verifying references on a separate machine")
    args = parser.parse_args()
    configs = Path(__file__).resolve().parents[1] / "configs"
    plan = json.loads((configs / "eyewear_identity_v1.json").read_text())
    output = args.output.resolve()
    rows = []
    for image in plan["images"]:
        path = (args.photos / image["file"]).resolve()
        if image["role"] == "excluded" or (args.training_images_only and image["role"] == "reference"):
            continue
        if hashlib.sha256(path.read_bytes()).hexdigest() != image["sha256"]:
            raise ValueError(f"Image hash differs: {path}")
        if image["role"] == "train":
            rows.append((str(path), image["caption"], "train"))
    output.mkdir(parents=True, exist_ok=False)
    with (output / "train.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("file_path", "caption", "split"))
        writer.writerows(rows)
    settings = plan["evaluation"]
    (output / "prompts.txt").write_text("\n".join(settings["prompts"]) + "\n")
    config = json.loads((configs / "identity_kaggle_smoke_v1.json").read_text())
    config["model"]["local_files_only"] = False
    config["dataset"].update(image_dir=str(args.photos.resolve()),
                             metadata_file=str(output / "train.csv"),
                             resolution=settings["resolution"])
    config["training"].update(output_dir=str(output / "adapter"), max_train_steps=120,
                              checkpointing_steps=60, lr_warmup_steps=10)
    config["validation"]["validation_steps"] = 121
    config["logging"]["run_name"] = "eyewear-identity-v1"
    (output / "train.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
