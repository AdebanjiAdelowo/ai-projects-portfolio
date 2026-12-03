"""Score paired images against identical text, dropping the identity trigger."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

MODEL = "openai/clip-vit-base-patch32"
REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    manifest = args.run_dir / "pairs.json"
    pairs = json.loads(manifest.read_text())["pairs"]
    model = CLIPModel.from_pretrained(MODEL, revision=REVISION).eval()
    processor = CLIPProcessor.from_pretrained(MODEL, revision=REVISION)
    scores = []
    with torch.inference_mode():
        for pair in pairs:
            text = pair["base_prompt"].replace("sks ", "")
            if text != pair["lora_prompt"].replace("sks ", ""):
                raise ValueError("Both models must be scored against the same text")
            paths = [args.run_dir / pair[f"{variant}_image"] for variant in ("base", "lora")]
            images = []
            for path in paths:
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
            inputs = processor(text=[text], images=images, return_tensors="pt", padding=True)
            result = model(**inputs)
            cosine = (result.logits_per_image[:, 0] / model.logit_scale.exp()).tolist()
            scores.append({"seed": pair["seed"], "prompt": text, "base": cosine[0],
                           "lora": cosine[1], "lora_minus_base": cosine[1] - cosine[0],
                           "images_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                             for p in paths}})
    result = {"model": MODEL, "revision": REVISION, "metric": "text-image cosine similarity",
              "pairs_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
              "mean": {key: mean(row[key] for row in scores)
                       for key in ("base", "lora", "lora_minus_base")}, "pairs": scores}
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
