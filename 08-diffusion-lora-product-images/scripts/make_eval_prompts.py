"""Write aligned LoRA and base-model prompt files for infer.py (CPU, no dependencies).

identity: one prompt per template in configs/eval/dreambooth_object_prompts.txt.
  The LoRA prompt names the subject ("a sks glasses in the snow"); the base prompt
  uses the class noun only ("a glasses in the snow"), the DreamBooth comparison.
category: one prompt per held-out test caption. The LoRA prompt is the caption;
  the base prompt is the caption with the trigger token removed, so both models
  are asked for the same unseen product description.

Line k of lora_prompts.txt and base_prompts.txt form one matched pair; pass them
to infer.py as --prompts_file and --base_prompts_file.

Examples:
  python scripts/make_eval_prompts.py identity --class-noun glasses --output-dir results/eval_prompts/pink_sunglasses
  python scripts/make_eval_prompts.py category --captions data/splits/test.csv --output-dir results/eval_prompts/abo_test
"""
import argparse
import csv
import re
from pathlib import Path

TEMPLATES = Path(__file__).resolve().parents[1] / "configs" / "eval" / "dreambooth_object_prompts.txt"


def identity_prompts(class_noun, trigger="sks", templates=TEMPLATES):
    lines = [ln.strip() for ln in Path(templates).read_text(encoding="utf-8").splitlines()
             if ln.strip() and not ln.startswith("#")]
    lora = [ln.format(token=trigger, cls=class_noun) for ln in lines]
    base = [re.sub(r"\s+", " ", ln.format(token="", cls=class_noun)).strip() for ln in lines]
    return lora, base


def category_prompts(captions, trigger="sks"):
    # One pair per distinct caption, in first-seen order; product views share captions.
    lora = list(dict.fromkeys(c.strip() for c in captions if c.strip()))
    missing = [c for c in lora if trigger not in c.split()]
    if missing:
        raise ValueError(f"{len(missing)} captions lack the trigger {trigger!r}, e.g. {missing[0]!r}")
    base = [re.sub(rf"\s*\b{re.escape(trigger)}\b", "", c).strip() for c in lora]
    return lora, base


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("identity", "category"))
    parser.add_argument("--class-noun", help="identity mode: e.g. glasses, sneaker")
    parser.add_argument("--captions", type=Path, help="category mode: test.csv with a caption column")
    parser.add_argument("--trigger", default="sks")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "identity":
        if not args.class_noun:
            parser.error("identity mode needs --class-noun")
        lora, base = identity_prompts(args.class_noun, args.trigger)
    else:
        if not args.captions:
            parser.error("category mode needs --captions")
        with args.captions.open(newline="", encoding="utf-8") as handle:
            lora, base = category_prompts([r["caption"] for r in csv.DictReader(handle)], args.trigger)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "lora_prompts.txt").write_text("\n".join(lora) + "\n", encoding="utf-8")
    (args.output_dir / "base_prompts.txt").write_text("\n".join(base) + "\n", encoding="utf-8")
    print(f"{len(lora)} matched prompt pairs written to {args.output_dir}")


if __name__ == "__main__":
    main()
