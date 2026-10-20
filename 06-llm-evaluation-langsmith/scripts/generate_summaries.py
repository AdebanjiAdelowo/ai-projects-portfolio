"""Generate summaries on a frozen CNN/DailyMail test sample with identical decoding (SUM-06).

Selects --n articles from the test parquet by a seeded hash of the article id
(duplicate articles are dropped first), runs each model with the same decoding
settings, and writes JSONL rows {id, article, reference, predictions} for
offline_eval.py and scripts/score_predictions.py. Inference only.

Models (name=hub_id@revision, repeatable):
  t5_base=t5-base                         original T5, "summarize: " prefix
  flan_t5_base=google/flan-t5-base        instruction-tuned (likely saw CNN/DM)
  t5_cnndm=flax-community/t5-base-cnn-dm  fine-tuned on CNN/DM train

Example:
  python scripts/generate_summaries.py --test test.parquet --n 500 \
      --model t5_base=t5-base --model t5_cnndm=flax-community/t5-base-cnn-dm \
      --output outputs/cnndm_test500_predictions.jsonl
"""
import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

PROMPTS = {"default": "summarize: {article}",
           "notebook": "Summarize the following text:\n\n{article}"}


def fingerprint(text):
    return hashlib.sha256(" ".join(re.findall(r"\w+", text.lower())).encode()).hexdigest()


def select(frame, n, seed):
    """Deterministic sample of n test articles, with normalized duplicates removed."""
    frame = frame.assign(_fp=frame["article"].map(fingerprint))
    frame = frame.drop_duplicates("_fp", keep="first")
    order = frame["id"].map(lambda i: hashlib.sha256(f"{seed}:{i}".encode()).hexdigest())
    return frame.assign(_order=order).sort_values("_order").head(n).drop(columns=["_fp", "_order"])


def parse_model(spec):
    name, _, target = spec.partition("=")
    model_id, _, revision = target.partition("@")
    if not name or not model_id:
        raise ValueError(f"--model must be name=hub_id[@revision], got {spec!r}")
    return name, model_id, revision or "main"


def generate(model_id, revision, articles, prompt, args):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id, revision=revision).to(device).eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(articles), args.batch_size):
            batch = [prompt.format(article=a) for a in articles[start:start + args.batch_size]]
            enc = tokenizer(batch, return_tensors="pt", truncation=True, max_length=args.max_input_tokens,
                            padding=True).to(device)
            ids = model.generate(**enc, num_beams=args.num_beams, max_new_tokens=args.max_new_tokens,
                                 no_repeat_ngram_size=args.no_repeat_ngram_size, do_sample=False,
                                 early_stopping=True)
            outputs.extend(tokenizer.batch_decode(ids, skip_special_tokens=True))
    return outputs, device


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", action="append", required=True, type=parse_model)
    parser.add_argument("--prompt", choices=sorted(PROMPTS), default="default")
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-input-tokens", type=int, default=512)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    import pandas as pd
    sample = select(pd.read_parquet(args.test), args.n, args.seed)
    articles = sample["article"].tolist()
    predictions, runs = {}, {}
    for name, model_id, revision in args.model:
        if name == "lead3":
            raise ValueError("lead3 is computed by the scorer; do not name a model lead3")
        started = time.time()
        predictions[name], device = generate(model_id, revision, articles, PROMPTS[args.prompt], args)
        runs[name] = {"model": model_id, "revision": revision, "device": device,
                      "seconds": round(time.time() - started, 1)}
        print(json.dumps({name: runs[name]}))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for i, row in enumerate(sample.itertuples()):
            handle.write(json.dumps({"id": row.id, "article": row.article, "reference": row.highlights,
                                     "predictions": {n: p[i] for n, p in predictions.items()}},
                                    ensure_ascii=False) + "\n")
    manifest = {"job": "SUM-06", "test_sha256": hashlib.sha256(args.test.read_bytes()).hexdigest(),
                "n": len(sample), "seed": args.seed, "ids_sha256": hashlib.sha256(
                    "\n".join(sample["id"]).encode()).hexdigest(),
                "decoding": {k: getattr(args, k) for k in ("prompt", "num_beams", "max_new_tokens",
                                                           "max_input_tokens", "no_repeat_ngram_size")},
                "runs": runs}
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
