"""Generate summaries on a frozen CNN/DailyMail test sample with identical decoding (SUM-06).

Selects --n articles from the test parquet by a seeded hash of the article id
(duplicate articles are dropped first), or reads a frozen id list with --ids, runs
each model with the same prompt, input budget and decoding settings, and writes
JSONL rows {id, article, reference, predictions, generation} for offline_eval.py
and scripts/score_predictions.py. Inference only.

Every decoding parameter is passed to generate() explicitly, so checkpoint
defaults (e.g. T5's task_specific_params: length_penalty=2.0, min_length=30) do
not silently differ between models. `generation` records, per model and article,
the untruncated input length in tokens, whether the input was truncated, the
output length, whether max_new_tokens was hit, and any error. A failed article
gets an empty prediction and is counted, not dropped.

Models (name=hub_id@revision, repeatable):
  t5_base=t5-base                         original T5 (multi-task pre-training, "summarize: " prefix)
  flan_t5_base=google/flan-t5-base        instruction-tuned (FLAN mixture; likely saw CNN/DM)
  t5_cnndm=flax-community/t5-base-cnn-dm  t5-base-openwebtext fine-tuned on CNN/DM (split unstated)

Example:
  python scripts/generate_summaries.py --test test.parquet --n 500 --write-ids results/ids.txt \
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
DECODING = ("prompt", "num_beams", "length_penalty", "min_new_tokens", "max_new_tokens",
            "max_input_tokens", "no_repeat_ngram_size")


def fingerprint(text):
    return hashlib.sha256(" ".join(re.findall(r"\w+", text.lower())).encode()).hexdigest()


def select(frame, n, seed):
    """Deterministic sample of n test articles, with normalized duplicates removed."""
    frame = frame.assign(_fp=frame["article"].map(fingerprint))
    frame = frame.drop_duplicates("_fp", keep="first")
    order = frame["id"].map(lambda i: hashlib.sha256(f"{seed}:{i}".encode()).hexdigest())
    return frame.assign(_order=order).sort_values("_order").head(n).drop(columns=["_fp", "_order"])


def select_ids(frame, ids):
    """Rows for a frozen id list, in the list's order; every id must exist once."""
    indexed = frame.drop_duplicates("id").set_index("id", drop=False)
    missing = [i for i in ids if i not in indexed.index]
    if missing or len(set(ids)) != len(ids):
        raise ValueError(f"Frozen ids missing from the test split or repeated: {missing[:5]}")
    return indexed.loc[ids].reset_index(drop=True)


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
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    load = {"revision": revision, "local_files_only": args.local_files_only}
    tokenizer = AutoTokenizer.from_pretrained(model_id, **load)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id, **load).to(device).eval()
    decoding = {"num_beams": args.num_beams, "length_penalty": args.length_penalty,
                "min_new_tokens": args.min_new_tokens, "max_new_tokens": args.max_new_tokens,
                "no_repeat_ngram_size": args.no_repeat_ngram_size, "do_sample": False,
                "early_stopping": True}

    def run(batch):
        enc = tokenizer(batch, return_tensors="pt", truncation=True, max_length=args.max_input_tokens,
                        padding=True).to(device)
        ids = model.generate(**enc, **decoding)
        return tokenizer.batch_decode(ids, skip_special_tokens=True), [output_length(row) for row in ids]

    def output_length(row):
        """(generated tokens up to and including EOS, whether EOS was produced); skips decoder start."""
        tokens = row[1:].tolist()
        if tokenizer.eos_token_id in tokens:
            return tokens.index(tokenizer.eos_token_id) + 1, True
        return len(tokens), False

    outputs, meta = [], []
    with torch.no_grad():
        for start in range(0, len(articles), args.batch_size):
            batch = [prompt.format(article=a) for a in articles[start:start + args.batch_size]]
            input_tokens = [len(x) for x in tokenizer(batch, truncation=False)["input_ids"]]
            try:
                texts, lengths = run(batch)
                errors = [None] * len(batch)
            except Exception:  # retry one by one so a single bad article cannot sink the batch
                texts, lengths, errors = [], [], []
                for item in batch:
                    try:
                        text, length = run([item])
                        texts += text
                        lengths += length
                        errors.append(None)
                    except Exception as exc:
                        texts.append("")
                        lengths.append((0, False))
                        errors.append(f"{type(exc).__name__}: {exc}"[:300])
            outputs.extend(texts)
            meta.extend({"input_tokens": n, "truncated": n > args.max_input_tokens, "output_tokens": m,
                         "hit_max_new_tokens": e is None and not ended, "error": e}
                        for n, (m, ended), e in zip(input_tokens, lengths, errors))
            print(f"{model_id}: {min(start + args.batch_size, len(articles))}/{len(articles)}",
                  file=sys.stderr, flush=True)
    import transformers
    environment = {"torch": torch.__version__, "transformers": transformers.__version__,
                   "threads": torch.get_num_threads()}
    return outputs, meta, device, environment


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ids", type=Path, help="frozen id list (one per line); overrides --n/--seed")
    parser.add_argument("--write-ids", type=Path, help="write the selected ids here and continue")
    parser.add_argument("--limit", type=int, help="use only the first LIMIT frozen articles (smoke runs)")
    parser.add_argument("--model", action="append", default=[], type=parse_model)
    parser.add_argument("--prompt", choices=sorted(PROMPTS), default="default")
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--length-penalty", type=float, default=1.0)
    parser.add_argument("--min-new-tokens", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-input-tokens", type=int, default=512)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, help="torch CPU threads (default: torch's choice)")
    parser.add_argument("--local-files-only", action="store_true", help="use cached models only")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.model and not args.output:
        parser.error("--output is required when --model is given")

    import pandas as pd
    frame = pd.read_parquet(args.test)
    sample = select_ids(frame, args.ids.read_text().split()) if args.ids else select(frame, args.n, args.seed)
    if args.write_ids:
        args.write_ids.parent.mkdir(parents=True, exist_ok=True)
        args.write_ids.write_text("\n".join(sample["id"]) + "\n")
    if args.limit:
        sample = sample.head(args.limit)
    if not args.model:
        return 0
    articles = sample["article"].tolist()
    predictions, generation, runs = {}, {}, {}
    for name, model_id, revision in args.model:
        if name == "lead3":
            raise ValueError("lead3 is computed by the scorer; do not name a model lead3")
        started = time.time()
        predictions[name], generation[name], device, environment = generate(
            model_id, revision, articles, PROMPTS[args.prompt], args)
        meta = generation[name]
        runs[name] = {"model": model_id, "revision": revision, "device": device, **environment,
                      "seconds": round(time.time() - started, 1),
                      "truncated_inputs": sum(m["truncated"] for m in meta),
                      "hit_max_new_tokens": sum(m["hit_max_new_tokens"] for m in meta),
                      "failures": sum(m["error"] is not None for m in meta)}
        print(json.dumps({name: runs[name]}))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for i, row in enumerate(sample.itertuples()):
            handle.write(json.dumps({"id": row.id, "article": row.article, "reference": row.highlights,
                                     "predictions": {n: p[i] for n, p in predictions.items()},
                                     "generation": {n: g[i] for n, g in generation.items()}},
                                    ensure_ascii=False) + "\n")
    manifest = {"job": "SUM-06", "test_sha256": hashlib.sha256(args.test.read_bytes()).hexdigest(),
                "n": len(sample), "seed": args.seed, "ids_file": str(args.ids) if args.ids else None,
                "ids_sha256": hashlib.sha256("\n".join(sample["id"]).encode()).hexdigest(),
                "decoding": {k: getattr(args, k) for k in DECODING},
                "runs": runs}
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
