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

Checkpoints: each model appends its finished batches to
<checkpoint-dir>/<name>.jsonl (flushed and fsynced per batch) next to
<name>.config.json, which records the model id, requested and resolved revision,
decoding settings, the SHA-256 of the prompt template text, batch size, test-file
and id-list hashes. --resume continues
only if that config matches the current run exactly and the saved ids are a
duplicate-free prefix of the frozen ids; a torn final line from a crash is
discarded, any other inconsistency is an error. Without --resume an existing
checkpoint is never overwritten. Whole-file writes (config, the validated checkpoint
prefix, output, manifest) go to a temporary sibling that is flushed, fsynced and
then renamed over the target with os.replace. A failure before os.replace leaves the
previous file intact. If the directory fsync after os.replace fails, the new file is
already installed (there is no rollback), but its survival across a system crash is
not guaranteed.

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
import os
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


def check_unique_ids(frame):
    duplicated = frame["id"][frame["id"].duplicated()].tolist()
    if duplicated:
        raise ValueError(f"Duplicate ids in the source split: {duplicated[:5]}")


def select(frame, n, seed):
    """Deterministic sample of n test articles, with normalized duplicates removed."""
    check_unique_ids(frame)
    frame = frame.assign(_fp=frame["article"].map(fingerprint))
    frame = frame.drop_duplicates("_fp", keep="first")
    order = frame["id"].map(lambda i: hashlib.sha256(f"{seed}:{i}".encode()).hexdigest())
    return frame.assign(_order=order).sort_values("_order").head(n).drop(columns=["_fp", "_order"])


def select_ids(frame, ids):
    """Rows for a frozen id list, in the list's order; every id must exist exactly once."""
    check_unique_ids(frame)
    indexed = frame.set_index("id", drop=False)
    missing = [i for i in ids if i not in indexed.index]
    if missing or len(set(ids)) != len(ids):
        raise ValueError(f"Frozen ids missing from the test split or repeated: {missing[:5]}")
    return indexed.loc[ids].reset_index(drop=True)


def atomic_write(path, text):
    """Replace path with text via a fsynced temporary sibling and os.replace.

    A failure before os.replace leaves the old file untouched and removes the temporary
    file. If the directory fsync after os.replace fails, the error propagates with the
    new file already in place: there is no rollback, and crash durability of the rename
    is uncertain.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)  # make the rename itself durable
    finally:
        os.close(directory)


def parse_model(spec):
    name, _, target = spec.partition("=")
    model_id, _, revision = target.partition("@")
    if not name or not model_id:
        raise ValueError(f"--model must be name=hub_id[@revision], got {spec!r}")
    return name, model_id, revision or "main"


def resolve_revision(model_id, revision):
    """Commit SHA of the snapshot that will be loaded, or None if it cannot be determined."""
    if re.fullmatch(r"[0-9a-f]{40}", revision):
        return revision
    try:
        from huggingface_hub import try_to_load_from_cache
        path = try_to_load_from_cache(model_id, "config.json", revision=revision)
    except Exception:
        return None
    return Path(path).parent.name if isinstance(path, str) else None


def load_backend(model_id, revision, args):
    """Load a model once; return (summarize(batch) -> [(text, meta)], run info)."""
    import torch
    import transformers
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
        with torch.no_grad():
            ids = model.generate(**enc, **decoding)
        return tokenizer.batch_decode(ids, skip_special_tokens=True), [output_length(row) for row in ids]

    def output_length(row):
        """(generated tokens up to and including EOS, whether EOS was produced); skips decoder start."""
        tokens = row[1:].tolist()
        if tokenizer.eos_token_id in tokens:
            return tokens.index(tokenizer.eos_token_id) + 1, True
        return len(tokens), False

    def summarize(batch):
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
        return [(t, {"input_tokens": n, "truncated": n > args.max_input_tokens, "output_tokens": m,
                     "hit_max_new_tokens": e is None and not ended, "error": e})
                for t, n, (m, ended), e in zip(texts, input_tokens, lengths, errors)]

    info = {"resolved_revision": resolve_revision(model_id, revision), "device": device,
            "torch": torch.__version__, "transformers": transformers.__version__,
            "threads": torch.get_num_threads()}
    return summarize, info


def read_checkpoint(path, ids):
    """Validated rows of a checkpoint JSONL; drops only a torn final line."""
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").split("\n")
    rows = []
    for number, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if any(rest.strip() for rest in lines[number + 1:]):
                raise ValueError(f"{path}: corrupt line {number + 1} before the end of the checkpoint")
            break  # torn write at the end: regenerate that batch
        if not isinstance(row.get("prediction"), str) or not isinstance(row.get("generation"), dict):
            raise ValueError(f"{path}: line {number + 1} lacks prediction/generation")
        rows.append(row)
    saved = [r["id"] for r in rows]
    if len(set(saved)) != len(saved):
        raise ValueError(f"{path}: duplicate ids in checkpoint")
    if saved != ids[:len(saved)]:
        raise ValueError(f"{path}: checkpoint ids are not a prefix of the frozen ids")
    return rows


def run_model(name, model_id, revision, sample, args, run_config, checkpoint_dir):
    """Predictions for every sample row, resuming from a validated checkpoint when asked."""
    ids = sample["id"].tolist()
    data_path = checkpoint_dir / f"{name}.jsonl"
    config_path = checkpoint_dir / f"{name}.config.json"
    if (data_path.exists() or config_path.exists()) and not args.resume:
        raise ValueError(f"{data_path} exists; pass --resume to continue it or choose a new --output")
    if data_path.exists() and not config_path.exists():
        raise ValueError(f"{data_path} has no {config_path.name}; refusing to resume an unverified run")
    config = {**run_config, "model": model_id, "revision": revision,
              "resolved_revision": resolve_revision(model_id, revision)}
    sessions = []
    if config_path.exists():
        saved = json.loads(config_path.read_text())
        if config["resolved_revision"] is None or saved.get("config") != config:
            raise ValueError(f"{config_path}: cannot resume, the saved run differs or its model "
                             f"revision cannot be verified.\nsaved:   {saved.get('config')}\ncurrent: {config}")
        sessions = saved["sessions"]
    rows = read_checkpoint(data_path, ids)
    if len(rows) == len(ids):
        return rows, config, sessions  # already complete: nothing to load or generate
    summarize, info = load_backend(model_id, revision, args)
    if config["resolved_revision"] is None:  # first run of a model that was not cached yet
        config["resolved_revision"] = info["resolved_revision"]
    elif info["resolved_revision"] not in (None, config["resolved_revision"]):
        raise ValueError(f"{model_id}: loaded revision {info['resolved_revision']} differs from "
                         f"{config['resolved_revision']}")
    sessions.append({**info, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "resumed_at": len(rows)})
    atomic_write(config_path, json.dumps({"config": config, "sessions": sessions}, indent=2) + "\n")
    # Replace with the validated prefix so a torn final line is gone before appending.
    atomic_write(data_path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    prompt = PROMPTS[args.prompt]
    articles = sample["article"].tolist()
    with data_path.open("a", encoding="utf-8") as handle:
        for start in range(len(rows), len(ids), args.batch_size):
            stop = min(start + args.batch_size, len(ids))
            outputs = summarize([prompt.format(article=a) for a in articles[start:stop]])
            for i, (text, meta) in zip(range(start, stop), outputs):
                row = {"id": ids[i], "prediction": text, "generation": meta}
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows.append(row)
            handle.flush()
            os.fsync(handle.fileno())
            print(f"{name}: {stop}/{len(ids)}", file=sys.stderr, flush=True)
    sessions[-1]["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    atomic_write(config_path, json.dumps({"config": config, "sessions": sessions}, indent=2) + "\n")
    return rows, config, sessions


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
    parser.add_argument("--checkpoint-dir", type=Path, help="default: <output>.checkpoints")
    parser.add_argument("--resume", action="store_true", help="continue validated checkpoints")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.model and not args.output:
        parser.error("--output is required when --model is given")
    names = [name for name, _, _ in args.model]
    if "lead3" in names or len(set(names)) != len(names):
        parser.error("model names must be unique and must not be lead3 (computed by the scorer)")

    import pandas as pd
    frame = pd.read_parquet(args.test)
    sample = select_ids(frame, args.ids.read_text().split()) if args.ids else select(frame, args.n, args.seed)
    if args.write_ids:
        atomic_write(args.write_ids, "\n".join(sample["id"]) + "\n")
    if args.limit:
        sample = sample.head(args.limit)
    if not args.model:
        return 0
    test_sha256 = hashlib.sha256(args.test.read_bytes()).hexdigest()
    ids_sha256 = hashlib.sha256("\n".join(sample["id"]).encode()).hexdigest()
    decoding = {k: getattr(args, k) for k in DECODING}
    prompt_sha256 = hashlib.sha256(PROMPTS[args.prompt].encode()).hexdigest()
    run_config = {"test_sha256": test_sha256, "ids_sha256": ids_sha256, "n": len(sample),
                  "decoding": decoding, "prompt_template_sha256": prompt_sha256,
                  "batch_size": args.batch_size}
    checkpoint_dir = args.checkpoint_dir or args.output.with_suffix(".checkpoints")
    predictions, generation, runs = {}, {}, {}
    for name, model_id, revision in args.model:
        started = time.time()
        rows, config, sessions = run_model(name, model_id, revision, sample, args, run_config,
                                           checkpoint_dir)
        predictions[name] = [r["prediction"] for r in rows]
        generation[name] = meta = [r["generation"] for r in rows]
        runs[name] = {"model": model_id, "revision": revision,
                      "resolved_revision": config["resolved_revision"], "sessions": sessions,
                      "seconds_this_session": round(time.time() - started, 1),
                      "truncated_inputs": sum(m["truncated"] for m in meta),
                      "hit_max_new_tokens": sum(m["hit_max_new_tokens"] for m in meta),
                      "failures": sum(m["error"] is not None for m in meta)}
        print(json.dumps({name: {k: v for k, v in runs[name].items() if k != "sessions"}}))
    atomic_write(args.output, "".join(
        json.dumps({"id": row.id, "article": row.article, "reference": row.highlights,
                    "predictions": {n: p[i] for n, p in predictions.items()},
                    "generation": {n: g[i] for n, g in generation.items()}}, ensure_ascii=False) + "\n"
        for i, row in enumerate(sample.itertuples())))
    manifest = {"job": "SUM-06", "test_sha256": test_sha256,
                "n": len(sample), "seed": args.seed, "ids_file": str(args.ids) if args.ids else None,
                "limit": args.limit, "ids_sha256": ids_sha256, "decoding": decoding,
                "prompt_template_sha256": prompt_sha256,
                "batch_size": args.batch_size, "checkpoint_dir": str(checkpoint_dir), "runs": runs}
    atomic_write(args.output.with_suffix(".manifest.json"), json.dumps(manifest, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
