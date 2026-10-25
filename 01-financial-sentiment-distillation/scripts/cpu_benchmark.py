"""Matched CPU inference benchmark for FIN-01 teacher / KD / CE checkpoints (no training).

Every model is scored on the same frozen splits as scripts/distill.py (split seed 42):
validation (182), PhraseBank test (453) and, with --external-csv, the 2,388 external
tweets. Each model can be run as fp32 and as PyTorch dynamic int8 (Linear layers only).

Held-out discipline: whether a compressed variant is acceptable is decided on the
validation split only, with the thresholds below, which were fixed before any run.
Test and external scores are reported descriptively and are never used to select a
checkpoint or variant.

With --reference-predictions (results/kd_vs_ce_2026-10-22/compact_predictions.json.gz),
fp32 CPU predictions are compared one-to-one against the committed GPU predictions to
check that the retrieved checkpoints reproduce the recorded scores. Every model needs a
reference run of the same name ("teacher" uses the shared teacher column) with non-empty
test and external splits and nothing else (validation has no committed reference), so
--external-csv is required. The reference IDs, order and labels must match the regenerated
splits. All of this is checked before any model is loaded; on failure nothing is written. Any prediction disagreement fails verification: the report is
written with status "reference_verification_failed", latency is skipped and the exit code is 1.

With --max-eval-examples the splits are truncated and the report has status "smoke".

Latency is end-to-end (tokenisation + forward), measured in rounds: in each round every
model/variant runs once over the same texts, in a rotated order, after a warm-up pass.

Example:
  python scripts/cpu_benchmark.py --phrasebank-zip data/FinancialPhraseBank-v1.0.zip \
      --external-csv data/sent_valid.csv \
      --model teacher=ProsusAI/finbert@4556d13015211d73dccd3fdd39d39232506f3e43 \
      --model seed42_kd=checkpoints/seed42_kd/best_student \
      --model seed42_ce=checkpoints/seed42_ce/best_student \
      --reference-predictions results/kd_vs_ce_2026-10-22/compact_predictions.json.gz \
      --variants fp32 int8-dynamic --threads 4 --output outputs/cpu_benchmark.json
"""
import argparse
import copy
import gzip
import hashlib
import io
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from distill import PROJECT_LABELS, load_external, load_phrasebank, make_splits, predict, score  # noqa: E402

VARIANTS = ("fp32", "int8-dynamic")
# Frozen acceptance rule for a compressed variant, applied to validation only.
MAX_VALIDATION_MACRO_F1_DROP = 0.01
MIN_VALIDATION_AGREEMENT = 0.98


def parse_model_spec(spec):
    """name=local_dir or name=hub_id@revision."""
    name, sep, source = spec.partition("=")
    if not sep or not name or not source:
        raise ValueError(f"Expected name=path_or_hub_id[@revision], got {spec!r}")
    if Path(source).exists():
        return name, source, None
    model_id, _, revision = source.partition("@")
    if not revision:
        raise ValueError(f"Hub model {model_id!r} must be pinned with @revision")
    return name, model_id, revision


def load_model(source, revision):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(source, revision=revision).eval()
    if {v.lower(): int(k) for k, v in model.config.id2label.items()} != PROJECT_LABELS:
        raise ValueError(f"Unexpected labels {model.config.id2label} in {source}")
    return model, tokenizer


def make_variant(model, variant):
    import torch
    if variant == "fp32":
        return model
    if variant == "int8-dynamic":
        from torch.ao.quantization import quantize_dynamic
        if "qnnpack" in torch.backends.quantized.supported_engines and \
                "fbgemm" not in torch.backends.quantized.supported_engines:
            torch.backends.quantized.engine = "qnnpack"
        return quantize_dynamic(copy.deepcopy(model), {torch.nn.Linear}, dtype=torch.qint8).eval()
    raise ValueError(f"Unknown variant {variant!r}")


def serialized_mb(model):
    """Size of torch.save(state_dict), comparable across fp32 and quantized modules."""
    import torch
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return round(buffer.tell() / 2 ** 20, 2)


def weights_sha256(source):
    path = Path(source) / "model.safetensors"
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def agreement(a, b):
    if len(a) != len(b) or not a:
        raise ValueError("Prediction lists must be non-empty and paired")
    return sum(x == y for x, y in zip(a, b)) / len(a)


REFERENCE_ID_PREFIXES = {"test": "test", "external": "ext"}  # as written by distill.write_predictions
# Every reference run must cover exactly these splits. Validation has no committed reference.
REQUIRED_REFERENCE_SPLITS = tuple(REFERENCE_ID_PREFIXES)


class ReferenceError(ValueError):
    """The reference predictions cannot be used to verify this model."""


def check_run_structure(label, run):
    """A run is {split: non-empty list of rows} with exactly the required splits."""
    if not isinstance(run, dict) or not run:
        raise ReferenceError(f"Reference run {label!r} is empty")
    missing = [s for s in REQUIRED_REFERENCE_SPLITS if s not in run]
    if missing:
        raise ReferenceError(f"Reference run {label!r} is missing required split(s) {missing}")
    unexpected = sorted(set(run) - set(REQUIRED_REFERENCE_SPLITS))
    if unexpected:
        raise ReferenceError(f"Reference run {label!r} has unexpected split(s) {unexpected}")
    for split in REQUIRED_REFERENCE_SPLITS:
        if not isinstance(run[split], list) or not run[split]:
            raise ReferenceError(f"Reference run {label!r} has an empty {split!r} split")


def reference_run(name, reference):
    """The committed run for a model; the teacher column must be identical across runs."""
    if not isinstance(reference, dict) or not reference:
        raise ReferenceError("Reference predictions are empty")
    if name != "teacher":
        if name not in reference:
            raise ReferenceError(f"No reference run named {name!r}; available: {sorted(reference)}")
        check_run_structure(name, reference[name])
        return reference[name], "prediction"
    for run_name, run in reference.items():
        check_run_structure(run_name, run)
    runs = list(reference.values())
    for run in runs[1:]:
        if any([(r["id"], r["label"], r["teacher"]) for r in run[split]]
               != [(r["id"], r["label"], r["teacher"]) for r in runs[0][split]]
               for split in REQUIRED_REFERENCE_SPLITS):
            raise ReferenceError("Teacher predictions differ between reference runs")
    return runs[0], "teacher"


def aligned_reference_rows(name, reference, labels, smoke=False):
    """Validate a run against the regenerated splits before any model is loaded.

    Each required split must have been evaluated, and its IDs, order and labels must match
    the regenerated split exactly. Smoke runs compare a prefix of the reference.
    """
    run, key = reference_run(name, reference)
    aligned = {}
    for split in REQUIRED_REFERENCE_SPLITS:
        if split not in labels:
            hint = " (pass --external-csv)" if split == "external" else ""
            raise ReferenceError(f"Reference split {split!r} was not evaluated{hint}")
        n, rows = len(labels[split]), run[split]
        if smoke:
            rows = rows[:n]
        if len(rows) != n:
            raise ReferenceError(f"Reference {split} has {len(rows)} rows, regenerated split has {n}")
        expected_ids = [f"{REFERENCE_ID_PREFIXES[split]}{i:05d}" for i in range(n)]
        if [r["id"] for r in rows] != expected_ids:
            raise ReferenceError(f"Reference {split} IDs are missing, duplicated or out of order")
        if [r["label"] for r in rows] != labels[split]:
            raise ReferenceError(f"Reference labels differ from regenerated {split} labels")
        aligned[split] = rows
    return aligned, key


def compare_reference(name, predictions, labels, reference, smoke=False):
    """Compare fp32 CPU predictions with committed GPU predictions, example by example.

    Raises ReferenceError for any problem found by aligned_reference_rows. Prediction
    disagreements are recorded and make ``verified`` false.
    """
    aligned, key = aligned_reference_rows(name, reference, labels, smoke)
    result = {"verified": True, "smoke_prefix_only": smoke, "splits": {}}
    for split, rows in aligned.items():
        if len(predictions.get(split, [])) != len(rows):
            raise ReferenceError(f"{split} predictions do not cover the reference split")
        gpu = [r[key] for r in rows]
        cpu_m, gpu_m = score(labels[split], predictions[split]), score(labels[split], gpu)
        mismatched = [r["id"] for r, cpu in zip(rows, predictions[split]) if r[key] != cpu]
        result["splits"][split] = {"agreement_with_gpu": agreement(predictions[split], gpu),
                                   "n_disagreements": len(mismatched), "disagreeing_ids": mismatched,
                                   "cpu_macro_f1": cpu_m["macro_f1"], "gpu_macro_f1": gpu_m["macro_f1"],
                                   "cpu_accuracy": cpu_m["accuracy"], "gpu_accuracy": gpu_m["accuracy"]}
        result["verified"] = result["verified"] and not mismatched
    return result


def measure_latency(runners, texts, batch_sizes, repeats):
    """runners: {label: (model, tokenizer)}. Median ms/sample over rotated rounds."""
    for model, tokenizer in runners.values():
        predict(model, tokenizer, texts[:64], "cpu")  # warm-up
    labels = list(runners)
    runs = {label: {b: [] for b in batch_sizes} for label in labels}
    for round_index in range(repeats):
        shift = round_index % len(labels)
        for label in labels[shift:] + labels[:shift]:
            model, tokenizer = runners[label]
            for batch_size in batch_sizes:
                started = time.perf_counter()
                predict(model, tokenizer, texts, "cpu", batch_size=batch_size)
                runs[label][batch_size].append(1000 * (time.perf_counter() - started) / len(texts))
    return {label: {f"batch_{b}": {"median_ms_per_sample": round(statistics.median(v), 3),
                                   "runs_ms_per_sample": [round(x, 3) for x in v]}
                    for b, v in by_batch.items()} for label, by_batch in runs.items()}


def environment(threads):
    import torch
    import transformers
    cpu = platform.processor()
    try:
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                             text=True, check=True).stdout.strip() or cpu
    except (OSError, subprocess.CalledProcessError):
        pass
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {"python": platform.python_version(), "platform": platform.platform(), "cpu": cpu,
            "torch": torch.__version__, "transformers": transformers.__version__,
            "torch_threads": threads, "git_commit": commit}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phrasebank-zip", type=Path, required=True)
    parser.add_argument("--external-csv", type=Path)
    parser.add_argument("--external-label-map", default="twitter-fin")
    parser.add_argument("--model", action="append", required=True, help="name=path or name=hub_id@revision")
    parser.add_argument("--variants", nargs="+", default=["fp32"], choices=VARIANTS)
    parser.add_argument("--reference-predictions", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--latency-texts", type=int, default=256)
    parser.add_argument("--latency-batch-sizes", type=int, nargs="+", default=[1, 32])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--skip-latency", action="store_true")
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--max-eval-examples", type=int, help="Smoke tests only")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"{args.output} exists; refusing to overwrite a measured result")
    if args.threads < 1 or args.repeats < 1 or args.latency_texts < 1:
        parser.error("threads, repeats and latency-texts must be positive")
    if args.max_eval_examples is not None and args.max_eval_examples < 1:
        parser.error("max-eval-examples must be positive")
    if "fp32" not in args.variants:
        parser.error("fp32 is required as the reference for compressed variants")
    # fp32 is always computed first: compressed variants are compared against it.
    variants = ["fp32", *dict.fromkeys(v for v in args.variants if v != "fp32")]
    smoke = args.max_eval_examples is not None
    try:
        specs = [parse_model_spec(spec) for spec in args.model]
    except ValueError as error:
        parser.error(str(error))
    if len({name for name, _, _ in specs}) != len(specs):
        parser.error("Model names must be unique")
    reference = None
    if args.reference_predictions:
        opener = gzip.open if args.reference_predictions.suffix == ".gz" else open
        with opener(args.reference_predictions, "rt", encoding="utf-8") as handle:
            reference = json.load(handle)
        if not args.external_csv:
            parser.error("--reference-predictions requires --external-csv: every reference run must "
                         f"be checked on {list(REQUIRED_REFERENCE_SPLITS)}")
        try:  # fail before loading any model if a checkpoint cannot be verified
            for name, _, _ in specs:
                reference_run(name, reference)
        except ReferenceError as error:
            parser.error(str(error))

    texts, labels = load_phrasebank(args.phrasebank_zip)
    splits = make_splits(texts, labels, args.split_seed)
    data = {name: (list(splits[name][0]), list(splits[name][1])) for name in ("validation", "test")}
    if args.external_csv:
        data["external"] = load_external(args.external_csv, args.external_label_map)
    if smoke:
        data = {k: (t[:args.max_eval_examples], y[:args.max_eval_examples]) for k, (t, y) in data.items()}
    gold = {split: y for split, (_, y) in data.items()}
    if reference is not None:
        try:  # IDs, order, labels and coverage against the regenerated splits, still before any model
            for name, _, _ in specs:
                aligned_reference_rows(name, reference, gold, smoke)
        except ReferenceError as error:
            parser.error(f"{name}: {error}")

    # torch is imported only after every input/reference check, so those run without it.
    import torch
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)

    report = {"job": "FIN-01-cpu-benchmark", "status": "smoke" if smoke else "measured",
              "smoke": {"max_eval_examples": args.max_eval_examples,
                        "warning": "Truncated splits; not a measured result. Do not cite these scores."}
              if smoke else None,
              "environment": environment(args.threads),
              "phrasebank_zip_sha256": hashlib.sha256(args.phrasebank_zip.read_bytes()).hexdigest(),
              "external_csv_sha256": hashlib.sha256(args.external_csv.read_bytes()).hexdigest()
              if args.external_csv else None,
              "split_seed": args.split_seed, "n": {k: len(y) for k, y in gold.items()},
              "acceptance_rule": {"decided_on": "validation", "max_macro_f1_drop": MAX_VALIDATION_MACRO_F1_DROP,
                                  "min_agreement_with_fp32": MIN_VALIDATION_AGREEMENT},
              "models": {}}
    runners, unverified = {}, []
    for name, source, revision in specs:
        model, tokenizer = load_model(source, revision)
        entry = {"source": source, "revision": revision, "weights_sha256": weights_sha256(source),
                 "layers": model.config.num_hidden_layers,
                 "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2), "variants": {}}
        fp32_predictions = None
        for variant in variants:
            runner = make_variant(model, variant)
            predictions = {split: predict(runner, tokenizer, t, "cpu")[0] for split, (t, _) in data.items()}
            result = {"serialized_state_dict_mb": serialized_mb(runner),
                      "quantized_engine": None if variant == "fp32" else torch.backends.quantized.engine,
                      "scores": {split: score(gold[split], p) for split, p in predictions.items()}}
            if variant == "fp32":
                fp32_predictions = predictions
                if reference is not None:
                    try:
                        check = compare_reference(name, predictions, gold, reference, smoke)
                    except ReferenceError as error:
                        parser.error(f"{name}: {error}")
                    result["reference_check"] = check
                    if not check["verified"]:
                        unverified.append(name)
            else:
                fidelity = {split: {"agreement_with_fp32": agreement(p, fp32_predictions[split]),
                                    "macro_f1_delta": result["scores"][split]["macro_f1"]
                                    - entry["variants"]["fp32"]["scores"][split]["macro_f1"],
                                    "accuracy_delta": result["scores"][split]["accuracy"]
                                    - entry["variants"]["fp32"]["scores"][split]["accuracy"]}
                            for split, p in predictions.items()}
                val = fidelity["validation"]
                result["fidelity_vs_fp32"] = fidelity
                result["accepted_on_validation"] = (val["macro_f1_delta"] >= -MAX_VALIDATION_MACRO_F1_DROP
                                                    and val["agreement_with_fp32"] >= MIN_VALIDATION_AGREEMENT)
            entry["variants"][variant] = result
            runners[f"{name}/{variant}"] = (runner, tokenizer)
        report["models"][name] = entry
    if reference is not None:
        report["reference_verification"] = {"source": str(args.reference_predictions),
                                            "verified": not unverified, "failed_models": unverified}
    if unverified:
        report["status"] = "reference_verification_failed"
    if not args.skip_latency and not unverified:
        latency_texts = list(splits["test"][0])[:args.latency_texts]  # never truncated by smoke runs
        report["latency"] = {"texts": "PhraseBank test, first n", "n_texts": len(latency_texts),
                             "repeats": args.repeats, "includes_tokenization": True,
                             "results": measure_latency(runners, latency_texts, args.latency_batch_sizes,
                                                        args.repeats)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({name: {v: {s: round(r["scores"][s]["macro_f1"], 4) for s in r["scores"]}
                             for v, r in m["variants"].items()} for name, m in report["models"].items()},
                     indent=1))
    if unverified:
        print(f"Checkpoint verification FAILED for {unverified}: fp32 CPU predictions differ from the "
              f"reference; see {args.output}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
