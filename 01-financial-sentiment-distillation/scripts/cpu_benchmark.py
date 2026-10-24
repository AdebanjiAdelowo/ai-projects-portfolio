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
check that the retrieved checkpoints reproduce the recorded scores.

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


def compare_reference(name, predictions, labels, reference):
    """Compare fp32 CPU predictions with committed GPU predictions, in id order."""
    key = "teacher" if name == "teacher" else "prediction"
    run = next(iter(reference.values())) if name == "teacher" else reference.get(name)
    if run is None:
        return None
    result = {}
    for split, rows in run.items():
        if split not in predictions:
            continue
        if [r["label"] for r in rows] != labels[split]:
            raise ValueError(f"Reference labels differ from regenerated {split} labels")
        gpu = [r[key] for r in rows]
        cpu_m, gpu_m = score(labels[split], predictions[split]), score(labels[split], gpu)
        result[split] = {"agreement_with_gpu": agreement(predictions[split], gpu),
                         "n_disagreements": sum(x != y for x, y in zip(predictions[split], gpu)),
                         "cpu_macro_f1": cpu_m["macro_f1"], "gpu_macro_f1": gpu_m["macro_f1"],
                         "cpu_accuracy": cpu_m["accuracy"], "gpu_accuracy": gpu_m["accuracy"]}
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
    if "fp32" not in args.variants:
        parser.error("fp32 is required as the reference for compressed variants")
    try:
        specs = [parse_model_spec(spec) for spec in args.model]
    except ValueError as error:
        parser.error(str(error))
    if len({name for name, _, _ in specs}) != len(specs):
        parser.error("Model names must be unique")

    import torch
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)

    texts, labels = load_phrasebank(args.phrasebank_zip)
    splits = make_splits(texts, labels, args.split_seed)
    data = {name: (list(splits[name][0]), list(splits[name][1])) for name in ("validation", "test")}
    if args.external_csv:
        data["external"] = load_external(args.external_csv, args.external_label_map)
    if args.max_eval_examples:
        data = {k: (t[:args.max_eval_examples], y[:args.max_eval_examples]) for k, (t, y) in data.items()}
    gold = {split: y for split, (_, y) in data.items()}
    reference = None
    if args.reference_predictions:
        opener = gzip.open if args.reference_predictions.suffix == ".gz" else open
        with opener(args.reference_predictions, "rt", encoding="utf-8") as handle:
            reference = json.load(handle)

    report = {"job": "FIN-01-cpu-benchmark", "status": "measured", "environment": environment(args.threads),
              "phrasebank_zip_sha256": hashlib.sha256(args.phrasebank_zip.read_bytes()).hexdigest(),
              "external_csv_sha256": hashlib.sha256(args.external_csv.read_bytes()).hexdigest()
              if args.external_csv else None,
              "split_seed": args.split_seed, "n": {k: len(y) for k, y in gold.items()},
              "acceptance_rule": {"decided_on": "validation", "max_macro_f1_drop": MAX_VALIDATION_MACRO_F1_DROP,
                                  "min_agreement_with_fp32": MIN_VALIDATION_AGREEMENT},
              "models": {}}
    runners = {}
    for name, source, revision in specs:
        model, tokenizer = load_model(source, revision)
        entry = {"source": source, "revision": revision, "weights_sha256": weights_sha256(source),
                 "layers": model.config.num_hidden_layers,
                 "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2), "variants": {}}
        fp32_predictions = None
        for variant in args.variants:
            runner = make_variant(model, variant)
            predictions = {split: predict(runner, tokenizer, t, "cpu")[0] for split, (t, _) in data.items()}
            result = {"serialized_state_dict_mb": serialized_mb(runner),
                      "quantized_engine": None if variant == "fp32" else torch.backends.quantized.engine,
                      "scores": {split: score(gold[split], p) for split, p in predictions.items()}}
            if variant == "fp32":
                fp32_predictions = predictions
                if reference is not None:
                    result["reference_check"] = compare_reference(name, predictions, gold, reference)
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
    if not args.skip_latency:
        latency_texts = data["test"][0][:args.latency_texts]
        report["latency"] = {"texts": "PhraseBank test, first n", "n_texts": len(latency_texts),
                             "repeats": args.repeats, "includes_tokenization": True,
                             "results": measure_latency(runners, latency_texts, args.latency_batch_sizes,
                                                        args.repeats)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({name: {v: {s: round(r["scores"][s]["macro_f1"], 4) for s in r["scores"]}
                             for v, r in m["variants"].items()} for name, m in report["models"].items()},
                     indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
