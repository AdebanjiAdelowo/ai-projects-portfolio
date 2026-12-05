"""Run the frozen paired KD/CE experiment and summarize seed-level differences.

Training runs only with --run; otherwise summarize an existing experiment.
No checkpoint is selected using the test or external results. The same training
seed and fixed split are used for each KD/CE pair. Outputs include labels and
predictions without source text, so the statistical analysis can be reproduced.
"""
import argparse
import csv
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = ROOT.parent / "gpu_jobs/experiments/fin01_kd_vs_ce_v1.json"
sys.path.insert(0, str(ROOT))
from external_holdout_eval import _metrics  # noqa: E402


def read_compact(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or any(not r['id'] for r in rows) or len({r['id'] for r in rows}) != len(rows):
        raise ValueError(f"Empty or duplicate prediction IDs: {path}")
    compact = [{"id": r["id"], "label": int(r["label"]),
                "prediction": int(r["distilled_student"]), "teacher": int(r["teacher"])} for r in rows]
    if any(r[k] not in (0, 1, 2) for r in compact for k in ("label", "prediction", "teacher")):
        raise ValueError("Invalid prediction class")
    return compact


def summarize(protocol, out):
    """Every paired result must use identical splits, teacher and hyperparameters."""
    pairs, compact, expected_splits, expected_examples = [], {}, None, {}
    if len(set(protocol["training_seeds"])) != len(protocol["training_seeds"]):
        raise ValueError("Training seeds must be unique")
    for seed in protocol["training_seeds"]:
        reports, predictions = {}, {}
        for arm, alpha in protocol["arms"].items():
            directory = out / f"seed{seed}_{arm}"
            report = json.loads((directory / "fin01_report.json").read_text())
            hp = report["hyperparameters"]
            expected = {k: protocol[k] for k in ("epochs", "batch_size", "lr", "temperature")}
            expected.update(seed=seed, alpha=alpha)
            if any(hp.get(k) != v for k, v in expected.items()):
                raise ValueError(f"Protocol mismatch in {directory}")
            if (report.get("split_seed") != protocol["split_seed"] or
                report["dropped_layers"] != protocol["drop_layers"] or
                report["teacher_revision"] != protocol["teacher_revision"] or
                report["teacher"] != protocol["teacher"] or
                not report.get("deterministic_algorithms")):
                raise ValueError(f"Split, model or determinism mismatch in {directory}")
            if expected_splits is None:
                expected_splits = report["splits"]
            if report["splits"] != expected_splits:
                raise ValueError("Split hashes must match across every arm and seed")
            reports[arm] = report
            predictions[arm] = {split: read_compact(directory / filename) for split, filename in
                                (("test", "test_predictions.csv"), ("external", "external_predictions.csv"))}
            compact[f"seed{seed}_{arm}"] = predictions[arm]
            for split, rows in predictions[arm].items():
                signature = [(r["id"], r["label"], r["teacher"]) for r in rows]
                if expected_examples.setdefault(split, signature) != signature:
                    raise ValueError("All seeds must evaluate identical examples and teacher predictions")
                measured = _metrics([r["label"] for r in rows], [r["prediction"] for r in rows])
                saved = report["models"]["distilled_student"][split]
                if any(abs(measured[m] - saved[m]) > 1e-12 for m in ("accuracy", "macro_f1")):
                    raise ValueError("Saved metrics disagree with per-example predictions")
        for split in ("test", "external"):
            signature = lambda rows: [(r["id"], r["label"], r["teacher"]) for r in rows]
            if signature(predictions["kd"][split]) != signature(predictions["ce"][split]):
                raise ValueError("Paired examples/teacher predictions must match")
        pair = {"seed": seed, "arms": {}, "kd_minus_ce": {}}
        for arm, report in reports.items():
            pair["arms"][arm] = {"best_epoch": report["best_epoch_by_validation"],
                                   "test": report["models"]["distilled_student"]["test"],
                                   "external": report["models"]["distilled_student"]["external"]}
        for split in ("test", "external"):
            pair["kd_minus_ce"][split] = {
                metric: pair["arms"]["kd"][split][metric] - pair["arms"]["ce"][split][metric]
                for metric in ("accuracy", "macro_f1")}
        pairs.append(pair)
    # Do not pool repeated evaluations of the same examples as independent data.
    from scipy.stats import t
    summary = {}
    for split in ("test", "external"):
        summary[split] = {}
        for metric in ("accuracy", "macro_f1"):
            delta = [p["kd_minus_ce"][split][metric] for p in pairs]
            n, mean = len(delta), statistics.mean(delta)
            sd = statistics.stdev(delta) if n > 1 else None
            margin = float(t.ppf(.975, n - 1)) * sd / math.sqrt(n) if sd is not None else None
            summary[split][metric] = {
                "kd_mean": statistics.mean(p["arms"]["kd"][split][metric] for p in pairs),
                "ce_mean": statistics.mean(p["arms"]["ce"][split][metric] for p in pairs),
                "mean_paired_delta": mean, "paired_delta_sample_sd": sd,
                "paired_seed_t_ci95": [mean - margin, mean + margin] if margin is not None else None,
                "n_seeds": n}
    (out / "compact_predictions.json").write_text(json.dumps(compact) + "\n")
    result = {"status": "measured", "protocol": protocol, "splits": expected_splits,
              "per_seed": pairs, "summary": summary}
    (out / "ablation_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--phrasebank-zip", type=Path)
    parser.add_argument("--external-csv", type=Path)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    protocol = json.loads(args.protocol.read_text())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.run:
        if args.phrasebank_zip is None or args.external_csv is None:
            parser.error("--run requires both input datasets")
        frozen = args.output_dir / "protocol.json"
        if frozen.exists() and json.loads(frozen.read_text()) != protocol:
            raise ValueError("Output directory belongs to a different protocol")
        frozen.write_text(json.dumps(protocol, indent=2) + "\n")
        start = time.monotonic()
        budget = protocol["budget"]["training_timeout_seconds"]
        for index, seed in enumerate(protocol["training_seeds"]):
            arms = list(protocol["arms"].items())
            if index % 2:
                arms.reverse()  # alternate order to reduce systematic host/order effects
            for arm, alpha in arms:
                directory = args.output_dir / f"seed{seed}_{arm}"
                directory.mkdir(exist_ok=True)
                command = [sys.executable, str(ROOT / "scripts/distill.py"),
                    "--phrasebank-zip", str(args.phrasebank_zip), "--external-csv", str(args.external_csv),
                    "--teacher", protocol["teacher"], "--teacher-revision", protocol["teacher_revision"],
                    "--output-dir", str(directory), "--seed", str(seed), "--split-seed", str(protocol["split_seed"]),
                    "--drop-layers", *map(str, protocol["drop_layers"]),
                    "--alpha", str(alpha), "--epochs", str(protocol["epochs"]),
                    "--batch-size", str(protocol["batch_size"]), "--lr", str(protocol["lr"]),
                    "--temperature", str(protocol["temperature"]), "--deterministic", "--skip-latency"]
                (directory / "command.json").write_text(json.dumps(command, indent=2) + "\n")
                remaining = budget - (time.monotonic() - start)
                if remaining <= 0:
                    raise TimeoutError("Approved experiment budget exhausted")
                print(f"RUN seed={seed} arm={arm} remaining={remaining:.0f}s", flush=True)
                with (directory / "job.log").open("a") as log:
                    proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                        start_new_session=True, env={**os.environ, "CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
                    try:
                        code = proc.wait(timeout=remaining)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGTERM)
                        proc.wait(timeout=10)
                        raise
                if code:
                    raise RuntimeError(f"{arm} seed {seed} failed (exit {code}); see {directory}/job.log")
    result = summarize(protocol, args.output_dir)
    print(json.dumps(result["summary"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
