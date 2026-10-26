"""Recompute SUM-06 statistics from text-free metrics, without models or dependencies.

This verifies aggregation and provenance, not ROUGE extraction or checkpoint bytes.
The saved raw predictions were separately re-scored before publication. Run from
the project directory: python scripts/verify_cpu_t5_results.py
"""
import hashlib
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "cnndm_test500_cpu_t5"
METRICS = ("rouge1", "rouge2", "rougeLsum")
MODELS = ("lead3", "t5_base", "t5_cnndm")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, name):
    require(isinstance(actual, (int, float)) and not isinstance(actual, bool)
            and math.isfinite(actual) and math.isclose(actual, expected, abs_tol=1e-12), name)


def interval(values, draws=1000):
    rng = random.Random(0)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    return [means[int(.025 * (draws - 1))], means[int(.975 * (draws - 1)) + 1]]


def check_stat(saved, values, name):
    close(saved["mean"], sum(values) / len(values), name + ": mean")
    require(len(saved["ci95"]) == 2, name + ": interval length")
    for actual, expected in zip(saved["ci95"], interval(values)):
        close(actual, expected, name + ": interval")


def verify(scores, per_article, ids, protocol, manifest):
    require(len(ids) == len(set(ids)) == protocol["data"]["sample"]["n"] == 500,
            "Expected 500 unique frozen IDs")
    digest = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    records = per_article["articles"]
    require([r["id"] for r in records] == ids, "Per-article IDs/order differ")
    require(set(scores["models"]) == set(MODELS), "Unexpected systems")
    for payload in (scores, per_article):
        require(payload["status"] == "measured", "Expected measured status")
        coverage = payload["coverage"]
        require(coverage == {"checked_against_frozen_ids": True, "n_rows": 500,
                             "n_expected": 500, "ids_sha256": digest}, "Coverage differs")
    require(scores["n_articles"] == manifest["n"] == 500, "Wrong article count")
    require(manifest["ids_sha256"] == digest == protocol["data"]["sample"]["ids_sha256_newline_joined"],
            "Manifest/protocol IDs differ")
    require(manifest["test_sha256"] == protocol["data"]["test_parquet_sha256"],
            "Dataset hash differs")
    require(set(manifest["runs"]) == set(MODELS[1:]), "Unexpected model runs")
    for key, value in protocol["decoding"].items():
        if key == "prompt":
            require(manifest["decoding"][key] == "default", "Prompt name differs")
        elif key == "batch_size":
            require(manifest[key] == value, "Batch size differs")
        elif key != "identical_for_both_models":
            require(manifest["decoding"][key] == value, "Decoding differs: " + key)
    require(manifest["prompt_template_sha256"] == hashlib.sha256(b"summarize: {article}").hexdigest(),
            "Prompt text differs")
    values = {}
    for model in MODELS:
        saved = scores["models"][model]
        require(all(set(r["rouge"]) == set(MODELS) for r in records), "Missing per-article system")
        values[model] = {}
        for metric in METRICS:
            v = [r["rouge"][model][metric] for r in records]
            require(all(isinstance(x, (int, float)) and not isinstance(x, bool)
                        and math.isfinite(x) and 0 <= x <= 1 for x in v), "Invalid metric")
            values[model][metric] = v
            check_stat(saved[metric], v, model + "/" + metric)
            if model != "lead3":
                check_stat(saved["minus_lead3"][metric],
                           [a - b for a, b in zip(v, values["lead3"][metric])], model + " minus Lead-3")
        close(saved["mean_words"], sum(r["words"][model] for r in records) / 500, "Mean words")
        if model == "lead3":
            continue
        run = manifest["runs"][model]
        require(run["model"] == protocol["models"][model]["id"]
                and run["revision"] == run["resolved_revision"] == protocol["models"][model]["revision"],
                "Model revision differs")
        require(run["sessions"] and all(s["device"] == "cpu" and s["threads"] == 2
                                        for s in run["sessions"]), "Unexpected execution device/threads")
        meta = [r["generation"][model] for r in records]
        expected = {"truncated_inputs": sum(m["truncated"] for m in meta),
                    "mean_input_tokens": sum(m["input_tokens"] for m in meta) / 500,
                    "hit_max_new_tokens": sum(m["hit_max_new_tokens"] for m in meta),
                    "mean_output_tokens": sum(m["output_tokens"] for m in meta) / 500,
                    "failures": sum(m["failed"] for m in meta),
                    "empty_predictions": sum(m["empty_prediction"] for m in meta)}
        require(saved["generation"] == expected, "Generation summary differs")
        for key in ("truncated_inputs", "hit_max_new_tokens", "failures"):
            require(run[key] == expected[key], "Manifest generation count differs")
    pair = scores["pairwise"]
    require(set(pair) == {"t5_base_minus_t5_cnndm"}, "Pairwise systems differ")
    for metric in METRICS:
        check_stat(pair["t5_base_minus_t5_cnndm"][metric],
                   [a - b for a, b in zip(values["t5_base"][metric], values["t5_cnndm"][metric])],
                   "T5 pair/" + metric)
    return {"verified": True, "articles": 500, "systems": list(MODELS),
            "scope": "text-free aggregation/provenance; no model inference or ROUGE extraction"}


def main():
    def read(suffix):
        return json.loads((ROOT / "results" / f"{PREFIX}_{suffix}_v1.json").read_text())
    ids = (ROOT / "results/cnndm_test_sample_seed0_n500.ids.txt").read_text().split()
    print(json.dumps(verify(read("scores"), read("per_article"), ids,
                            read("protocol"), read("manifest")), indent=2))


if __name__ == "__main__":
    main()
