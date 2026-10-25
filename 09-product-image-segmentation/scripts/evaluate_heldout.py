#!/usr/bin/env python3
"""Score methods on the frozen Finegrain Product Masks Lite protocol.

    python scripts/prepare_finegrain.py --out data/finegrain_lite_v2
    python scripts/evaluate_heldout.py --protocol box \\
        --methods box_fill center_rectangle grabcut --output results/finegrain_box_baselines_v1.json

Protocols (EVALUATION_PROTOCOL.md):
  box   primary. Each method sees only the target's ground-truth box plus a 5%
        margin, as in the dataset publisher's evaluation of unconditional
        models; the prediction is pasted back and scored on the full image.
  full  diagnostic. Each distinct image is segmented whole and scored against
        the union of its masks. The dataset marks one chosen object per mask
        (e.g. a hanger, one toy on a shelf), so this measures target ambiguity
        as much as segmentation quality.

Every row's metrics and timings are written so later comparisons can be paired.

Before any data or model is loaded, --output must be a new path outside the
data directory. Every image and mask scored is then checked against the
SHA-256 in manifest version 2, and scoring uses exactly the verified bytes.
The result is published with an exclusive hard link, so an existing file is
never replaced even if it appears while the run is in progress.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluation.baselines import center_rectangle, full_foreground, grabcut  # noqa: E402
from src.evaluation.inputs import load_manifest, verify_inputs  # noqa: E402
from src.evaluation.protocol import (  # noqa: E402
    cluster_bootstrap,
    expand_box,
    predict_in_box,
    score,
)

BOX_MARGIN = 0.05
THRESHOLD = 0.5  # fixed before any model ran; never tuned on this set
METRICS = ("iou", "dice", "precision", "recall", "boundary_f1", "mae", "uncertain_fraction")
METHODS = ("box_fill", "center_rectangle", "grabcut", "birefnet")


def build_predictor(name: str, device: str):
    if name == "box_fill":
        return full_foreground, {}
    if name == "center_rectangle":
        return center_rectangle, {"fraction": 0.7}
    if name == "grabcut":
        return grabcut, {"iterations": 5, "max_side": 512, "seed": 0}
    if name == "birefnet":
        from src.models.birefnet import HF_REPO, BiRefNetModel

        model = BiRefNetModel(device=device)
        model.load()
        return model.predict, {"repo": HF_REPO, "revision": model.revision, "device": device}
    raise ValueError(name)


def units(manifest: dict, protocol: str) -> list[dict]:
    """Evaluation units: one per row (box) or one per distinct image (full)."""
    records = manifest["records"]
    if protocol == "box":
        return [{"records": [r], "stems": [r["stem"]], "cluster": r["cluster"],
                 "boxes": [r["bbox_xyxy"]], "width": r["width"], "height": r["height"]}
                for r in records]
    by_image: dict[int, list[dict]] = defaultdict(list)
    for r in records:
        by_image[r["image_group"]].append(r)
    return [{"records": rs, "stems": [r["stem"] for r in rs], "cluster": rs[0]["cluster"],
             "boxes": None, "width": rs[0]["width"], "height": rs[0]["height"]}
            for rs in by_image.values()]


class OutputPathError(ValueError):
    """--output would overwrite something or land among the inputs."""


def check_output_path(output: Path, data: Path) -> Path:
    """Refuse an existing path (including a dangling symlink) or one inside the data dir."""
    if os.path.lexists(output):
        raise OutputPathError(f"{output} already exists; results are never overwritten")
    resolved = output.resolve()
    data_dir = data.resolve()
    if resolved == data_dir or data_dir in resolved.parents:
        raise OutputPathError(f"{output} is inside the input directory {data}")
    return resolved


def publish_exclusive(payload: bytes, output: Path) -> None:
    """Write ``payload`` to a temporary file, then hard-link it to ``output``.

    ``os.link`` fails if ``output`` exists, so nothing is replaced even when the
    path appears after the start-up check. On failure the temporary file is
    kept so the run is not lost.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    with open(tmp, "xb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(tmp, output)
    except FileExistsError:
        raise OutputPathError(f"{output} appeared during the run; result kept at {tmp}") from None
    tmp.unlink()


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", "."], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return out + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "finegrain_lite_v2")
    parser.add_argument("--protocol", choices=("box", "full"), default="box")
    parser.add_argument("--methods", nargs="+", choices=METHODS, required=True)
    parser.add_argument("--reference", default=None,
                        help="method subtracted in paired differences (default: first)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    parser.add_argument("--limit", type=int, default=None,
                        help="first N units only; output is marked as a smoke run")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    # Output and input checks come before anything is read or loaded.
    output = check_output_path(args.output, args.data)
    manifest, manifest_sha256 = load_manifest(args.data)
    eval_units = units(manifest, args.protocol)
    if args.limit:
        eval_units = eval_units[:args.limit]
    verified = verify_inputs(args.data, [r for u in eval_units for r in u["records"]],
                             manifest, manifest_sha256)

    if args.threads:
        import torch
        torch.set_num_threads(args.threads)

    rows: dict[str, list[dict]] = {}
    configs: dict[str, dict] = {}
    for method in args.methods:
        t_load = time.perf_counter()
        predict, configs[method] = build_predictor(method, args.device)
        configs[method]["load_s"] = round(time.perf_counter() - t_load, 3)
        rows[method] = []
        for unit in eval_units:
            stem0 = unit["stems"][0]
            image = verified.image(unit["records"][0])
            gt = np.zeros(image.shape[:2], dtype=np.float32)
            for record in unit["records"]:
                gt = np.maximum(gt, verified.mask(record))
            t0 = time.perf_counter()
            if args.protocol == "box":
                box = expand_box(unit["boxes"][0], unit["width"], unit["height"], BOX_MARGIN)
                pred = predict_in_box(predict, image, box)
            else:
                pred = np.asarray(predict(image), dtype=np.float32)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            metrics = score(pred, gt, THRESHOLD)
            metrics["uncertain_fraction"] = float(((pred > 0.1) & (pred < 0.9)).mean())
            rows[method].append({"stems": unit["stems"], "cluster": unit["cluster"],
                                 "ms": round(elapsed_ms, 2),
                                 **{k: round(v, 6) for k, v in metrics.items()}})
            print(f"{method:16s} {stem0} IoU={metrics['iou']:.3f} "
                  f"BF1={metrics['boundary_f1']:.3f} {elapsed_ms:.0f} ms", flush=True)

    clusters = [u["cluster"] for u in eval_units]
    summary = {}
    for method, method_rows in rows.items():
        ms = np.array([r["ms"] for r in method_rows])
        summary[method] = {m: cluster_bootstrap([r[m] for r in method_rows], clusters, args.n_boot)
                           for m in METRICS}
        summary[method]["latency_ms"] = {
            "median": float(np.median(ms)), "p90": float(np.quantile(ms, 0.9)),
            "mean": float(ms.mean())}
    reference = args.reference or args.methods[0]
    paired = {}
    for method in args.methods:
        if method == reference:
            continue
        paired[f"{method} - {reference}"] = {
            m: cluster_bootstrap([a[m] - b[m] for a, b in zip(rows[method], rows[reference])],
                                 clusters, args.n_boot)
            for m in ("iou", "dice", "boundary_f1", "mae")}

    import cv2
    result = {
        "smoke_run": bool(args.limit),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "protocol": {"name": args.protocol, "box_margin": BOX_MARGIN, "threshold": THRESHOLD,
                     "boundary_tolerance": "0.75% of image diagonal",
                     "ci": f"95% percentile, cluster bootstrap, {args.n_boot} draws, seed 0",
                     "unit": "row (one target mask)" if args.protocol == "box"
                     else "distinct image vs union of its masks"},
        "dataset": {k: manifest[k] for k in ("dataset", "revision", "parquet_sha256", "license")}
        | {"manifest_sha256": manifest_sha256, "manifest_version": manifest["manifest_version"],
           "verified_files": len(verified.files),
           "units": len(eval_units), "clusters": len(set(clusters))},
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "processor": platform.processor(), "numpy": np.__version__,
                        "opencv": cv2.__version__, "threads": args.threads},
        "methods": configs,
        "summary": summary,
        "paired_differences": paired,
        "rows": rows,
    }
    if "birefnet" in args.methods:
        import torch
        import transformers
        result["environment"] |= {"torch": torch.__version__,
                                  "transformers": transformers.__version__}
    publish_exclusive(json.dumps(result, indent=1).encode(), output)

    print(f"\n| Method | IoU | Dice | Boundary F1 | MAE | median ms |\n|---|---|---|---|---|---|")
    for method, s in summary.items():
        fmt = lambda m, d=3: f"{s[m]['mean']:.{d}f} [{s[m]['ci_low']:.{d}f}, {s[m]['ci_high']:.{d}f}]"
        print(f"| {method} | {fmt('iou')} | {fmt('dice')} | {fmt('boundary_f1')} | "
              f"{fmt('mae', 4)} | {s['latency_ms']['median']:.0f} |")
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
