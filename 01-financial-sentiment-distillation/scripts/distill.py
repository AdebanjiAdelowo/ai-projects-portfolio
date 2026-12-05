"""Headless, resumable FinBERT layer-drop + knowledge-distillation job (FIN-01).

Reproduces notebooks 01-03 without pickles: the same Financial PhraseBank
`sentences_allagree` 80/20 stratified split (random_state=42, 453 test
sentences), the same student (FinBERT with the 3 encoder layers of lowest mean
activation norm on 256 training sentences removed) and the same KD loss
(T=3, alpha=0.7, AdamW lr 2e-5, weight decay 0.01, linear decay to 0.1x).

Two deliberate changes from the notebooks:
  * A validation split (10% of train, stratified) is used for per-epoch
    monitoring and best-epoch selection. Notebook 03 evaluated on the test
    split after every epoch.
  * Teacher logits are cached per example, so batches can be shuffled
    (the notebook disabled shuffling to keep its batch-level cache aligned).

The test split is scored once, at the end, for the teacher, the layer-dropped
student without KD, and the best distilled student. With --external-csv the
same three models are also scored on an independent set, and paired
predictions are written for external_holdout_eval.py.

Data: FinancialPhraseBank-v1.0.zip (CC BY-NC-SA 3.0), e.g. from
https://huggingface.co/datasets/takala/financial_phrasebank/resolve/8d3fe0c36d5feec6b3cc5e455b0fcb4820fb9964/data/FinancialPhraseBank-v1.0.zip

Example (GPU):
  python scripts/distill.py --phrasebank-zip FinancialPhraseBank-v1.0.zip \
      --external-csv sent_valid.csv --external-label-map twitter-fin \
      --output-dir outputs/fin01 --epochs 3
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import random
import shutil
import statistics
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

PROJECT_LABELS = {"positive": 0, "negative": 1, "neutral": 2}  # = ProsusAI/finbert id2label


def load_phrasebank(zip_path, subset="AllAgree"):
    """Sentences and project label ids in file order (as the HF loading script reads them)."""
    with zipfile.ZipFile(zip_path) as archive:
        raw = archive.read(f"FinancialPhraseBank-v1.0/Sentences_{subset}.txt")
    texts, labels = [], []
    for line in io.TextIOWrapper(io.BytesIO(raw), encoding="iso-8859-1"):
        line = line.strip()
        if not line:
            continue
        sentence, label = line.rsplit("@", 1)
        texts.append(sentence)
        labels.append(PROJECT_LABELS[label])
    return texts, labels


def make_splits(texts, labels, seed=42, val_fraction=0.1):
    from sklearn.model_selection import train_test_split
    notebook_train_t, test_t, notebook_train_y, test_y = train_test_split(
        texts, labels, test_size=0.2, random_state=seed, stratify=labels)
    train_t, val_t, train_y, val_y = train_test_split(
        notebook_train_t, notebook_train_y, test_size=val_fraction, random_state=seed,
        stratify=notebook_train_y)
    return {"train": (train_t, train_y), "validation": (val_t, val_y), "test": (test_t, test_y),
            "notebook_train": (notebook_train_t, notebook_train_y)}


def split_digest(texts):
    return hashlib.sha256("\n".join(texts).encode()).hexdigest()


def seed_everything(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def layer_importance(model, tokenizer, texts, device, batch_size=16):
    """Mean activation norm per encoder layer (notebook 02, compute_layer_importance)."""
    import torch
    layers = model.bert.encoder.layer
    norms = torch.zeros(len(layers))
    captured = {}
    hooks = [layer.register_forward_hook(
        lambda module, inp, out, i=i: captured.__setitem__(i, (out[0] if isinstance(out, tuple) else out).detach()))
        for i, layer in enumerate(layers)]
    batches = 0
    model.eval()
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            enc = tokenizer(texts[start:start + batch_size], return_tensors="pt", padding=True,
                            truncation=True, max_length=128).to(device)
            model(**enc)
            for i in range(len(layers)):
                norms[i] += captured[i].norm(dim=-1).mean().item()
            batches += 1
    for hook in hooks:
        hook.remove()
    return norms / batches


def drop_layers(model, indices):
    import torch.nn as nn
    model.bert.encoder.layer = nn.ModuleList(
        layer for i, layer in enumerate(model.bert.encoder.layer) if i not in set(indices))
    model.config.num_hidden_layers = len(model.bert.encoder.layer)
    return model


def predict(model, tokenizer, texts, device, batch_size=32):
    import torch
    model.eval()
    out, logits = [], []
    started = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            enc = tokenizer(texts[start:start + batch_size], return_tensors="pt", padding=True,
                            truncation=True, max_length=128).to(device)
            batch_logits = model(**enc).logits
            logits.append(batch_logits.float().cpu())
            out.extend(batch_logits.argmax(-1).tolist())
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    return out, torch.cat(logits), 1000 * elapsed / max(1, len(texts))


def benchmark_latency(model, tokenizer, texts, device, batch_sizes=(1, 32), repeats=5):
    """Matched latency: same texts, warm-up first, median ms/sample over repeats.

    The per-split ``ms_per_sample`` from ``predict`` includes first-call warm-up, which
    penalises whichever model runs first; use these numbers for speed comparisons.
    """
    import torch
    model.eval()
    predict(model, tokenizer, texts[:64], device)  # warm-up (CUDA kernels, allocator)
    result = {"n_texts": len(texts), "repeats": repeats}
    for batch_size in batch_sizes:
        runs = []
        for _ in range(repeats):
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            started = time.perf_counter()
            predict(model, tokenizer, texts, device, batch_size=batch_size)
            runs.append(1000 * (time.perf_counter() - started) / len(texts))
        result[f"batch_{batch_size}"] = {"median_ms_per_sample": round(statistics.median(runs), 4),
                                         "runs_ms_per_sample": [round(r, 4) for r in runs]}
    return result


def disk_size_mb(model, directory=None):
    """Size of the safetensors checkpoint as written by save_pretrained."""
    if directory is None:
        with tempfile.TemporaryDirectory() as tmp:
            model.save_pretrained(tmp)
            return disk_size_mb(model, tmp)
    return round(sum(f.stat().st_size for f in Path(directory).glob("*.safetensors")) / 2 ** 20, 2)


def write_predictions(path, texts, labels, predictions_by_model, prefix):
    names = list(predictions_by_model)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "text", "label", *names])
        writer.writeheader()
        for i, (text, label) in enumerate(zip(texts, labels)):
            writer.writerow({"id": f"{prefix}{i:05d}", "text": text, "label": label,
                             **{n: predictions_by_model[n][i] for n in names}})


def model_stats(model):
    params = sum(p.numel() for p in model.parameters())
    size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 2 ** 20
    return {"params_M": round(params / 1e6, 2), "weights_mb": round(size_mb, 2),
            "layers": model.config.num_hidden_layers}


def score(y, predictions):
    from external_holdout_eval import _metrics
    from sklearn.metrics import f1_score
    m = _metrics(y, predictions)
    m["f1_weighted"] = float(f1_score(y, predictions, average="weighted"))
    return m


def kd_loss(student_logits, teacher_logits, labels, T, alpha):
    import torch.nn.functional as F
    if alpha == 0:
        return F.cross_entropy(student_logits, labels)
    soft = F.kl_div(F.log_softmax(student_logits / T, dim=-1), F.softmax(teacher_logits / T, dim=-1),
                    reduction="batchmean") * T ** 2
    return alpha * soft + (1 - alpha) * F.cross_entropy(student_logits, labels)


def load_external(path, label_map):
    from predict_sentiment import LABEL_MAPS
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return [r["text"] for r in rows], [LABEL_MAPS[label_map][int(r["label"])] for r in rows]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phrasebank-zip", type=Path, required=True)
    parser.add_argument("--teacher", default="ProsusAI/finbert")
    parser.add_argument("--teacher-revision", default="4556d13015211d73dccd3fdd39d39232506f3e43")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-drop", type=int, default=3)
    parser.add_argument("--drop-layers", type=int, nargs="+",
                        help="Explicit layer indices to drop (the committed notebook run dropped 0 1 11)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--temperature", type=float, default=3.0)
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int,
                        help="Fixed data split independent of the training seed (defaults to --seed)")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--skip-latency", action="store_true",
                        help="Skip repeated latency/serialization benchmarks for statistical ablations")
    parser.add_argument("--external-csv", type=Path)
    parser.add_argument("--external-label-map", default="twitter-fin")
    parser.add_argument("--max-train-examples", type=int, help="Smoke tests only")
    parser.add_argument("--max-eval-examples", type=int, help="Smoke tests only")
    args = parser.parse_args(argv)
    if not 0 <= args.alpha <= 1 or args.temperature <= 0 or args.epochs < 1:
        parser.error("Require alpha in [0,1], positive temperature and at least one epoch")
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    import torch
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import LinearLR
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    seed_everything(args.seed)
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    texts, labels = load_phrasebank(args.phrasebank_zip)
    # Every PhraseBank sentence, for external_holdout_eval.py --training-texts overlap checks.
    (out / "phrasebank_allagree_sentences.txt").write_text("\n".join(texts) + "\n", encoding="utf-8")
    split_seed = args.seed if args.split_seed is None else args.split_seed
    splits = make_splits(texts, labels, split_seed)
    if args.max_train_examples:
        splits["train"] = tuple(x[:args.max_train_examples] for x in splits["train"])
    if args.max_eval_examples:
        for name in ("validation", "test"):
            splits[name] = tuple(x[:args.max_eval_examples] for x in splits[name])
    notebook_train_t = splits.pop("notebook_train")[0]
    (train_t, train_y), (val_t, val_y), (test_t, test_y) = (splits[k] for k in ("train", "validation", "test"))
    if len({*train_t} & {*test_t}) or len({*val_t} & {*test_t}):
        raise AssertionError("Identical sentences across splits")

    tokenizer = AutoTokenizer.from_pretrained(args.teacher, revision=args.teacher_revision)
    teacher = AutoModelForSequenceClassification.from_pretrained(
        args.teacher, revision=args.teacher_revision).to(device).eval()
    for p in teacher.parameters():
        p.requires_grad = False
    if {v.lower(): int(k) for k, v in teacher.config.id2label.items()} != PROJECT_LABELS:
        raise ValueError(f"Unexpected teacher labels {teacher.config.id2label}")

    # Notebook 02 ranks layers on the first 256 sentences of its (pre-validation) 80%
    # train split. That uses no labels, so including validation sentences is harmless.
    if args.drop_layers:
        dropped = sorted(args.drop_layers)
    else:
        importance = layer_importance(teacher, tokenizer, notebook_train_t[:256], device)
        dropped = sorted(importance.topk(args.n_drop, largest=False).indices.tolist())
    make_student = lambda: drop_layers(AutoModelForSequenceClassification.from_pretrained(  # noqa: E731
        args.teacher, revision=args.teacher_revision), dropped).to(device)
    student = make_student()

    _, teacher_train_logits, _ = predict(teacher, tokenizer, list(train_t), device)
    # Use exactly the same training RNG stream in matched KD and CE runs even
    # when model construction or teacher caching consumed random numbers.
    if args.deterministic:
        seed_everything(args.seed)
    optimizer = AdamW(student.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train_t) / args.batch_size)
    scheduler = LinearLR(optimizer, start_factor=1.0, end_factor=0.1,
                         total_iters=args.epochs * steps_per_epoch)
    history, best, start_epoch = [], {"epoch": None, "val_macro_f1": -1.0}, 0
    state_path = out / "last_epoch.pt"
    if state_path.exists():  # resume after preemption
        state = torch.load(state_path, weights_only=False)
        student.load_state_dict(state["student"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        if torch.cuda.is_available() and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        history, best, start_epoch = state["history"], state["best"], state["epoch"]
        print(f"Resumed after epoch {start_epoch}")

    labels_t = torch.tensor(train_y)
    for epoch in range(start_epoch, args.epochs):
        student.train()
        order = list(range(len(train_t)))
        random.Random(args.seed + epoch).shuffle(order)
        total = 0.0
        for start in range(0, len(order), args.batch_size):
            idx = order[start:start + args.batch_size]
            enc = tokenizer([train_t[i] for i in idx], return_tensors="pt", padding=True,
                            truncation=True, max_length=128).to(device)
            loss = kd_loss(student(**enc).logits, teacher_train_logits[idx].to(device),
                           labels_t[idx].to(device), args.temperature, args.alpha)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += loss.item()
        val_pred, _, _ = predict(student, tokenizer, list(val_t), device)
        val = score(list(val_y), val_pred)
        history.append({"epoch": epoch + 1, "train_loss": total / steps_per_epoch,
                        "val_accuracy": val["accuracy"], "val_macro_f1": val["macro_f1"]})
        print(json.dumps(history[-1]))
        if val["macro_f1"] > best["val_macro_f1"]:
            best = {"epoch": epoch + 1, "val_macro_f1": val["macro_f1"]}
            if (out / "best_student").exists():
                shutil.rmtree(out / "best_student")
            student.save_pretrained(out / "best_student")
            tokenizer.save_pretrained(out / "best_student")
        torch.save({"student": student.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "python_rng": random.getstate(),
                    "torch_rng": torch.get_rng_state(), "history": history, "best": best,
                    "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    "epoch": epoch + 1}, state_path)

    # Final, single evaluation on the test split (and the external set, if given).
    best_student = AutoModelForSequenceClassification.from_pretrained(out / "best_student").to(device)
    layer_dropped = make_student()
    models = {"teacher": teacher, "layer_dropped_no_kd": layer_dropped, "distilled_student": best_student}
    report = {"job": "FIN-01", "status": "measured", "device": device,
              "teacher": args.teacher, "teacher_revision": args.teacher_revision,
              "phrasebank_zip_sha256": hashlib.sha256(args.phrasebank_zip.read_bytes()).hexdigest(),
              "splits": {k: {"n": len(v[0]), "sha256": split_digest(list(v[0]))} for k, v in splits.items()},
              "dropped_layers": dropped, "hyperparameters": {k: getattr(args, k) for k in (
                  "n_drop", "epochs", "batch_size", "lr", "temperature", "alpha", "seed")},
              "split_seed": split_seed, "deterministic_algorithms": args.deterministic,
              "history": history, "best_epoch_by_validation": best,
              "test_overlap_caveat": "PhraseBank test sentences were likely in ProsusAI/finbert's own "
                                     "fine-tuning data; use the external results for generalisation.",
              "models": {}}
    test_predictions = {}
    for name, model in models.items():
        preds, _, ms = predict(model, tokenizer, list(test_t), device)
        test_predictions[name] = preds
        report["models"][name] = {"test": score(list(test_y), preds),
                                  "ms_per_sample_first_pass_unwarmed": round(ms, 3), **model_stats(model)}
    write_predictions(out / "test_predictions.csv", list(test_t), list(test_y), test_predictions, "test")
    latency_texts = list(test_t)[:256]
    if not args.skip_latency:
        for name, model in models.items():
            report["models"][name]["latency"] = benchmark_latency(model, tokenizer, latency_texts, device)
            report["models"][name]["disk_mb_safetensors"] = disk_size_mb(
                model, out / "best_student" if name == "distilled_student" else None)
    if args.external_csv:
        ext_t, ext_y = load_external(args.external_csv, args.external_label_map)
        paired = {name: predict(model, tokenizer, ext_t, device)[0] for name, model in models.items()}
        for name, preds in paired.items():
            report["models"][name]["external"] = score(ext_y, preds)
        write_predictions(out / "external_predictions.csv", ext_t, ext_y, paired, "ext")
        with (out / "external_paired_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["id", "text", "label", "baseline_pred", "student_pred"])
            writer.writeheader()
            for i, (text, label) in enumerate(zip(ext_t, ext_y)):
                writer.writerow({"id": f"ext{i:05d}", "text": text, "label": label,
                                 "baseline_pred": paired["teacher"][i],
                                 "student_pred": paired["distilled_student"][i]})
        report["external"] = {"csv": args.external_csv.name, "n": len(ext_t),
                              "sha256": hashlib.sha256(args.external_csv.read_bytes()).hexdigest(),
                              "label_map": args.external_label_map,
                              "next": "python external_holdout_eval.py --csv <output-dir>/"
                                      "external_paired_predictions.csv --output <output-dir>/external_eval.json"}
    (out / "fin01_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({name: {k: v for k, v in m.items() if k in ("test", "external", "params_M")}
                      for name, m in report["models"].items()}, indent=1, default=str)[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
