"""Frozen-split baselines on a real credit-default dataset (CPU).

Unlike data/synthetic_pairs_v1.csv, the targets here are observed repayment outcomes, not a rule.
Neither dataset contains loan approval decisions, so these scores are not comparable with the
synthetic approval scores in the README.

Datasets (UCI Machine Learning Repository, CC BY 4.0, verified 2026-10-24):
  taiwan        Default of Credit Card Clients, doi:10.24432/C55S3H (Yeh & Lien 2009).
                30,000 Taiwanese card holders; target = default payment in October 2005;
                features = limit, demographics and April-September 2005 bills, payments and
                delinquency status, all observed before the target month.
  south_german  South German Credit, doi:10.24432/C5X89F (Groemping 2019 correction of Statlog).
                1,000 credits granted 1973-1975; target = contract not complied with (bad);
                bad credits heavily oversampled (300 of 1,000), so probabilities reflect the sample.

Protocol: one stratified 60/20/20 train/validation/test split, frozen to a manifest of source row
ids. Rows with identical features share a group and stay in one partition. Hyperparameters are
chosen by validation log loss only; the test partition is scored once, with a group bootstrap 95%
CI and a paired bootstrap for model differences.

Example:
    python scripts/real_credit_eval.py --dataset taiwan --source D/taiwan.zip \
        --manifest splits/taiwan_split_v1.json --output results/real_taiwan_v1.json
"""
import argparse
import hashlib
import importlib.util
import io
import itertools
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

spec = importlib.util.spec_from_file_location(
    "raw_feature_baseline", Path(__file__).resolve().parents[1] / "raw_feature_baseline.py")
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)

SPLIT_SEED = 20261024
LOGISTIC_C = (0.01, 0.1, 1.0, 10.0)
# learning_rate, max_leaf_nodes, min_samples_leaf, l2_regularization
GBM_GRID = list(itertools.product((0.05, 0.1), (15, 31), (20, 100), (0.0, 1.0)))

DATASETS = {
    "taiwan": {
        "zip_sha256": "56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602",
        "member": "default of credit card clients.xls",
        "member_sha256": "30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933",
        "rows": 30000, "positives": 6636,
        "nominal": ["SEX", "EDUCATION", "MARRIAGE"],
        "protected": ["SEX", "MARRIAGE", "AGE"],
    },
    "south_german": {
        "zip_sha256": "0b40d40eb7321693d559e247a556f88a6cc8df8489c3cb2ae084db7592584551",
        "member": "SouthGermanCredit.asc",
        "member_sha256": "5f363343f356ca38a0236baab849e472846399b2176ccc5bd686483dd8a7562f",
        "rows": 1000, "positives": 300,
        # Codes are Haeussler (1979) scores; these have no order, the rest are ordinal or numeric.
        "nominal": ["moral", "verw", "famges", "buerge", "verm", "weitkred", "wohn", "beruf"],
        "protected": ["famges", "alter", "gastarb"],
    },
}


def read_member(dataset, source):
    """Return the verified raw bytes of the dataset file inside the UCI zip."""
    spec = DATASETS[dataset]
    data = Path(source).read_bytes()
    if hashlib.sha256(data).hexdigest() != spec["zip_sha256"]:
        raise ValueError(f"{source} does not match the pinned UCI download for {dataset}")
    member = zipfile.ZipFile(io.BytesIO(data)).read(spec["member"])
    if hashlib.sha256(member).hexdigest() != spec["member_sha256"]:
        raise ValueError(f"{spec['member']} does not match its pinned SHA-256")
    return member


def parse(dataset, member):
    if dataset == "taiwan":
        return pd.read_excel(io.BytesIO(member), header=1)
    return pd.read_csv(io.BytesIO(member), sep=r"\s+")


def prepare(dataset, raw, drop_protected=False):
    """Map a parsed source table to (features, target with 1 = default, row ids, groups)."""
    spec = DATASETS[dataset]
    if dataset == "taiwan":
        if not raw["ID"].is_unique:
            raise ValueError("Taiwan IDs must be unique (one row per card holder)")
        row_id = raw["ID"].astype(int)
        y = raw["default payment next month"].astype(int)
        features = raw.drop(columns=["ID", "default payment next month"])
    else:
        row_id = pd.Series(np.arange(1, len(raw) + 1), index=raw.index)  # 1-based line in .asc
        y = (raw["kredit"] == 0).astype(int)  # kredit 0 = bad: contract not complied with
        features = raw.drop(columns=["kredit"])
    if not set(y.unique()) == {0, 1}:
        raise ValueError("Target must contain both classes")
    if drop_protected:
        features = features.drop(columns=spec["protected"])
    features = features.copy()
    for column in spec["nominal"]:
        if column in features:
            features[column] = features[column].astype(str)
    # No person ids beyond rows: identical feature vectors are kept in one partition.
    groups = pd.util.hash_pandas_object(raw.drop(columns=["ID", "default payment next month",
                                                          "kredit"], errors="ignore"),
                                        index=False)
    return features, y, row_id, groups


def make_split(y, groups, seed=SPLIT_SEED):
    """Stratified group split: 20% test, then 25% of the rest (20% overall) validation."""
    index = np.arange(len(y))
    rest, test = next(StratifiedGroupKFold(5, shuffle=True, random_state=seed)
                      .split(index, y, groups))
    train, val = next(StratifiedGroupKFold(4, shuffle=True, random_state=seed + 1)
                      .split(rest, y.iloc[rest], groups.iloc[rest]))
    return {"train": rest[train], "validation": rest[val], "test": test}


def frozen_split(manifest, dataset, y, row_id, groups):
    """Load the split from the manifest, or create and write it once."""
    position = {rid: i for i, rid in enumerate(row_id)}
    if Path(manifest).exists():
        saved = json.loads(Path(manifest).read_text())
        if saved["dataset"] != dataset or saved["member_sha256"] != DATASETS[dataset]["member_sha256"]:
            raise ValueError(f"{manifest} was frozen for different data")
        parts = {name: np.array([position[r] for r in ids]) for name, ids in saved["row_ids"].items()}
    else:
        parts = make_split(y, groups)
        Path(manifest).parent.mkdir(parents=True, exist_ok=True)
        Path(manifest).write_text(json.dumps({
            "dataset": dataset, "member_sha256": DATASETS[dataset]["member_sha256"],
            "seed": SPLIT_SEED, "row_ids": {k: sorted(int(row_id.iloc[i]) for i in v)
                                            for k, v in parts.items()},
        }) + "\n")
    names = list(parts)
    for a, b in itertools.combinations(names, 2):
        if set(groups.iloc[parts[a]]) & set(groups.iloc[parts[b]]):
            raise AssertionError(f"Group overlap between {a} and {b}")
    if sum(len(v) for v in parts.values()) != len(y):
        raise AssertionError("Split does not cover every row exactly once")
    return parts


def candidates(features, seed=0):
    nominal = [c for c in features if features[c].dtype == object]
    numeric = [c for c in features if c not in nominal]
    linear_prep = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), numeric),
        ("nominal", OneHotEncoder(handle_unknown="ignore"), nominal),
    ])
    nominal_mask = [c in nominal for c in features]
    yield "majority", {}, DummyClassifier(strategy="most_frequent")
    yield "prior", {}, DummyClassifier(strategy="prior")
    for C in LOGISTIC_C:
        yield "logistic", {"C": C}, Pipeline([
            ("preprocess", linear_prep),
            ("classifier", LogisticRegression(C=C, max_iter=5000, random_state=seed))])
    for learning_rate, leaves, min_leaf, l2 in GBM_GRID:
        yield "hist_gbm", {"learning_rate": learning_rate, "max_leaf_nodes": leaves,
                           "min_samples_leaf": min_leaf, "l2_regularization": l2}, \
            HistGradientBoostingClassifier(
                learning_rate=learning_rate, max_leaf_nodes=leaves, min_samples_leaf=min_leaf,
                l2_regularization=l2, max_iter=300, early_stopping=False,
                categorical_features=nominal_mask, random_state=seed)


def as_model_input(features, model):
    """HistGradientBoosting needs numeric codes for its native categorical features."""
    if isinstance(model, HistGradientBoostingClassifier):
        return features.apply(lambda c: c.astype("category").cat.codes if c.dtype == object else c)
    return features


def select_and_test(features, y, groups, parts, resamples=1000):
    """Choose each family's hyperparameters on validation; score the test partition once."""
    train, val, test = parts["train"], parts["validation"], parts["test"]
    best = {}
    for family, params, model in candidates(features):
        # Category codes come from the full column, but codes carry no label information.
        X = as_model_input(features, model)
        fitted = clone(model).fit(X.iloc[train], y.iloc[train])
        p = baseline.positive_probability(fitted, X.iloc[val])
        loss = log_loss(y.iloc[val], np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])
        if family not in best or loss < best[family]["validation_log_loss"]:
            best[family] = {"params": params, "validation_log_loss": float(loss),
                            "model": fitted, "X": X}
    probability, report = {}, {}
    for family, entry in best.items():
        probability[family] = baseline.positive_probability(entry["model"], entry["X"].iloc[test])
        ranks = family not in baseline.NO_INFORMATION
        y_test = y.iloc[test].to_numpy()
        report[family] = {
            "selected_params": entry["params"],
            "validation_log_loss": entry["validation_log_loss"],
            "test": baseline.score(y_test, probability[family], ranks=ranks),
            "test_95ci": {
                "roc_auc": (baseline.cluster_bootstrap_ci(y_test, probability[family],
                                                          groups.iloc[test], roc_auc_score,
                                                          resamples) if ranks else None),
                "brier": baseline.cluster_bootstrap_ci(y_test, probability[family],
                                                       groups.iloc[test], brier_score_loss,
                                                       resamples),
            },
        }
    report["paired_hist_gbm_minus_logistic"] = paired_difference(
        y.iloc[test].to_numpy(), probability["hist_gbm"], probability["logistic"],
        groups.iloc[test].to_numpy(), resamples)
    return report


def paired_difference(y, first, second, groups, resamples=1000, seed=0):
    """Group bootstrap of (first - second) for ROC-AUC and Brier on the same resampled rows."""
    unique, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(unique))]
    rng = np.random.default_rng(seed)
    auc, brier = [], []
    for _ in range(resamples):
        rows = np.concatenate([members[g] for g in rng.integers(0, len(unique), len(unique))])
        if len(set(y[rows])) == 2:
            auc.append(roc_auc_score(y[rows], first[rows]) - roc_auc_score(y[rows], second[rows]))
            brier.append(brier_score_loss(y[rows], first[rows])
                         - brier_score_loss(y[rows], second[rows]))
    interval = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"roc_auc": {"point": float(roc_auc_score(y, first) - roc_auc_score(y, second)),
                        "95ci": interval(auc)},
            "brier": {"point": float(brier_score_loss(y, first) - brier_score_loss(y, second)),
                      "95ci": interval(brier)}}


def run(dataset, raw, manifest, drop_protected=False, resamples=1000):
    features, y, row_id, groups = prepare(dataset, raw, drop_protected)
    parts = frozen_split(manifest, dataset, y, row_id, groups)
    return {
        "status": "measured", "dataset": dataset, "member_sha256": DATASETS[dataset]["member_sha256"],
        "target": "1 = default / contract not complied with", "drop_protected": drop_protected,
        "features": features.columns.tolist(), "split_manifest": str(manifest),
        "partitions": {k: {"rows": len(v), "positive_rate": float(y.iloc[v].mean())}
                       for k, v in parts.items()},
        "bootstrap_resamples": resamples,
        "results": select_and_test(features, y, groups, parts, resamples),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--source", required=True, type=Path, help="UCI zip as downloaded")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--drop-protected", action="store_true",
                        help="Exclude sex, marital status and age (and foreign_worker)")
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    raw = parse(args.dataset, read_member(args.dataset, args.source))
    spec = DATASETS[args.dataset]
    if len(raw) != spec["rows"]:
        raise ValueError(f"Expected {spec['rows']} rows, found {len(raw)}")
    result = run(args.dataset, raw, args.manifest, args.drop_protected, args.bootstrap)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
