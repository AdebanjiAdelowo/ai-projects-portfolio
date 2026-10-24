"""Leakage-aware raw-feature baselines for synthetic customer risk data.

Input CSV must contain one row per customer/transaction observation, a stable
customer_id, a 0/1 approval label, and original pre-decision features. Never
include post-decision variables or rule-derived target proxies as input features.

Two protocols:
  holdout (default)  one customer-disjoint 80/20 split
  --cv-repeats N     N repetitions of customer-grouped stratified 5-fold CV with
                     out-of-fold predictions, the protocol notebook 03 uses for
                     its embedding models, so the numbers are directly comparable

Example (data from scripts/make_synthetic_dataset.py):
python raw_feature_baseline.py --csv data/synthetic_pairs_v1.csv --target approved \
    --group customer_id --exclude default_prob adj_rate client_idx txn_idx \
    transaction_id product_id --cv-repeats 10
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             f1_score, log_loss, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Substrings that usually mark post-decision outcomes or rule outputs.
SUSPECT_WORDS = ("approved", "approval", "default_prob", "recommended_rate", "adj_rate",
                 "adjusted_rate", "decision", "label")
# Baselines that use no features: per-fold base rates differ slightly, which would give them a
# spurious ranking, so their ROC-AUC is undefined and average precision is the prevalence.
NO_INFORMATION = ("majority", "prior")
# Identifier-like columns let a model memorise rows or customers.
IDENTIFIER = re.compile(r"(^|_)(id|idx|index)$", re.IGNORECASE)


def expected_calibration_error(y, probability, bins=10):
    y, probability = np.asarray(y), np.asarray(probability)
    edges = np.linspace(0, 1, bins + 1)
    index = np.clip(np.digitize(probability, edges[1:-1]), 0, bins - 1)
    return float(sum(abs(y[index == b].mean() - probability[index == b].mean()) * (index == b).mean()
                     for b in range(bins) if (index == b).any()))


def score(y, probability, ranks=True):
    probability = np.clip(probability, 1e-6, 1 - 1e-6)
    pred = (probability >= 0.5).astype(int)
    if not ranks:
        return {**score(y, probability), "roc_auc": None, "average_precision": float(np.mean(y))}
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "approved_f1": float(f1_score(y, pred, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probability)) if len(set(probability)) > 1 else None,
        "average_precision": float(average_precision_score(y, probability)),
        "brier": float(brier_score_loss(y, probability)),
        "log_loss": float(log_loss(y, probability, labels=[0, 1])),
        "ece_10_bins": expected_calibration_error(y, probability),
    }


def cluster_bootstrap_ci(y, probability, groups, metric, resamples=1000, seed=0):
    """Percentile 95% CI resampling whole groups (customers), so repeated rows stay together."""
    y, probability, groups = np.asarray(y), np.asarray(probability), np.asarray(groups)
    unique, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(unique))]
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(resamples):
        rows = np.concatenate([members[g] for g in rng.integers(0, len(unique), len(unique))])
        if len(set(y[rows])) == 2:
            values.append(metric(y[rows], probability[rows]))
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def load(csv, target, group, exclude):
    frame = pd.read_csv(csv)
    if frame.empty or frame[group].nunique() < 3:
        raise ValueError("Need at least three distinct customer groups")
    if frame[[target, group]].isna().any().any():
        raise ValueError("Target and group IDs must not be missing")
    if not set(frame[target].unique()) <= {0, 1} or frame[target].nunique() != 2:
        raise ValueError("Binary classification requires a 0/1 target with both classes; "
                         "1 is treated as the positive (approved) class")
    forbidden = {target, group, *exclude}
    unknown = set(exclude) - set(frame.columns)
    if unknown:
        raise ValueError(f"Excluded columns not in data: {sorted(unknown)}")
    candidates = [c for c in frame if c not in forbidden]
    suspect = [c for c in candidates if any(word in c.lower() for word in SUSPECT_WORDS)]
    if suspect:
        raise ValueError(f"Potential target leakage columns: {suspect}; explicitly exclude them")
    identifiers = [c for c in candidates if IDENTIFIER.search(c)]
    if identifiers:
        raise ValueError(f"Identifier-like columns {identifiers} would allow memorisation "
                         "(leakage); explicitly exclude them")
    features = frame.drop(columns=list(forbidden))
    if features.shape[1] == 0:
        raise ValueError("No usable input features")
    return features, frame[target].astype(int), frame[group]


def models(features, seed):
    numeric = features.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in features if c not in numeric]
    linear_prep = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), numeric),
        ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                  ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    tree_prep = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))]),
         categorical),
    ])
    return {
        # Hard 0/1 probabilities: the accuracy reference, not a calibration reference.
        "majority": DummyClassifier(strategy="most_frequent"),
        # Training-fold base rate: the reference for Brier, log loss and ECE.
        "prior": DummyClassifier(strategy="prior"),
        "raw_logistic": Pipeline([("preprocess", linear_prep),
                                  ("classifier", LogisticRegression(max_iter=2000, random_state=seed))]),
        # Shallow tree: can represent threshold rules like the synthetic labeller.
        "raw_tree_depth4": Pipeline([("preprocess", tree_prep),
                                     ("classifier", DecisionTreeClassifier(max_depth=4, random_state=seed))]),
        "raw_hist_gbm": Pipeline([("preprocess", tree_prep),
                                  ("classifier", HistGradientBoostingClassifier(random_state=seed))]),
    }


def positive_probability(model, X):
    return model.predict_proba(X)[:, list(model.classes_).index(1)]


def run(csv, target, group, exclude=(), seed=42):
    features, y, groups = load(csv, target, group, exclude)
    train_idx, test_idx = next(GroupShuffleSplit(
        n_splits=1, test_size=0.2, random_state=seed).split(features, y, groups))
    if set(groups.iloc[train_idx]) & set(groups.iloc[test_idx]):
        raise AssertionError("Customer leakage between train and test")
    if y.iloc[train_idx].nunique() != 2 or y.iloc[test_idx].nunique() != 2:
        raise ValueError("Both splits must contain both classes; change seed or collect more data")
    scores = {}
    for name, model in models(features, seed).items():
        model.fit(features.iloc[train_idx], y.iloc[train_idx])
        scores[name] = score(y.iloc[test_idx].to_numpy(),
                             positive_probability(model, features.iloc[test_idx]),
                             ranks=name not in NO_INFORMATION)
    return {
        "status": "measured", "protocol": "customer_disjoint_holdout_80_20", "seed": seed,
        "train_rows": len(train_idx), "test_rows": len(test_idx),
        "train_customers": int(groups.iloc[train_idx].nunique()),
        "test_customers": int(groups.iloc[test_idx].nunique()),
        "features": features.columns.tolist(), "scores": scores,
    }


def run_grouped_cv(csv, target, group, exclude=(), repeats=10, folds=5, bootstrap=0):
    """Repeated StratifiedGroupKFold with out-of-fold probabilities (fold seeds 0..repeats-1).

    The spread over fold seeds only reflects how customers were assigned to folds. With
    bootstrap > 0, fold seed 0's out-of-fold predictions also get a customer-level cluster
    bootstrap 95% CI, which reflects sampling of customers around those fixed predictions. It
    does not include the variability from refitting the models on resampled data.
    """
    features, y, groups = load(csv, target, group, exclude)
    per_repeat = {name: [] for name in models(features, 0)}
    intervals = {}
    for fold_seed in range(repeats):
        cv = StratifiedGroupKFold(folds, shuffle=True, random_state=fold_seed)
        for train, test in cv.split(features, y, groups):
            if set(groups.iloc[train]) & set(groups.iloc[test]):
                raise AssertionError("Customer leakage between folds")
        for name, model in models(features, fold_seed).items():
            probability = cross_val_predict(clone(model), features, y, cv=cv, groups=groups,
                                            method="predict_proba")[:, 1]
            per_repeat[name].append(score(y.to_numpy(), probability,
                                          ranks=name not in NO_INFORMATION))
            if bootstrap and fold_seed == 0:
                intervals[name] = {
                    "roc_auc": (cluster_bootstrap_ci(y, probability, groups, roc_auc_score, bootstrap)
                                if name not in NO_INFORMATION else None),
                    "brier": cluster_bootstrap_ci(y, probability, groups, brier_score_loss, bootstrap),
                }

    def aggregate(records):
        out = {}
        for key in records[0]:
            values = [r[key] for r in records if r[key] is not None]
            out[key] = ({"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                         "min": float(np.min(values)), "max": float(np.max(values))}
                        if values else None)
        return out

    result = {
        "status": "measured", "protocol": f"stratified_group_{folds}fold_x{repeats}",
        "fold_seeds": list(range(repeats)), "rows": len(y),
        "customers": int(groups.nunique()), "positive_rate": float(y.mean()),
        "features": features.columns.tolist(),
        "scores": {name: aggregate(records) for name, records in per_repeat.items()},
    }
    if bootstrap:
        result["customer_bootstrap_95ci_fold_seed_0"] = {"resamples": bootstrap, **intervals}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--target", default="approved")
    parser.add_argument("--group", default="customer_id")
    parser.add_argument("--exclude", nargs="*", default=[])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cv-repeats", type=int, default=0,
                        help="Use repeated customer-grouped 5-fold CV instead of one holdout")
    parser.add_argument("--bootstrap", type=int, default=0,
                        help="With --cv-repeats: customer cluster-bootstrap resamples for 95%% CIs")
    parser.add_argument("--output", type=Path, default=Path("outputs/raw_baseline.json"))
    args = parser.parse_args()
    if args.output.resolve() == args.csv.resolve():
        parser.error("Output must not overwrite the input CSV")
    if args.cv_repeats:
        result = run_grouped_cv(args.csv, args.target, args.group, args.exclude, args.cv_repeats,
                                bootstrap=args.bootstrap)
    else:
        result = run(args.csv, args.target, args.group, args.exclude, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
