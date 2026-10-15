"""Leakage-aware raw-feature baselines for synthetic customer risk data.

Input CSV must contain one row per customer/transaction observation, a stable
customer_id, an approval label, and original pre-decision features. Never include
post-decision variables or rule-derived target proxies as input features.

Example:
python raw_feature_baseline.py --csv data/heldout.csv --target approved \
    --group customer_id --exclude approval_prob default_prob adjusted_rate
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, average_precision_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def run(csv, target, group, exclude=(), seed=42):
    frame = pd.read_csv(csv)
    if frame.empty or frame[group].nunique() < 3:
        raise ValueError("Need at least three distinct customer groups")
    if frame[[target, group]].isna().any().any():
        raise ValueError("Target and group IDs must not be missing")
    forbidden = {target, group, *exclude}
    # Conservative default: reject columns that likely encode post-decision outcomes.
    suspect = [c for c in frame if c not in forbidden and any(
        word in c.lower() for word in ("approved", "approval", "default_prob",
                                      "recommended_rate", "decision", "label"))]
    if suspect:
        raise ValueError(f"Potential target leakage columns: {suspect}; explicitly exclude them")
    features = frame.drop(columns=list(forbidden))
    if features.shape[1] == 0:
        raise ValueError("No usable input features")
    y = frame[target]
    if y.nunique() != 2:
        raise ValueError("Binary classification requires two target classes")
    groups = frame[group]
    train_idx, test_idx = next(GroupShuffleSplit(
        n_splits=1, test_size=0.2, random_state=seed).split(features, y, groups))
    if set(groups.iloc[train_idx]) & set(groups.iloc[test_idx]):
        raise AssertionError("Customer leakage between train and test")
    if y.iloc[train_idx].nunique() != 2 or y.iloc[test_idx].nunique() != 2:
        raise ValueError("Both splits must contain both classes; change seed or collect more data")
    numeric = features.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in features if c not in numeric]
    preprocess = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), numeric),
        ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                  ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    models = {
        "majority": DummyClassifier(strategy="most_frequent"),
        "raw_logistic": Pipeline([("preprocess", preprocess),
                                  ("classifier", LogisticRegression(max_iter=2000, random_state=seed))]),
    }
    scores = {}
    for name, model in models.items():
        model.fit(features.iloc[train_idx], y.iloc[train_idx])
        pred = model.predict(features.iloc[test_idx])
        probability = model.predict_proba(features.iloc[test_idx])[:, list(model.classes_).index(1)]
        scores[name] = {
            "balanced_accuracy": float(balanced_accuracy_score(y.iloc[test_idx], pred)),
            "approved_f1": float(f1_score(y.iloc[test_idx], pred, pos_label=1, zero_division=0)),
            "roc_auc": float(roc_auc_score(y.iloc[test_idx], probability)),
            "average_precision": float(average_precision_score(y.iloc[test_idx], probability)),
        }
    return {
        "status": "measured", "seed": seed, "train_rows": len(train_idx),
        "test_rows": len(test_idx), "train_customers": int(groups.iloc[train_idx].nunique()),
        "test_customers": int(groups.iloc[test_idx].nunique()),
        "features": features.columns.tolist(), "scores": scores,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--target", default="approved")
    parser.add_argument("--group", default="customer_id")
    parser.add_argument("--exclude", nargs="*", default=[])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("outputs/raw_baseline.json"))
    args = parser.parse_args()
    result = run(args.csv, args.target, args.group, args.exclude, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
