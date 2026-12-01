"""Week-1 baseline: XGBoost intrusion detector per HCRL attack type, logged to MLflow.

Usage:
    uv run python -m ids_model.train --data-dir data/raw --experiment can-ids-baseline

Each attack file (e.g. DoS_attack_dataset.csv, Fuzzy_attack_dataset.csv,
gear_dataset.csv, RPM_dataset.csv) is handled as its own attack type: messages are
windowed, split chronologically (first 70% train, last 30% test), and scored with
precision / recall / F1.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mlflow
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score
from xgboost import XGBClassifier

from ids_model.features import (
    WINDOW_SIZE,
    WINDOW_STEP,
    add_message_features,
    load_hcrl_csv,
    make_windows,
    time_split,
)

ATTACK_FILES = {
    "DoS": "DoS_attack_dataset.csv",
    "Fuzzy": "Fuzzy_attack_dataset.csv",
    "gear_spoofing": "gear_dataset.csv",
    "RPM_spoofing": "RPM_dataset.csv",
}


def train_one(csv_path: Path, attack_name: str, seed: int = 42) -> dict[str, float]:
    df = add_message_features(load_hcrl_csv(csv_path))
    X, y, t, _ = make_windows(df, WINDOW_SIZE, WINDOW_STEP)
    X_tr, X_te, y_tr, y_te, _, _ = time_split(X, y, t, train_frac=0.7)
    if y_tr.sum() == 0 or y_te.sum() == 0:
        raise ValueError(
            f"{csv_path.name}: time split has no attack windows in "
            f"{'train' if y_tr.sum() == 0 else 'test'} (train positives={int(y_tr.sum())}, "
            f"test positives={int(y_te.sum())}). Check the file's labelling."
        )

    params = {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "eval_metric": "logloss",
        "random_state": seed,
    }

    with mlflow.start_run(run_name=attack_name):
        mlflow.log_params(
            {
                "attack_type": attack_name,
                "data_file": csv_path.name,
                "window_size": WINDOW_SIZE,
                "window_step": WINDOW_STEP,
                "split": "time 70/30",
                "n_train_windows": len(X_tr),
                "n_test_windows": len(X_te),
                "test_attack_rate": float(y_te.mean()) if len(y_te) else 0.0,
                **{f"xgb_{k}": v for k, v in params.items()},
            }
        )

        model = XGBClassifier(**params)
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_te)

        metrics = {
            "precision": float(precision_score(y_te, y_pred, zero_division=0)),
            "recall": float(recall_score(y_te, y_pred, zero_division=0)),
            "f1": float(f1_score(y_te, y_pred, zero_division=0)),
        }
        mlflow.log_metrics(metrics)
        mlflow.xgboost.log_model(model, artifact_path="model")

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--experiment", default="can-ids-baseline")
    parser.add_argument("--tracking-uri", default=None, help="defaults to local ./mlruns")
    args = parser.parse_args()

    if args.tracking_uri:
        mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment)

    results: dict[str, dict[str, float]] = {}
    for attack, filename in ATTACK_FILES.items():
        path = args.data_dir / filename
        if not path.exists():
            print(f"[skip] {attack}: {path} not found")
            continue
        results[attack] = train_one(path, attack)
        m = results[attack]
        print(f"{attack:>14}  P={m['precision']:.4f}  R={m['recall']:.4f}  F1={m['f1']:.4f}")

    if not results:
        raise SystemExit(f"No attack files found in {args.data_dir}. Expected: {', '.join(ATTACK_FILES.values())}")


if __name__ == "__main__":
    main()
