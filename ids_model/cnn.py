"""Week-2 deep model: 1D-CNN intrusion detector, trained with MLflow tracking and exported to ONNX.

Usage:
    uv run python -m ids_model.cnn --data-dir data/raw --out-dir models

All attack files found in --data-dir are used. Each file is split chronologically
(first 70% train, last 30% test) BEFORE the splits are combined, so no test window
precedes a training window from the same capture. One multi-attack model is trained
and exported; test metrics are reported per attack type for comparison with the
Week-1 XGBoost baseline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlflow
import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from torch import nn

from ids_model.features import (
    ATTACK_FILES,
    N_SEQ_FEATURES,
    SEQ_STEP,
    SEQ_WINDOW,
    add_message_features,
    load_hcrl_csv,
    make_sequences,
)

OPSET = 17


class IdsCNN(nn.Module):
    """Input (batch, window, features) -> logit (batch,). Concat max+mean pooling over time."""

    def __init__(self, n_features: int = N_SEQ_FEATURES, channels: tuple[int, int] = (32, 64)):
        super().__init__()
        c1, c2 = channels
        self.conv1 = nn.Conv1d(n_features, c1, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(c1, c2, kernel_size=3, padding=1)
        self.head = nn.Sequential(nn.Linear(2 * c2, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.transpose(1, 2)  # (B, F, W)
        h = torch.relu(self.conv1(h))
        h = torch.relu(self.conv2(h))
        pooled = torch.cat([h.amax(dim=2), h.mean(dim=2)], dim=1)
        return self.head(pooled).squeeze(1)


class ProbabilityWrapper(nn.Module):
    """Exported graph: returns attack probability, so the C++ runtime needs no sigmoid."""

    def __init__(self, model: IdsCNN):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.model(x))


def export_onnx(model: IdsCNN, path: Path) -> Path:
    model.eval()
    wrapper = ProbabilityWrapper(model).eval()
    dummy = torch.zeros(1, SEQ_WINDOW, N_SEQ_FEATURES, dtype=torch.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        dummy,
        str(path),
        input_names=["window"],
        output_names=["attack_probability"],
        dynamic_axes={"window": {0: "batch"}, "attack_probability": {0: "batch"}},
        opset_version=OPSET,
        dynamo=False,
    )
    return path


EVAL_BATCH = 8192  # bounds activation memory: a full-set forward pass can exceed 16 GB


def onnx_predict(onnx_path: Path, X: np.ndarray, batch: int = EVAL_BATCH) -> np.ndarray:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    out = np.empty(len(X), dtype=np.float32)
    for s in range(0, len(X), batch):
        chunk = np.ascontiguousarray(X[s : s + batch], dtype=np.float32)
        out[s : s + batch] = sess.run(None, {"window": chunk})[0].reshape(-1)
    return out


def torch_predict(model: IdsCNN, X: np.ndarray, batch: int = EVAL_BATCH) -> np.ndarray:
    model.eval()
    out = np.empty(len(X), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(X), batch):
            xb = torch.from_numpy(np.ascontiguousarray(X[s : s + batch], dtype=np.float32))
            out[s : s + batch] = torch.sigmoid(model(xb)).numpy()
    return out


def build_splits(data_dir: Path, train_frac: float = 0.7):
    """Per-file chronological split, then concatenated. Returns train arrays and per-attack test sets."""
    X_tr, y_tr = [], []
    tests: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for attack, filename in ATTACK_FILES.items():
        path = data_dir / filename
        if not path.exists():
            print(f"[skip] {attack}: {path} not found")
            continue
        X, y, _ = make_sequences(add_message_features(load_hcrl_csv(path)))
        cut = int(len(X) * train_frac)
        X_tr.append(X[:cut])
        y_tr.append(y[:cut])
        tests[attack] = (X[cut:], y[cut:])
    if not tests:
        raise SystemExit(f"No attack files found in {data_dir}.")
    return np.concatenate(X_tr), np.concatenate(y_tr), tests


def train(
    X: np.ndarray,
    y: np.ndarray,
    epochs: int = 15,
    batch_size: int = 256,
    lr: float = 1e-3,
    seed: int = 42,
) -> IdsCNN:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = IdsCNN()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    pos = max(int(y.sum()), 1)
    neg = max(int(len(y) - y.sum()), 1)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg / pos, dtype=torch.float32))

    Xt = torch.from_numpy(X)
    yt = torch.from_numpy(y.astype(np.float32))
    gen = torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=gen)
        total = 0.0
        for start in range(0, len(Xt), batch_size):
            b = perm[start : start + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(Xt[b]), yt[b])
            loss.backward()
            opt.step()
            total += float(loss) * len(b)
        mlflow.log_metric("train_loss", total / len(Xt), step=epoch)
    return model


def classify_metrics(prob: np.ndarray, y: np.ndarray) -> dict[str, float]:
    pred = (prob >= 0.5).astype(int)
    return {
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
    }


def evaluate(model: IdsCNN, X: np.ndarray, y: np.ndarray, onnx_path: Path) -> tuple[dict[str, float], np.ndarray]:
    """Metrics for one test set, plus the PyTorch probabilities (kept for pooling)."""
    prob = torch_predict(model, X)
    onnx_prob = onnx_predict(onnx_path, X)
    # Parity check: the ONNX graph must agree with PyTorch on the same inputs.
    metrics = classify_metrics(prob, y)
    metrics["onnx_max_abs_diff"] = float(np.abs(prob - onnx_prob).max()) if len(X) else float("nan")
    return metrics, prob


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("models"))
    parser.add_argument("--experiment", default="can-ids-cnn")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--tracking-uri", default=None, help="defaults to local ./mlruns")
    args = parser.parse_args()

    if args.tracking_uri:
        mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment)

    X_tr, y_tr, tests = build_splits(args.data_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = args.out_dir / "ids_cnn.onnx"

    with mlflow.start_run(run_name="ids_cnn_multi_attack"):
        mlflow.log_params(
            {
                "model": "1D-CNN (conv 32-64, concat max/mean pool, MLP head)",
                "window_size": SEQ_WINDOW,
                "window_step": SEQ_STEP,
                "n_features": N_SEQ_FEATURES,
                "split": "per-file time 70/30",
                "attack_types": ",".join(tests),
                "epochs": args.epochs,
                "n_train_windows": len(X_tr),
                "train_attack_rate": float(y_tr.mean()),
                "opset": OPSET,
            }
        )
        model = train(X_tr, y_tr, epochs=args.epochs)
        export_onnx(model, onnx_path)
        mlflow.log_artifact(str(onnx_path))
        example = np.zeros((1, SEQ_WINDOW, N_SEQ_FEATURES), dtype=np.float32)
        mlflow.pytorch.log_model(model, name="model", input_example=example)

        # Evaluate one attack type at a time; pool only the small probability/label vectors.
        per_attack, probs, labels, max_diff = {}, [], [], 0.0
        for attack, (X, y) in tests.items():
            m, prob = evaluate(model, X, y, onnx_path)
            per_attack[attack] = m
            probs.append(prob)
            labels.append(y)
            max_diff = max(max_diff, m["onnx_max_abs_diff"])
            mlflow.log_metrics({f"{attack}_{k}": v for k, v in m.items() if not np.isnan(v)})
            print(f"{attack:>14}  P={m['precision']:.4f}  R={m['recall']:.4f}  F1={m['f1']:.4f}")
            del X
        overall = classify_metrics(np.concatenate(probs), np.concatenate(labels))
        overall["onnx_max_abs_diff"] = max_diff
        mlflow.log_metrics({f"all_{k}": v for k, v in overall.items()})

        report = {"overall": overall, "per_attack": per_attack}
        report_path = args.out_dir / "cnn_metrics.json"
        report_path.write_text(json.dumps(report, indent=2))
        mlflow.log_artifact(str(report_path))

    print(f"ONNX model: {onnx_path}  (overall ONNX max |diff| vs PyTorch = {overall['onnx_max_abs_diff']:.2e})")


if __name__ == "__main__":
    main()
