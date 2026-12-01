"""CAN-bus feature pipeline for the HCRL Car-Hacking dataset.

Raw HCRL CSV rows (no header) look like:
    Timestamp, CAN ID (hex), DLC, D0 ... D7 (hex bytes), Flag ('R' normal / 'T' injected)

Pipeline:
    1. load_hcrl_csv        -> one row per CAN message, with a 0/1 label
    2. add_message_features -> per-message features (ID, DLC, bytes, inter-arrival times)
    3. make_windows         -> sliding windows of W consecutive messages, aggregated
                               into a flat feature vector; a window is an attack
                               if it contains any injected message.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

N_BYTES = 8
WINDOW_SIZE = 32
WINDOW_STEP = 8

BYTE_COLS = [f"d{i}" for i in range(N_BYTES)]
MSG_FEATURES = ["can_id", "dlc", *BYTE_COLS, "dt_global", "dt_same_id"]


def load_hcrl_csv(path: str | Path) -> pd.DataFrame:
    """Load one HCRL CSV file into a DataFrame sorted by timestamp.

    Columns: timestamp (float s), can_id (int), dlc (int), d0..d7 (int 0-255), label (0/1).
    Files without a trailing flag column are treated as all-normal traffic.
    """
    raw = pd.read_csv(path, header=None, dtype=str, keep_default_na=False)
    n_cols = raw.shape[1]
    if n_cols < 3 + N_BYTES:
        raise ValueError(f"{path}: expected at least {3 + N_BYTES} columns, got {n_cols}")

    df = pd.DataFrame(index=raw.index)
    df["timestamp"] = raw[0].astype(float)
    df["can_id"] = raw[1].map(lambda s: int(s, 16) if s else 0)
    df["dlc"] = raw[2].map(lambda s: int(s) if s else 0)
    for i in range(N_BYTES):
        col = raw[3 + i]
        df[f"d{i}"] = col.map(lambda s: int(s, 16) if s else 0)

    if n_cols > 3 + N_BYTES:
        flag = raw[n_cols - 1].str.strip().str.upper()
        df["label"] = (flag == "T").astype(int)
    else:
        df["label"] = 0

    return df.sort_values("timestamp", kind="stable").reset_index(drop=True)


def add_message_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add inter-arrival features: time since previous message (bus-wide) and
    time since previous message with the same CAN ID."""
    out = df.copy()
    out["dt_global"] = out["timestamp"].diff().fillna(0.0)
    out["dt_same_id"] = out.groupby("can_id")["timestamp"].diff().fillna(0.0)
    return out


def _window_stats(values: np.ndarray) -> np.ndarray:
    """values: (n_windows, W, F) -> (n_windows, 3*F) mean, std, max over the window axis."""
    return np.concatenate(
        [values.mean(axis=1), values.std(axis=1), values.max(axis=1)], axis=1
    )


def make_windows(
    df: pd.DataFrame, window: int = WINDOW_SIZE, step: int = WINDOW_STEP
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Build window-level feature vectors.

    Returns (X, y, window_end_time, feature_names). `df` must have message features
    (call add_message_features first) and be sorted by timestamp.
    """
    if len(df) < window:
        raise ValueError(f"need at least {window} messages, got {len(df)}")

    msg = df[MSG_FEATURES].to_numpy(dtype=np.float64)
    labels = df["label"].to_numpy(dtype=np.int64)
    times = df["timestamp"].to_numpy(dtype=np.float64)

    starts = np.arange(0, len(df) - window + 1, step)
    idx = starts[:, None] + np.arange(window)[None, :]  # (n_windows, W)

    stats = _window_stats(msg[idx])  # (n_windows, 3*F)

    # Window-level extras: number of distinct CAN IDs and share of the most frequent ID
    ids = df["can_id"].to_numpy()[idx]
    n_unique = np.array([len(np.unique(row)) for row in ids], dtype=np.float64)
    top_share = np.array(
        [np.unique(row, return_counts=True)[1].max() / window for row in ids], dtype=np.float64
    )
    extras = np.column_stack([n_unique, top_share])

    X = np.hstack([stats, extras])
    feature_names = (
        [f"{agg}_{f}" for agg in ("mean", "std", "max") for f in MSG_FEATURES]
        + ["n_unique_ids", "top_id_share"]
    )

    y = (labels[idx].max(axis=1)).astype(np.int64)  # window is attack if any message is injected
    window_end_time = times[idx[:, -1]]
    return X, y, window_end_time, feature_names


def time_split(
    X: np.ndarray, y: np.ndarray, t: np.ndarray, train_frac: float = 0.7
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Chronological split: the first `train_frac` of windows train, the rest test.
    No shuffling, so the test set is strictly later in time (no leakage)."""
    cut = int(len(X) * train_frac)
    return X[:cut], X[cut:], y[:cut], y[cut:], t[:cut], t[cut:]
