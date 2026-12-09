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

ATTACK_FILES = {
    "DoS": "DoS_dataset.csv",
    "Fuzzy": "Fuzzy_dataset.csv",
    "gear_spoofing": "gear_dataset.csv",
    "RPM_spoofing": "RPM_dataset.csv",
}

BYTE_COLS = [f"d{i}" for i in range(N_BYTES)]
MSG_FEATURES = ["can_id", "dlc", *BYTE_COLS, "dt_global", "dt_same_id"]


def load_hcrl_csv(path: str | Path) -> pd.DataFrame:
    """Load one HCRL CSV file into a DataFrame sorted by timestamp.

    Row layout (verified on the real Car-Hacking files):
        timestamp, hex CAN ID, DLC, DLC data bytes (hex), flag ('R' normal / 'T' injected)
    Rows have DLC data bytes, not always 8, so the flag sits at column 3 + DLC.
    Bytes beyond DLC are zero-filled.

    Columns: timestamp (float s), can_id (int), dlc (int), d0..d7 (int 0-255), label (0/1).
    """
    raw = pd.read_csv(
        path,
        header=None,
        dtype=str,
        keep_default_na=False,
        names=list(range(3 + N_BYTES + 1)),
    )
    n = len(raw)
    vals = raw.to_numpy(dtype=object)
    dlc = np.array([int(x) if x else 0 for x in raw[2]], dtype=np.int64)
    if dlc.size and (dlc.max() > N_BYTES or dlc.min() < 0):
        raise ValueError(f"{path}: DLC outside 0..{N_BYTES}")

    df = pd.DataFrame(index=raw.index)
    df["timestamp"] = raw[0].astype(float)
    df["can_id"] = [int(x, 16) if x else 0 for x in raw[1]]
    df["dlc"] = dlc
    for i in range(N_BYTES):
        # only the first DLC fields are data bytes; later columns may hold the flag
        col = [int(x, 16) if (i < d and x) else 0 for x, d in zip(raw[3 + i], dlc)]
        df[f"d{i}"] = col

    flag_col = dlc + 3
    flags = vals[np.arange(n), flag_col]
    df["label"] = np.array([1 if str(f).strip().upper() == "T" else 0 for f in flags], dtype=np.int64)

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


# ---------------------------------------------------------------------------
# Week 2: sequence features for the 1D-CNN.
#
# These formulas are deliberately fixed (no fitted scaler) so the C++ runtime in
# ids_runtime_cpp/ can reproduce them exactly from a raw CAN log. Any change here
# must be mirrored in ids_runtime_cpp/src/can_features.cpp and re-checked with the
# parity test.
# ---------------------------------------------------------------------------

SEQ_WINDOW = 32          # messages per window (CNN input length)
SEQ_STEP = 8             # stride between windows, both in training and in the runtime
N_SEQ_FEATURES = 12      # can_id, dlc, d0..d7, dt_global_ms, dt_same_id_ms
MAX_CAN_ID = 2047.0      # 11-bit standard identifiers


def sequence_features(df: pd.DataFrame) -> np.ndarray:
    """Per-message feature matrix (n_msgs, N_SEQ_FEATURES), float32.

    Requires add_message_features(df) to have been applied.
    """
    out = np.empty((len(df), N_SEQ_FEATURES), dtype=np.float32)
    out[:, 0] = df["can_id"].to_numpy() / MAX_CAN_ID
    out[:, 1] = df["dlc"].to_numpy() / 8.0
    out[:, 2:10] = df[BYTE_COLS].to_numpy() / 255.0
    out[:, 10] = np.log1p(df["dt_global"].to_numpy() * 1000.0) / 10.0
    out[:, 11] = np.log1p(df["dt_same_id"].to_numpy() * 1000.0) / 10.0
    return out


def make_sequences(
    df: pd.DataFrame, window: int = SEQ_WINDOW, step: int = SEQ_STEP
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Windows for the CNN: X (n, window, N_SEQ_FEATURES) float32, y (n,), end times (n,).

    Window k covers messages [k*step, k*step + window). The runtime emits a window
    after message index i whenever i + 1 >= window and (i + 1 - window) % step == 0,
    which matches this layout.
    """
    if len(df) < window:
        raise ValueError(f"need at least {window} messages, got {len(df)}")
    feats = sequence_features(df)
    labels = df["label"].to_numpy(dtype=np.int64)
    times = df["timestamp"].to_numpy(dtype=np.float64)

    starts = np.arange(0, len(df) - window + 1, step)
    idx = starts[:, None] + np.arange(window)[None, :]
    X = feats[idx]
    y = labels[idx].max(axis=1).astype(np.int64)
    return X, y, times[idx[:, -1]]
