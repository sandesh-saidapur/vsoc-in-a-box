"""Compact, cached copies of the HCRL captures, used to replay traffic onto simulated cars.

Each capture is stored as numpy arrays (about 80 MB per 4M messages instead of a pandas frame).
Only the last 30% of each capture is used for replay, the part that training never saw
(the same chronological split as ids_model.train and ids_model.cnn).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ids_model.features import ATTACK_FILES, N_BYTES, load_hcrl_csv

TRAIN_FRAC = 0.7


@dataclass
class Capture:
    name: str
    timestamp: np.ndarray  # float64 seconds, sorted
    can_id: np.ndarray     # uint32
    dlc: np.ndarray        # uint8
    data: np.ndarray       # uint8 (n, 8), zero-padded beyond dlc
    label: np.ndarray      # uint8, 1 = injected

    @property
    def n(self) -> int:
        return len(self.timestamp)

    @property
    def test_start(self) -> int:
        return int(self.n * TRAIN_FRAC)

    def slice_frame(self, start: int, end: int, time_offset: float):
        """DataFrame for messages [start, end) with timestamps rebased to `time_offset`."""
        import pandas as pd

        ts = self.timestamp[start:end]
        df = pd.DataFrame(
            {
                "timestamp": ts - ts[0] + time_offset,
                "can_id": self.can_id[start:end].astype(np.int64),
                "dlc": self.dlc[start:end].astype(np.int64),
                "label": self.label[start:end].astype(np.int64),
            }
        )
        for i in range(N_BYTES):
            df[f"d{i}"] = self.data[start:end, i].astype(np.int64)
        return df


def load_capture(name: str, csv_path: Path, cache_dir: Path) -> Capture:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"{csv_path.stem}.npz"
    if cache.exists():
        z = np.load(cache)
        return Capture(name, z["timestamp"], z["can_id"], z["dlc"], z["data"], z["label"])

    df = load_hcrl_csv(csv_path)
    data = np.column_stack([df[f"d{i}"].to_numpy() for i in range(N_BYTES)]).astype(np.uint8)
    cap = Capture(
        name=name,
        timestamp=df["timestamp"].to_numpy(dtype=np.float64),
        can_id=df["can_id"].to_numpy(dtype=np.uint32),
        dlc=df["dlc"].to_numpy(dtype=np.uint8),
        data=data,
        label=df["label"].to_numpy(dtype=np.uint8),
    )
    np.savez(cache, timestamp=cap.timestamp, can_id=cap.can_id, dlc=cap.dlc, data=cap.data, label=cap.label)
    return cap


def load_pool(data_dir: Path, cache_dir: Path) -> dict[str, Capture]:
    pool: dict[str, Capture] = {}
    for name, filename in ATTACK_FILES.items():
        path = data_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run the download step first")
        pool[name] = load_capture(name, path, cache_dir)
    return pool
