"""Tests for the Week-1 feature pipeline and baseline, using synthetic HCRL-format CSVs.

The real HCRL files are not in the repo (data/raw is gitignored), so these tests
generate small CAN logs with the same column layout: a periodic normal bus plus an
injected flood of ID 0x000 in the second half, flagged 'T'.
"""

from __future__ import annotations

import numpy as np
import pytest

import mlflow
from ids_model.features import (
    MSG_FEATURES,
    WINDOW_SIZE,
    add_message_features,
    load_hcrl_csv,
    make_windows,
    time_split,
)
from ids_model.train import train_one


def _write_synthetic_hcrl(path, n_normal=3000, n_attack=1000, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    t = 1478198376.0
    # normal: IDs 0x316 (every 10 ms), 0x540 (every 20 ms), 0x2A0 (every 15 ms)
    periods = {0x316: 0.010, 0x540: 0.020, 0x2A0: 0.015}
    ids = list(periods)
    # Real HCRL attack captures interleave injected frames across the whole run,
    # so do the same here: blocks of normal traffic followed by a burst of flood frames.
    n_blocks = 20
    normal_per_block = n_normal // n_blocks
    attack_per_block = n_attack // n_blocks
    i = 0
    for _ in range(n_blocks):
        for _ in range(normal_per_block):
            cid = ids[i % len(ids)]
            i += 1
            t += periods[cid] / len(ids) + rng.normal(0, 1e-4)
            data = rng.integers(0, 40, size=8)  # low-entropy payload
            rows.append((t, cid, 8, data, "R"))
        for _ in range(attack_per_block):
            t += 0.0003
            data = rng.integers(0, 256, size=8)  # random payload
            rows.append((t, 0x000, 8, data, "T"))
    with open(path, "w") as f:
        for ts, cid, dlc, data, flag in rows:
            bytes_hex = ",".join(f"{b:02X}" for b in data)
            f.write(f"{ts:.6f},{cid:04X},{dlc},{bytes_hex},{flag}\n")
    return path


@pytest.fixture
def synthetic_csv(tmp_path):
    return _write_synthetic_hcrl(tmp_path / "DoS_attack_dataset.csv")


def test_loader_parses_hcrl_columns(synthetic_csv):
    df = load_hcrl_csv(synthetic_csv)
    assert {"timestamp", "can_id", "dlc", "label"}.issubset(df.columns)
    assert all(f"d{i}" in df.columns for i in range(8))
    assert df["timestamp"].is_monotonic_increasing
    assert df.loc[df["can_id"] == 0x000, "label"].eq(1).all()
    assert df.loc[df["can_id"] != 0x000, "label"].eq(0).all()
    assert df["d0"].between(0, 255).all()


def test_loader_without_flag_is_all_normal(tmp_path):
    p = tmp_path / "normal_run.csv"
    p.write_text("1.0,0316,8,01,02,03,04,05,06,07,08\n1.1,0316,8,01,02,03,04,05,06,07,08\n")
    df = load_hcrl_csv(p)
    assert df["label"].sum() == 0


def test_inter_arrival_features(synthetic_csv):
    df = add_message_features(load_hcrl_csv(synthetic_csv))
    assert (df["dt_global"] >= 0).all()
    # first message of each ID has dt_same_id == 0
    first_rows = df.groupby("can_id").head(1)
    assert (first_rows["dt_same_id"] == 0).all()
    # for the attack ID, same-ID gap is ~0.3 ms
    atk = df.loc[df["can_id"] == 0x000, "dt_same_id"].iloc[1:]
    assert np.isclose(atk.median(), 0.0003, atol=1e-5)


def test_windows_shape_and_labels(synthetic_csv):
    df = add_message_features(load_hcrl_csv(synthetic_csv))
    X, y, t, names = make_windows(df, WINDOW_SIZE, 8)
    n_expected = (len(df) - WINDOW_SIZE) // 8 + 1
    assert X.shape == (n_expected, 3 * len(MSG_FEATURES) + 2)
    assert len(names) == X.shape[1]
    assert len(y) == len(t) == n_expected
    assert np.all(np.diff(t) >= 0)
    # attacks only in the tail, so some windows are positive and some negative
    assert 0 < y.sum() < len(y)
    assert y[0] == 0 and y[-1] == 1
    assert y[: int(len(y) * 0.7)].sum() > 0  # training split contains attacks too


def test_time_split_is_chronological(synthetic_csv):
    df = add_message_features(load_hcrl_csv(synthetic_csv))
    X, y, t, _ = make_windows(df)
    X_tr, X_te, y_tr, y_te, t_tr, t_te = time_split(X, y, t, 0.7)
    assert len(X_tr) + len(X_te) == len(X)
    assert t_tr.max() <= t_te.min()


def test_short_file_raises(tmp_path):
    p = tmp_path / "tiny.csv"
    p.write_text("1.0,0316,8,01,02,03,04,05,06,07,08,R\n")
    df = add_message_features(load_hcrl_csv(p))
    with pytest.raises(ValueError):
        make_windows(df)


def test_train_one_logs_to_mlflow_and_detects_flood(synthetic_csv, tmp_path):
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    mlflow.set_experiment("test-can-ids")
    metrics = train_one(synthetic_csv, "DoS")
    # the synthetic flood is trivially separable; the detector should find it
    assert metrics["f1"] >= 0.95, metrics
    assert set(metrics) == {"precision", "recall", "f1"}


def test_loader_handles_short_dlc_rows(tmp_path):
    """Real HCRL files have DLC < 8 rows; the flag is then not in column 11."""
    p = tmp_path / "short_dlc.csv"
    p.write_text(
        "1.0,0545,8,d8,00,00,8a,00,00,00,00,R\n"
        "1.1,02b0,5,ff,7f,00,05,49,T\n"
        "1.2,0316,2,aa,bb,R\n"
    )
    df = load_hcrl_csv(p)
    assert list(df["dlc"]) == [8, 5, 2]
    assert list(df["label"]) == [0, 1, 0]
    row = df.iloc[1]
    assert [row[f"d{i}"] for i in range(8)] == [0xFF, 0x7F, 0, 5, 0x49, 0, 0, 0]
    assert df.iloc[2][["d0", "d1"]].tolist() == [0xAA, 0xBB]
