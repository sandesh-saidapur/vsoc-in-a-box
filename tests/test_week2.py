"""Tests for the Week-2 CNN, its ONNX export and the sequence features shared with the C++ runtime."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from ids_model.cnn import IdsCNN, export_onnx, onnx_predict
from ids_model.features import (
    N_SEQ_FEATURES,
    SEQ_STEP,
    SEQ_WINDOW,
    add_message_features,
    load_hcrl_csv,
    make_sequences,
    sequence_features,
)
from ids_model.synth import write_synthetic_hcrl

REPO = Path(__file__).resolve().parents[1]
GOLDEN = REPO / "ids_runtime_cpp" / "tests" / "data"


@pytest.fixture
def df(tmp_path):
    p = write_synthetic_hcrl(tmp_path / "x.csv", n_normal=600, n_attack=200, n_blocks=8, seed=3)
    return add_message_features(load_hcrl_csv(p))


def test_sequence_features_are_bounded_and_shaped(df):
    feats = sequence_features(df)
    assert feats.shape == (len(df), N_SEQ_FEATURES)
    assert feats.dtype == np.float32
    assert (feats >= 0).all() and (feats <= 1.5).all()


def test_make_sequences_shape_and_end_index(df):
    X, y, t = make_sequences(df)
    n = (len(df) - SEQ_WINDOW) // SEQ_STEP + 1
    assert X.shape == (n, SEQ_WINDOW, N_SEQ_FEATURES)
    assert len(y) == len(t) == n
    # window k must end at message k*step + window - 1 (the runtime relies on this)
    k = 5
    assert t[k] == df["timestamp"].to_numpy()[k * SEQ_STEP + SEQ_WINDOW - 1]


def test_cnn_forward_shape():
    model = IdsCNN().eval()
    out = model(torch.zeros(4, SEQ_WINDOW, N_SEQ_FEATURES))
    assert out.shape == (4,)


def test_onnx_export_matches_torch(tmp_path):
    torch.manual_seed(0)
    model = IdsCNN().eval()
    path = export_onnx(model, tmp_path / "m.onnx")
    rng = np.random.default_rng(0)
    X = rng.random((16, SEQ_WINDOW, N_SEQ_FEATURES), dtype=np.float32)
    with torch.no_grad():
        expected = torch.sigmoid(model(torch.from_numpy(X))).numpy()
    got = onnx_predict(path, X)
    assert got.shape == (16,)
    assert np.abs(got - expected).max() < 1e-5


def test_onnx_model_accepts_dynamic_batch(tmp_path):
    path = export_onnx(IdsCNN().eval(), tmp_path / "m.onnx")
    assert onnx_predict(path, np.zeros((1, SEQ_WINDOW, N_SEQ_FEATURES), np.float32)).shape == (1,)
    assert onnx_predict(path, np.zeros((7, SEQ_WINDOW, N_SEQ_FEATURES), np.float32)).shape == (7,)


def test_golden_files_match_python_features():
    """The committed golden log/features must still be what the Python pipeline produces."""
    if not (GOLDEN / "golden_log.csv").exists():
        pytest.skip("golden files not generated")
    df = add_message_features(load_hcrl_csv(GOLDEN / "golden_log.csv"))
    expected = np.loadtxt(GOLDEN / "golden_features.csv", delimiter=",", dtype=np.float32)
    np.testing.assert_allclose(sequence_features(df), expected, atol=1e-6)
