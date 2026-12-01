"""Write the Python reference outputs that the C++ parity test must reproduce.

Usage:
    uv run python -m ids_model.golden --onnx models/ids_cnn.onnx \
        --out ids_runtime_cpp/tests/data

Produces, in --out:
    golden_log.csv       raw HCRL-format CAN messages (synthetic, 300 messages)
    golden_features.csv  per-message feature rows (N_SEQ_FEATURES floats each)
    golden_scores.csv    "end_index,score" for every window the runtime should emit
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ids_model.cnn import onnx_predict
from ids_model.features import (
    SEQ_STEP,
    SEQ_WINDOW,
    add_message_features,
    load_hcrl_csv,
    make_sequences,
    sequence_features,
)
from ids_model.synth import write_synthetic_hcrl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    log = write_synthetic_hcrl(
        args.out / "golden_log.csv", n_normal=250, n_attack=50, n_blocks=5, seed=args.seed
    )
    df = add_message_features(load_hcrl_csv(log))
    feats = sequence_features(df)
    np.savetxt(args.out / "golden_features.csv", feats, fmt="%.9g", delimiter=",")

    X, _, _ = make_sequences(df, SEQ_WINDOW, SEQ_STEP)
    scores = onnx_predict(args.onnx, X)
    ends = np.arange(len(X)) * SEQ_STEP + (SEQ_WINDOW - 1)
    with open(args.out / "golden_scores.csv", "w") as f:
        for e, s in zip(ends, scores):
            f.write(f"{int(e)},{float(s):.9g}\n")

    print(f"wrote {len(feats)} message rows and {len(X)} window scores to {args.out}")


if __name__ == "__main__":
    main()
