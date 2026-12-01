"""Python reference latency for the CNN, to compare against ids_runtime_cpp/ids_bench.

Times the same work the C++ benchmark times (one 32x12 window -> ONNX Runtime score),
with ONNX Runtime's Python API and with the PyTorch model.

Usage:
    uv run python -m ids_model.bench_python --onnx models/ids_cnn.onnx --iterations 2000
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from ids_model.cnn import IdsCNN
from ids_model.features import N_SEQ_FEATURES, SEQ_WINDOW


def _report(name: str, times_us: np.ndarray) -> None:
    p50, p95, p99 = np.percentile(times_us, [50, 95, 99])
    print(f"{name:<28} mean={times_us.mean():8.1f}us  p50={p50:8.1f}us  p95={p95:8.1f}us  p99={p99:8.1f}us")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=Path, default=Path("models/ids_cnn.onnx"))
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--warmup", type=int, default=100)
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    window = rng.random((1, SEQ_WINDOW, N_SEQ_FEATURES), dtype=np.float32)

    sess = ort.InferenceSession(
        str(args.onnx),
        sess_options=_ort_options(),
        providers=["CPUExecutionProvider"],
    )
    for _ in range(args.warmup):
        sess.run(None, {"window": window})
    times = np.empty(args.iterations)
    for i in range(args.iterations):
        t0 = time.perf_counter()
        sess.run(None, {"window": window})
        times[i] = (time.perf_counter() - t0) * 1e6
    _report("onnxruntime (python)", times)

    torch.set_num_threads(1)
    model = IdsCNN().eval()
    x = torch.from_numpy(window)
    with torch.no_grad():
        for _ in range(args.warmup):
            model(x)
        times = np.empty(args.iterations)
        for i in range(args.iterations):
            t0 = time.perf_counter()
            model(x)
            times[i] = (time.perf_counter() - t0) * 1e6
    _report("pytorch eager (python)", times)


def _ort_options() -> ort.SessionOptions:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return opts


if __name__ == "__main__":
    main()
