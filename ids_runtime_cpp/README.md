# ids_runtime_cpp: C++ inference service

Streams a CAN log through the same feature pipeline as training and scores each window
with the exported CNN (ONNX Runtime C++ API).

## Build

Requires CMake and ONNX Runtime (macOS: `brew install cmake onnxruntime`).

```bash
cmake -S ids_runtime_cpp -B ids_runtime_cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build ids_runtime_cpp/build -j
```

Use `-DORT_ROOT=/path/to/onnxruntime` if ONNX Runtime is not under the Homebrew prefix.

## Run

```bash
./ids_runtime_cpp/build/ids_runtime --model models/ids_cnn.onnx --log data/raw/DoS_attack_dataset.csv --threshold 0.5
./ids_runtime_cpp/build/ids_bench   --model models/ids_cnn.onnx --log data/raw/DoS_attack_dataset.csv
```

## Parity test

The C++ feature code and the ONNX scores must match the Python reference:

```bash
uv run python -m ids_model.golden --onnx models/ids_cnn.onnx --out ids_runtime_cpp/tests/data
ctest --test-dir ids_runtime_cpp/build --output-on-failure
```

The golden files are generated from the model in `models/`, so regenerate them whenever the
model is retrained.

## Latency (Week 2)

Measured on Apple Silicon (aarch64, macOS 25), one thread, batch of 1 window (32 messages x 12 features),
5000 timed iterations after warm-up. Synthetic traffic, so treat as a relative comparison rather than a
production number.

| Scorer | mean | p50 | p95 | p99 |
|---|---|---|---|---|
| CNN in ONNX Runtime C++ (`ids_bench`) | 9.4 µs | 9.4 µs | 9.7 µs | 11.1 µs |
| CNN in ONNX Runtime Python (`ids_model.bench_python`) | 10.1 µs | 10.1 µs | 11.0 µs | 11.3 µs |
| CNN in PyTorch eager Python (`ids_model.bench_python`) | 28.7 µs | 28.6 µs | 29.5 µs | 30.0 µs |

Full C++ pipeline (parse, features, windowing, scoring) over a 220,000-message log: about 600,000 messages/s,
about 13 µs per window. The 1 ms per window target is met with about 100x headroom.

Honest note: for a model this small most of the C++ gain is avoiding PyTorch. ONNX Runtime's own
Python and C++ APIs are close, because the time is spent inside the runtime's kernels.
