// ids_bench: latency of the CNN scoring step and of the full per-message pipeline.
//
// Usage: ids_bench --log <file.csv> [--model models/ids_cnn.onnx] [--iterations 2000]
//
// Reports, per window, the time spent in Detector::score (ONNX Runtime), and the
// end-to-end throughput of parse -> features -> windowing -> score over the whole log.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "ids/detector.hpp"
#include "ids/features.hpp"

namespace {

using Clock = std::chrono::steady_clock;

double percentile(const std::vector<double>& sorted, double p) {
  const auto idx = static_cast<std::size_t>(std::ceil(p * sorted.size())) - 1;
  return sorted[std::min(idx, sorted.size() - 1)];
}

void report(const char* name, std::vector<double> us) {
  std::sort(us.begin(), us.end());
  double mean = 0.0;
  for (double v : us) mean += v;
  mean /= static_cast<double>(us.size());
  std::printf("%-28s mean=%8.1fus  p50=%8.1fus  p95=%8.1fus  p99=%8.1fus\n", name, mean,
              percentile(us, 0.50), percentile(us, 0.95), percentile(us, 0.99));
}

}  // namespace

int main(int argc, char** argv) {
  std::string model = "models/ids_cnn.onnx";
  std::string log_path;
  int iterations = 2000;
  const int warmup = 100;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--model" && i + 1 < argc) {
      model = argv[++i];
    } else if (arg == "--log" && i + 1 < argc) {
      log_path = argv[++i];
    } else if (arg == "--iterations" && i + 1 < argc) {
      iterations = std::atoi(argv[++i]);
    } else {
      std::cerr << "usage: ids_bench --log <file.csv> [--model <onnx>] [--iterations N]\n";
      return 2;
    }
  }
  if (log_path.empty()) {
    std::cerr << "usage: ids_bench --log <file.csv> [--model <onnx>] [--iterations N]\n";
    return 2;
  }

  // Pre-compute windows so the per-window timing measures only inference.
  std::ifstream in(log_path);
  if (!in) {
    std::cerr << "cannot open " << log_path << "\n";
    return 1;
  }
  std::vector<ids::WindowBuffer> windows;
  {
    ids::FeatureExtractor fx;
    ids::WindowStream ws;
    ids::WindowBuffer buf{};
    std::string line;
    while (std::getline(in, line)) {
      auto msg = ids::parse_hcrl_line(line);
      if (msg && ws.push(fx.push(*msg), buf)) windows.push_back(buf);
    }
  }
  if (windows.empty()) {
    std::cerr << "log has fewer than " << ids::kWindow << " messages\n";
    return 1;
  }

  ids::Detector detector(model);
  float sink = 0.0f;  // keeps the optimiser from dropping the calls

  for (int i = 0; i < warmup; ++i) sink += detector.score(windows[i % windows.size()].data());

  std::vector<double> score_us;
  score_us.reserve(iterations);
  for (int i = 0; i < iterations; ++i) {
    const auto& w = windows[i % windows.size()];
    const auto t0 = Clock::now();
    sink += detector.score(w.data());
    score_us.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
  }
  report("cnn score (onnxruntime c++)", score_us);

  // Full pipeline over the log: parse, features, windowing and scoring.
  in.clear();
  in.seekg(0);
  ids::FeatureExtractor fx;
  ids::WindowStream ws;
  ids::WindowBuffer buf{};
  std::size_t messages = 0, n_windows = 0;
  const auto t0 = Clock::now();
  std::string line;
  while (std::getline(in, line)) {
    auto msg = ids::parse_hcrl_line(line);
    if (!msg) continue;
    ++messages;
    if (ws.push(fx.push(*msg), buf)) {
      sink += detector.score(buf.data());
      ++n_windows;
    }
  }
  const double secs = std::chrono::duration<double>(Clock::now() - t0).count();
  std::printf("pipeline: %zu messages, %zu windows in %.3fs -> %.0f msg/s, %.1fus per window\n", messages,
              n_windows, secs, messages / secs, n_windows ? secs * 1e6 / n_windows : 0.0);
  if (sink == -1.0f) std::cout << "";  // never true; keeps `sink` alive
  return 0;
}
