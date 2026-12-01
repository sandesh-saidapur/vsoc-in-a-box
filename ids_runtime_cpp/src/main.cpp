// ids_runtime: streams an HCRL-format CAN log through the feature pipeline and the CNN,
// printing an ALERT line for every window whose attack probability reaches the threshold.
//
// Usage: ids_runtime --model models/ids_cnn.onnx --log capture.csv [--threshold 0.5]
// The log must be sorted by timestamp (the Python loader sorts; sort raw logs first).

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

#include "ids/detector.hpp"
#include "ids/features.hpp"

namespace {

void usage() {
  std::cerr << "usage: ids_runtime --log <file.csv> [--model <ids_cnn.onnx>] [--threshold <p>]\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::string model = "models/ids_cnn.onnx";
  std::string log_path;
  float threshold = 0.5f;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--model" && i + 1 < argc) {
      model = argv[++i];
    } else if (arg == "--log" && i + 1 < argc) {
      log_path = argv[++i];
    } else if (arg == "--threshold" && i + 1 < argc) {
      threshold = std::strtof(argv[++i], nullptr);
    } else {
      usage();
      return 2;
    }
  }
  if (log_path.empty()) {
    usage();
    return 2;
  }

  std::ifstream in(log_path);
  if (!in) {
    std::cerr << "cannot open " << log_path << "\n";
    return 1;
  }

  ids::Detector detector(model);
  ids::FeatureExtractor features;
  ids::WindowStream windows;
  ids::WindowBuffer buffer{};

  std::size_t parsed = 0, skipped = 0, n_windows = 0, n_alerts = 0;
  const auto t0 = std::chrono::steady_clock::now();

  std::string line;
  while (std::getline(in, line)) {
    auto msg = ids::parse_hcrl_line(line);
    if (!msg) {
      ++skipped;
      continue;
    }
    ++parsed;
    if (!windows.push(features.push(*msg), buffer)) continue;

    ++n_windows;
    const float p = detector.score(buffer.data());
    if (p >= threshold) {
      ++n_alerts;
      std::printf("ALERT t=%.6f msg=%zu attack_probability=%.4f\n", msg->timestamp,
                  windows.messages_seen() - 1, p);
    }
  }

  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("messages=%zu skipped=%zu windows=%zu alerts=%zu elapsed=%.3fs throughput=%.0f msg/s\n",
              parsed, skipped, n_windows, n_alerts, secs, secs > 0 ? parsed / secs : 0.0);
  return 0;
}
