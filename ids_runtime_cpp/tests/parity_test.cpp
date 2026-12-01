// ids_parity_test: checks that the C++ feature pipeline and ONNX scoring reproduce the
// Python reference outputs written by `python -m ids_model.golden`.
//
// Usage: ids_parity_test <ids_cnn.onnx> <golden_dir>
//   golden_dir/golden_log.csv       raw messages
//   golden_dir/golden_features.csv  one row of kFeatures floats per message
//   golden_dir/golden_scores.csv    "end_index,score" per emitted window

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "ids/detector.hpp"
#include "ids/features.hpp"

namespace {

constexpr float kFeatureTol = 1e-5f;
constexpr float kScoreTol = 1e-4f;

std::vector<float> parse_floats(const std::string& line) {
  std::vector<float> out;
  std::stringstream ss(line);
  std::string tok;
  while (std::getline(ss, tok, ',')) out.push_back(std::stof(tok));
  return out;
}

int fail(const std::string& msg) {
  std::cerr << "FAIL: " << msg << "\n";
  return 1;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: ids_parity_test <ids_cnn.onnx> <golden_dir>\n";
    return 2;
  }
  const std::string model = argv[1];
  const std::string dir = argv[2];

  std::ifstream log(dir + "/golden_log.csv");
  std::ifstream feats_in(dir + "/golden_features.csv");
  std::ifstream scores_in(dir + "/golden_scores.csv");
  if (!log || !feats_in || !scores_in) return fail("missing golden files in " + dir);

  ids::Detector detector(model);
  ids::FeatureExtractor fx;
  ids::WindowStream ws;
  ids::WindowBuffer buf{};

  std::size_t msg_index = 0, n_windows = 0;
  float max_feat_diff = 0.0f, max_score_diff = 0.0f;
  std::string line;

  while (std::getline(log, line)) {
    auto msg = ids::parse_hcrl_line(line);
    if (!msg) continue;  // golden log has no blank lines; skip anything unparseable

    std::string feat_line;
    if (!std::getline(feats_in, feat_line)) return fail("golden_features.csv is shorter than the log");
    const auto expected = parse_floats(feat_line);
    if (expected.size() != static_cast<std::size_t>(ids::kFeatures)) {
      return fail("golden feature row " + std::to_string(msg_index) + " has wrong width");
    }

    const ids::FeatureRow row = fx.push(*msg);
    for (int k = 0; k < ids::kFeatures; ++k) {
      const float d = std::fabs(row[k] - expected[k]);
      max_feat_diff = std::max(max_feat_diff, d);
      if (d > kFeatureTol) {
        return fail("feature mismatch at message " + std::to_string(msg_index) + ", column " +
                    std::to_string(k) + ": c++=" + std::to_string(row[k]) +
                    " python=" + std::to_string(expected[k]));
      }
    }

    if (ws.push(row, buf)) {
      std::string score_line;
      if (!std::getline(scores_in, score_line)) return fail("golden_scores.csv has too few windows");
      const auto comma = score_line.find(',');
      const auto end_index = std::stoul(score_line.substr(0, comma));
      const float expected_score = std::stof(score_line.substr(comma + 1));

      if (end_index != msg_index) {
        return fail("window end index " + std::to_string(msg_index) + " != golden " +
                    std::to_string(end_index));
      }
      const float score = detector.score(buf.data());
      const float d = std::fabs(score - expected_score);
      max_score_diff = std::max(max_score_diff, d);
      if (d > kScoreTol) {
        return fail("score mismatch at window ending " + std::to_string(msg_index) +
                    ": c++=" + std::to_string(score) + " python=" + std::to_string(expected_score));
      }
      ++n_windows;
    }
    ++msg_index;
  }

  std::string leftover;
  if (std::getline(scores_in, leftover) && !leftover.empty()) {
    return fail("golden_scores.csv has more windows than the runtime emitted");
  }

  std::printf("PASS: %zu messages, %zu windows; max |feature diff|=%.3g, max |score diff|=%.3g\n",
              msg_index, n_windows, max_feat_diff, max_score_diff);
  return 0;
}
