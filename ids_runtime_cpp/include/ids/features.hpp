// CAN message parsing and feature extraction. Must match ids_model/features.py exactly
// (sequence_features / make_sequences); the parity test enforces this.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>

namespace ids {

constexpr int kWindow = 32;   // messages per CNN input
constexpr int kStep = 8;      // a window is emitted every kStep messages
constexpr int kFeatures = 12; // can_id, dlc, d0..d7, dt_global_ms, dt_same_id_ms
constexpr double kMaxCanId = 2047.0;

struct CanMessage {
  double timestamp = 0.0;
  uint32_t can_id = 0;
  int dlc = 0;
  std::array<uint8_t, 8> data{};
  int label = 0;  // 1 = injected (only present in labelled HCRL files)
};

using FeatureRow = std::array<float, kFeatures>;
using WindowBuffer = std::array<float, kWindow * kFeatures>;

// Parses one HCRL CSV line: timestamp, hex CAN ID, DLC, 8 hex bytes, optional flag.
// Returns nullopt for blank or malformed lines.
std::optional<CanMessage> parse_hcrl_line(const std::string& line);

// Stateful: computes per-message features from a time-ordered stream.
class FeatureExtractor {
 public:
  FeatureRow push(const CanMessage& msg);

 private:
  bool has_prev_ = false;
  double prev_ts_ = 0.0;
  std::unordered_map<uint32_t, double> last_ts_by_id_;
};

// Collects feature rows and reports when a window is due, matching make_sequences:
// window k covers messages [k*kStep, k*kStep + kWindow).
class WindowStream {
 public:
  // Returns true when a window ends at the message just pushed; fills `out` in time order.
  bool push(const FeatureRow& row, WindowBuffer& out);
  std::size_t messages_seen() const { return count_; }

 private:
  std::array<FeatureRow, kWindow> ring_{};
  std::size_t count_ = 0;
};

}  // namespace ids
