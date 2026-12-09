#include "ids/features.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

namespace ids {
namespace {

std::string trim(const std::string& s) {
  const auto begin = s.find_first_not_of(" \t\r\n");
  if (begin == std::string::npos) return "";
  const auto end = s.find_last_not_of(" \t\r\n");
  return s.substr(begin, end - begin + 1);
}

std::vector<std::string> split_csv(const std::string& line) {
  std::vector<std::string> fields;
  std::string field;
  for (char c : line) {
    if (c == ',') {
      fields.push_back(field);
      field.clear();
    } else {
      field.push_back(c);
    }
  }
  fields.push_back(field);
  return fields;
}

// Empty field -> 0, mirroring the Python loader.
long parse_hex(const std::string& s) {
  const std::string t = trim(s);
  return t.empty() ? 0 : std::strtol(t.c_str(), nullptr, 16);
}

long parse_int(const std::string& s) {
  const std::string t = trim(s);
  return t.empty() ? 0 : std::strtol(t.c_str(), nullptr, 10);
}

}  // namespace

std::optional<CanMessage> parse_hcrl_line(const std::string& line) {
  const std::string body = trim(line);
  if (body.empty()) return std::nullopt;

  // Layout: timestamp, hex id, dlc, dlc data bytes, flag ('R' normal / 'T' injected).
  const auto fields = split_csv(body);
  if (fields.size() < 4) return std::nullopt;

  CanMessage msg;
  const std::string ts = trim(fields[0]);
  char* end = nullptr;
  msg.timestamp = std::strtod(ts.c_str(), &end);
  if (ts.empty() || end == ts.c_str()) return std::nullopt;

  msg.can_id = static_cast<uint32_t>(parse_hex(fields[1]));
  msg.dlc = static_cast<int>(parse_int(fields[2]));
  if (msg.dlc < 0 || msg.dlc > 8) return std::nullopt;

  // The flag is always the last field; data bytes occupy fields[3 .. 3+dlc).
  if (fields.size() < static_cast<std::size_t>(3 + msg.dlc + 1)) return std::nullopt;
  for (int i = 0; i < msg.dlc; ++i) {
    msg.data[i] = static_cast<uint8_t>(parse_hex(fields[3 + i]) & 0xFF);
  }
  std::string flag = trim(fields.back());
  std::transform(flag.begin(), flag.end(), flag.begin(),
                 [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
  msg.label = (flag == "T") ? 1 : 0;
  return msg;
}

FeatureRow FeatureExtractor::push(const CanMessage& msg) {
  const double dt_global = has_prev_ ? msg.timestamp - prev_ts_ : 0.0;

  double dt_same_id = 0.0;
  auto it = last_ts_by_id_.find(msg.can_id);
  if (it != last_ts_by_id_.end()) dt_same_id = msg.timestamp - it->second;
  last_ts_by_id_[msg.can_id] = msg.timestamp;

  prev_ts_ = msg.timestamp;
  has_prev_ = true;

  FeatureRow row{};
  row[0] = static_cast<float>(msg.can_id / kMaxCanId);
  row[1] = static_cast<float>(msg.dlc / 8.0);
  for (int i = 0; i < 8; ++i) {
    row[2 + i] = static_cast<float>(msg.data[i] / 255.0);
  }
  row[10] = static_cast<float>(std::log1p(dt_global * 1000.0) / 10.0);
  row[11] = static_cast<float>(std::log1p(dt_same_id * 1000.0) / 10.0);
  return row;
}

bool WindowStream::push(const FeatureRow& row, WindowBuffer& out) {
  ring_[count_ % kWindow] = row;
  ++count_;
  if (count_ < static_cast<std::size_t>(kWindow)) return false;
  if ((count_ - kWindow) % kStep != 0) return false;

  for (std::size_t k = 0; k < static_cast<std::size_t>(kWindow); ++k) {
    const FeatureRow& r = ring_[(count_ - kWindow + k) % kWindow];
    std::copy(r.begin(), r.end(), out.begin() + k * kFeatures);
  }
  return true;
}

}  // namespace ids
