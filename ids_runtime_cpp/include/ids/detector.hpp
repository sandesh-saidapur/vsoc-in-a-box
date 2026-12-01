// ONNX Runtime wrapper around the exported IDS CNN (ids_model/cnn.py -> models/ids_cnn.onnx).
#pragma once

#include <onnxruntime_cxx_api.h>

#include <cstdint>
#include <string>

#include "ids/features.hpp"

namespace ids {

class Detector {
 public:
  explicit Detector(const std::string& model_path, int intra_op_threads = 1);

  // `window` must point to kWindow * kFeatures floats (row-major, one message per row).
  // Returns the attack probability in [0, 1].
  float score(const float* window);

 private:
  Ort::Env env_;
  Ort::Session session_;
  Ort::MemoryInfo memory_info_;
  std::array<int64_t, 3> shape_{1, kWindow, kFeatures};
};

}  // namespace ids
