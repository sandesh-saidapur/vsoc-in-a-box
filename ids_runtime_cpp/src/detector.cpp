#include "ids/detector.hpp"

namespace ids {
namespace {

Ort::Session make_session(Ort::Env& env, const std::string& path, int threads) {
  Ort::SessionOptions opts;
  opts.SetIntraOpNumThreads(threads);
  opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  return Ort::Session(env, path.c_str(), opts);
}

}  // namespace

Detector::Detector(const std::string& model_path, int intra_op_threads)
    : env_(ORT_LOGGING_LEVEL_WARNING, "ids_runtime"),
      session_(make_session(env_, model_path, intra_op_threads)),
      memory_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {}

float Detector::score(const float* window) {
  // ONNX Runtime does not write to input buffers; the const_cast is only for the tensor API.
  Ort::Value input = Ort::Value::CreateTensor<float>(
      memory_info_, const_cast<float*>(window), static_cast<size_t>(kWindow * kFeatures),
      shape_.data(), shape_.size());

  const char* input_names[] = {"window"};
  const char* output_names[] = {"attack_probability"};
  auto outputs = session_.Run(Ort::RunOptions{nullptr}, input_names, &input, 1, output_names, 1);
  return outputs.front().GetTensorData<float>()[0];
}

}  // namespace ids
