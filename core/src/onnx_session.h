// ONNX Runtime plumbing shared by the networks: loading a model with one
// image input, choosing the execution provider, and running it. Private to
// the library, and empty in a build without ONNX Runtime.
#pragma once

#if DESKSCOPE_HAVE_ONNX

#include <cstdint>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>

#include "deskscope/onnx_model.h"

namespace deskscope::detail {

// A loaded network with one image input and one output, and what its file
// declares about them. A dimension the model leaves open is -1.
struct OnnxSession {
  Ort::Session session{nullptr};
  std::string inputName;
  std::string outputName;
  std::vector<std::int64_t> inputShape;
  std::vector<std::int64_t> outputShape;
  ExecutionProvider provider = ExecutionProvider::Cpu;
};

// Loads a network that takes one float NCHW image of the given size and
// returns one float tensor.
//
// Open dimensions of the input are fixed to batch 1, three channels and
// inputSize before the session is built. Fixed shapes let ONNX Runtime plan
// memory once and are faster on the CPU; Core ML needs them to compile the
// network at all.
//
// If Core ML is asked for but is not in this build of ONNX Runtime, or
// cannot take the network, the CPU is used; the result says which.
//
// where: the caller's name, for error messages.
// Throws std::runtime_error for a missing or unloadable file and
// std::invalid_argument for a network of the wrong form.
OnnxSession openImageSession(const std::string& modelPath, cv::Size inputSize,
                             const OnnxOptions& options, const char* where);

// Runs the network on a tensor from imageToTensor and returns its output.
// Throws std::runtime_error if ONNX Runtime fails.
Ort::Value runImageSession(OnnxSession& net, cv::Mat& tensor, const char* where);

}  // namespace deskscope::detail

#endif  // DESKSCOPE_HAVE_ONNX
