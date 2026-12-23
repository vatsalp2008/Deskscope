// Running image networks exported to ONNX: the preprocessing that turns an
// image into a network input, and a runner for networks that map one image to
// one vector, such as an image embedding or a classifier.
//
// The preprocessing here is the contract between the networks trained and
// exported in Python (training/) and this library. training/preprocess.py
// implements the same steps in the same order, and a test runs an exported
// network on both sides and compares the outputs. A network fed differently
// from how it was trained still returns numbers, only worse ones, so a
// mismatch would never show up as an error; the test is what catches it.
//
// ONNX Runtime is optional at build time. Without it these types still exist,
// so code that uses them compiles everywhere, but available() returns false
// and constructing a model throws std::runtime_error.
#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace deskscope {

// Where ONNX Runtime runs a network.
enum class ExecutionProvider {
  // The CPU: portable, and quick to load.
  Cpu,
  // Apple's Core ML, which spreads the work over the CPU, GPU and Neural
  // Engine. Much faster per frame on a Mac, but Core ML converts the network
  // when it is loaded, which can take tens of seconds for a large one; see
  // OnnxOptions::coreMlCacheDir. Where Core ML is not available, Cpu is used
  // instead.
  CoreMl,
};

// "CPU" or "Core ML", for logs.
const char* executionProviderName(ExecutionProvider provider);

// True when this build can run networks on the given provider. Always false
// without ONNX Runtime.
bool executionProviderAvailable(ExecutionProvider provider);

// How ONNX Runtime should run a network.
struct OnnxOptions {
  ExecutionProvider provider = ExecutionProvider::Cpu;

  // Core ML only: a directory where the converted network is kept between
  // runs, so only the first run pays for the conversion. Empty means convert
  // on every load. Each network and input size gets its own subdirectory.
  // The cache is keyed on the model's path, not its contents: after
  // replacing a model file, delete the cache.
  std::string coreMlCacheDir;
};

// How an image becomes a network input.
struct ImagePreprocessing {
  // The network's input size, width by height.
  cv::Size size{224, 224};
  // Per-channel mean and standard deviation, in RGB order, applied to values
  // scaled to [0, 1]. The defaults are ImageNet's, which every network here
  // was pretrained with.
  cv::Vec3f mean{0.485f, 0.456f, 0.406f};
  cv::Vec3f stddev{0.229f, 0.224f, 0.225f};
};

// Turns an image into a 1x3xHxW float tensor (NCHW, batch 1, RGB planes):
//
//   1. resize to preprocessing.size, stretching if the aspect ratio differs;
//   2. reorder BGR to RGB;
//   3. per channel, x = (v / 255 - mean) / stddev, in float, in that order.
//
// The resize averages pixels (INTER_AREA) when the image shrinks in both
// directions, since bilinear sampling would skip most source pixels and
// alias, and is bilinear (INTER_LINEAR) otherwise. An image already at the
// target size is not resized.
//
// image: 8-bit, BGR or grey (grey fills all three planes).
// Returns a continuous 4-dimensional CV_32F cv::Mat of shape {1, 3, H, W}.
// Throws std::invalid_argument for an empty or wrongly typed image, a size
// that is not positive, or a standard deviation that is not positive.
cv::Mat imageToTensor(const cv::Mat& image, const ImagePreprocessing& preprocessing = {});

// An ONNX network with one image input and one output, such as an image
// embedding or a classifier.
//
// The input must be a float NCHW tensor with three channels; its height and
// width may be fixed in the model, in which case they must match the
// preprocessing size, or left open. Batch size is always 1. The output must
// be a float tensor, returned flat.
class OnnxImageModel {
 public:
  // True when this build includes ONNX Runtime.
  static bool available();

  // Loads a network.
  //
  // Throws std::runtime_error if the build has no ONNX Runtime, the file is
  // missing, or ONNX Runtime cannot load it; std::invalid_argument if the
  // network does not have one three-channel float image input and one float
  // output, or its fixed input size differs from preprocessing.size.
  explicit OnnxImageModel(const std::string& modelPath,
                          const ImagePreprocessing& preprocessing = {},
                          const OnnxOptions& options = {});
  ~OnnxImageModel();
  OnnxImageModel(OnnxImageModel&&) noexcept;
  OnnxImageModel& operator=(OnnxImageModel&&) noexcept;
  OnnxImageModel(const OnnxImageModel&) = delete;
  OnnxImageModel& operator=(const OnnxImageModel&) = delete;

  // Runs the network on one image, preprocessed with imageToTensor.
  //
  // image: 8-bit BGR or grey, any size; usually a crop around one object.
  // Returns every value of the output tensor, in order: 512 values for the
  // ResNet18 embedding, one probability per label for the classifier.
  // Throws std::invalid_argument for a bad image and std::runtime_error if
  // ONNX Runtime fails.
  std::vector<float> run(const cv::Mat& image) const;

  const ImagePreprocessing& preprocessing() const;

  // The provider actually in use, which is Cpu if Core ML was asked for but
  // could not be used.
  ExecutionProvider provider() const;

  // The number of values run returns, from the output shape the model
  // declares, or 0 when that shape is not fixed.
  std::size_t outputSize() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace deskscope
