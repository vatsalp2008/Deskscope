#include "deskscope/depth.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include <opencv2/imgproc.hpp>

#include "checks.h"
#include "onnx_session.h"

namespace deskscope {

using detail::require;

cv::Size depthInputSize(cv::Size frame, int longSide) {
  const char* where = "depthInputSize";
  require(frame.width > 0 && frame.height > 0, where, "frame size must be positive");
  require(longSide > 0, where, "longSide must be positive");
  auto patches = [](double pixels) {
    return std::max(1, static_cast<int>(std::lround(pixels / kDepthPatchSize))) * kDepthPatchSize;
  };
  const int longFrame = std::max(frame.width, frame.height);
  const int shortFrame = std::min(frame.width, frame.height);
  const int longInput = patches(longSide);
  const int shortInput = patches(static_cast<double>(longInput) * shortFrame / longFrame);
  return frame.width >= frame.height ? cv::Size(longInput, shortInput)
                                     : cv::Size(shortInput, longInput);
}

cv::Mat normaliseDepth(const cv::Mat& inverseDepth) {
  detail::requireType(inverseDepth, CV_32FC1, "normaliseDepth", "inverseDepth");
  double lo = 0.0, hi = 0.0;
  cv::minMaxLoc(inverseDepth, &lo, &hi);
  cv::Mat out(inverseDepth.size(), CV_8UC1, cv::Scalar(0));
  if (hi - lo <= 0.0) return out;
  // nearest (the largest inverse depth) to 255, farthest to 0
  inverseDepth.convertTo(out, CV_8U, 255.0 / (hi - lo), -lo * 255.0 / (hi - lo));
  return out;
}

#if DESKSCOPE_HAVE_ONNX

namespace {

void requireInputSize(cv::Size size, const char* where) {
  require(size.width > 0 && size.height > 0 && size.width % kDepthPatchSize == 0 &&
              size.height % kDepthPatchSize == 0,
          where,
          "input size must be positive multiples of " + std::to_string(kDepthPatchSize) +
              ", got " + std::to_string(size.width) + "x" + std::to_string(size.height));
}

}  // namespace

struct DepthEstimator::Impl {
  detail::OnnxSession net;
  ImagePreprocessing preprocessing;
};

bool DepthEstimator::available() { return true; }

DepthEstimator::DepthEstimator(const std::string& modelPath, cv::Size inputSize,
                               const OnnxOptions& options)
    : impl_(std::make_unique<Impl>()) {
  const char* where = "DepthEstimator";
  requireInputSize(inputSize, where);
  // Depth Anything V2 was trained on ImageNet-normalised RGB, the defaults
  impl_->preprocessing.size = inputSize;
  impl_->net = detail::openImageSession(modelPath, inputSize, options, where);
  const auto& out = impl_->net.outputShape;
  require(out.size() == 3 || out.size() == 4, where,
          "expected a depth map output of 3 or 4 dimensions, got " + std::to_string(out.size()));
}

cv::Mat DepthEstimator::estimate(const cv::Mat& frame) const {
  const char* where = "DepthEstimator::estimate";
  detail::requireGreyOrBgr8(frame, where, "frame");
  cv::Mat tensor = imageToTensor(frame, impl_->preprocessing);
  Ort::Value output = detail::runImageSession(impl_->net, tensor, where);

  // [1, H, W] or [1, 1, H, W]: the map is the last two dimensions
  const auto shape = output.GetTensorTypeAndShapeInfo().GetShape();
  require(shape.size() >= 2, where, "the network returned no map");
  const int h = static_cast<int>(shape[shape.size() - 2]);
  const int w = static_cast<int>(shape[shape.size() - 1]);
  const cv::Mat map(h, w, CV_32F, output.GetTensorMutableData<float>());

  // the result must own its pixels: `map` points into the network's output,
  // which is freed on return
  cv::Mat depth;
  if (map.size() == frame.size()) {
    depth = map.clone();
  } else {
    cv::resize(map, depth, frame.size(), 0, 0, cv::INTER_LINEAR);
  }
  return depth;
}

cv::Size DepthEstimator::inputSize() const { return impl_->preprocessing.size; }

ExecutionProvider DepthEstimator::provider() const { return impl_->net.provider; }

#else  // no ONNX Runtime: the type exists, but cannot be built

struct DepthEstimator::Impl {};

bool DepthEstimator::available() { return false; }

DepthEstimator::DepthEstimator(const std::string&, cv::Size, const OnnxOptions&) {
  throw std::runtime_error(
      "deskscope::DepthEstimator: built without ONNX Runtime, so depth cannot be estimated");
}

cv::Mat DepthEstimator::estimate(const cv::Mat&) const {
  throw std::runtime_error("deskscope::DepthEstimator::estimate: built without ONNX Runtime");
}

cv::Size DepthEstimator::inputSize() const { return {}; }

ExecutionProvider DepthEstimator::provider() const { return ExecutionProvider::Cpu; }

#endif

DepthEstimator::~DepthEstimator() = default;
DepthEstimator::DepthEstimator(DepthEstimator&&) noexcept = default;
DepthEstimator& DepthEstimator::operator=(DepthEstimator&&) noexcept = default;

}  // namespace deskscope
