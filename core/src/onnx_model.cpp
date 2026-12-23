#include "deskscope/onnx_model.h"

#include <stdexcept>
#include <utility>

#include <opencv2/imgproc.hpp>

#include "checks.h"
#include "onnx_session.h"

namespace deskscope {

using detail::require;

const char* executionProviderName(ExecutionProvider provider) {
  return provider == ExecutionProvider::CoreMl ? "Core ML" : "CPU";
}

cv::Mat imageToTensor(const cv::Mat& image, const ImagePreprocessing& preprocessing) {
  const char* where = "imageToTensor";
  detail::requireGreyOrBgr8(image, where);
  const cv::Size size = preprocessing.size;
  require(size.width > 0 && size.height > 0, where, "size must be positive");
  for (int c = 0; c < 3; c++) {
    require(preprocessing.stddev[c] > 0.0f, where, "standard deviations must be positive");
  }

  cv::Mat resized = image;
  if (image.size() != size) {
    const bool shrinks = size.width <= image.cols && size.height <= image.rows;
    cv::resize(image, resized, size, 0, 0, shrinks ? cv::INTER_AREA : cv::INTER_LINEAR);
  }

  const int dims[4] = {1, 3, size.height, size.width};
  cv::Mat tensor(4, dims, CV_32F);
  const std::size_t plane = static_cast<std::size_t>(size.area());
  float* const red = tensor.ptr<float>();
  float* const green = red + plane;
  float* const blue = green + plane;
  const cv::Vec3f mean = preprocessing.mean, stddev = preprocessing.stddev;

  // Written as (v / 255 - mean) / stddev rather than folded into one multiply
  // and add, because that is how the Python side computes it, and in this
  // order the two agree to the last bit.
  auto value = [](uchar v, float m, float s) { return (static_cast<float>(v) / 255.0f - m) / s; };

  std::size_t i = 0;
  for (int y = 0; y < size.height; y++) {
    const uchar* row = resized.ptr<uchar>(y);
    for (int x = 0; x < size.width; x++, i++) {
      if (resized.channels() == 3) {
        const uchar* bgr = row + 3 * x;
        red[i] = value(bgr[2], mean[0], stddev[0]);
        green[i] = value(bgr[1], mean[1], stddev[1]);
        blue[i] = value(bgr[0], mean[2], stddev[2]);
      } else {
        red[i] = value(row[x], mean[0], stddev[0]);
        green[i] = value(row[x], mean[1], stddev[1]);
        blue[i] = value(row[x], mean[2], stddev[2]);
      }
    }
  }
  return tensor;
}

#if DESKSCOPE_HAVE_ONNX

bool executionProviderAvailable(ExecutionProvider provider) {
  if (provider == ExecutionProvider::Cpu) return true;
  const auto providers = Ort::GetAvailableProviders();
  for (const auto& p : providers) {
    if (p == "CoreMLExecutionProvider") return true;
  }
  return false;
}

struct OnnxImageModel::Impl {
  detail::OnnxSession net;
  ImagePreprocessing preprocessing;
  std::size_t outputSize = 0;
};

bool OnnxImageModel::available() { return true; }

OnnxImageModel::OnnxImageModel(const std::string& modelPath,
                               const ImagePreprocessing& preprocessing,
                               const OnnxOptions& options)
    : impl_(std::make_unique<Impl>()) {
  impl_->preprocessing = preprocessing;
  impl_->net = detail::openImageSession(modelPath, preprocessing.size, options, "OnnxImageModel");

  // The declared output size, with an open batch dimension counted as the
  // single image it will hold.
  const auto& shape = impl_->net.outputShape;
  std::size_t count = 1;
  for (std::size_t i = 0; i < shape.size(); i++) {
    if (shape[i] >= 0) {
      count *= static_cast<std::size_t>(shape[i]);
    } else if (i != 0) {
      count = 0;
      break;
    }
  }
  impl_->outputSize = count;
}

std::vector<float> OnnxImageModel::run(const cv::Mat& image) const {
  cv::Mat tensor = imageToTensor(image, impl_->preprocessing);
  const Ort::Value output = detail::runImageSession(impl_->net, tensor, "OnnxImageModel::run");
  const float* data = output.GetTensorData<float>();
  return std::vector<float>(data, data + output.GetTensorTypeAndShapeInfo().GetElementCount());
}

ExecutionProvider OnnxImageModel::provider() const { return impl_->net.provider; }

#else  // no ONNX Runtime: the type exists, but cannot be built

bool executionProviderAvailable(ExecutionProvider) { return false; }

struct OnnxImageModel::Impl {
  ImagePreprocessing preprocessing;
  std::size_t outputSize = 0;
};

bool OnnxImageModel::available() { return false; }

OnnxImageModel::OnnxImageModel(const std::string&, const ImagePreprocessing&, const OnnxOptions&) {
  throw std::runtime_error(
      "deskscope::OnnxImageModel: built without ONNX Runtime, so networks cannot run");
}

std::vector<float> OnnxImageModel::run(const cv::Mat&) const {
  throw std::runtime_error("deskscope::OnnxImageModel::run: built without ONNX Runtime");
}

ExecutionProvider OnnxImageModel::provider() const { return ExecutionProvider::Cpu; }

#endif

OnnxImageModel::~OnnxImageModel() = default;
OnnxImageModel::OnnxImageModel(OnnxImageModel&&) noexcept = default;
OnnxImageModel& OnnxImageModel::operator=(OnnxImageModel&&) noexcept = default;

const ImagePreprocessing& OnnxImageModel::preprocessing() const { return impl_->preprocessing; }

std::size_t OnnxImageModel::outputSize() const { return impl_->outputSize; }

}  // namespace deskscope
