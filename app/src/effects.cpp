#include "effects.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <exception>
#include <utility>

#include <opencv2/imgproc.hpp>

#include "deskscope/imgproc.h"

namespace app {

namespace ds = deskscope;

namespace {

// Saturation and value below which a pixel's hue means nothing, as in
// colourSignatureHistogram.
constexpr int kMinSaturation = 60;
constexpr int kMinValue = 50;

}  // namespace

const char* effectName(Effect effect) {
  switch (effect) {
    case Effect::None: return "none";
    case Effect::Sepia: return "sepia";
    case Effect::Cartoon: return "cartoon";
    case Effect::Quantise: return "quantise";
    case Effect::ColourPop: return "colour pop";
    case Effect::DepthFog: return "depth fog";
    case Effect::DepthEdges: return "depth edges";
  }
  return "";
}

std::optional<Effect> parseEffect(const std::string& name) {
  if (name == "none") return Effect::None;
  if (name == "sepia") return Effect::Sepia;
  if (name == "cartoon") return Effect::Cartoon;
  if (name == "quantise") return Effect::Quantise;
  if (name == "colour-pop") return Effect::ColourPop;
  if (name == "fog") return Effect::DepthFog;
  if (name == "edges") return Effect::DepthEdges;
  return std::nullopt;
}

bool needsDepth(Effect effect) { return effect == Effect::DepthFog || effect == Effect::DepthEdges; }

Effects::Effects(EffectOptions options) : options_(std::move(options)) {}

Effects::~Effects() = default;

std::string Effects::select(Effect effect) {
  if (needsDepth(effect) && options_.depthModel.empty()) {
    return std::string("No ") + effectName(effect) + ": start with --depth-model <onnx> for depth";
  }
  if (needsDepth(effect) && !ds::DepthEstimator::available()) {
    return std::string("No ") + effectName(effect) + ": this build has no ONNX Runtime";
  }
  if (needsDepth(effect) && !needsDepth(effect_)) {
    // Depth was off, so the stabiliser's history is out of date.
    stabiliser_.reset();
  }
  effect_ = effect;
  if (!needsDepth(effect_)) depthMs_ = 0.0;
  if (effect_ == Effect::None) return "Effect off";
  std::string text = std::string("Effect: ") + effectName(effect_);
  if (effect_ == Effect::ColourPop) text += ", keeping the colour of the object under the camera";
  if (needsDepth(effect_) && !depth_) text += " (loading the depth network)";
  return text;
}

std::optional<std::string> Effects::handleKey(int key) {
  static const std::array<Effect, 7> kKeys = {Effect::None,      Effect::Sepia,    Effect::Cartoon,
                                              Effect::Quantise,  Effect::ColourPop, Effect::DepthFog,
                                              Effect::DepthEdges};
  if (key < '0' || key > '6') return std::nullopt;
  return select(kKeys[static_cast<std::size_t>(key - '0')]);
}

std::string Effects::takeMessage() {
  std::string m;
  std::swap(m, message_);
  return m;
}

std::string Effects::describe() const {
  if (effect_ == Effect::None) return "";
  std::string text = effectName(effect_);
  if (needsDepth(effect_) && depthMs_ > 0.0) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), ", depth %.0f ms", depthMs_);
    text += buf;
  }
  return text;
}

bool Effects::loadDepth(cv::Size frameSize) {
  if (depth_ && depth_->inputSize() == ds::depthInputSize(frameSize)) return true;
  try {
    ds::OnnxOptions onnx;
    if (options_.coreMl) {
      onnx.provider = ds::ExecutionProvider::CoreMl;
      onnx.coreMlCacheDir = options_.coreMlCacheDir;
    }
    depth_ = std::make_unique<ds::DepthEstimator>(options_.depthModel, ds::depthInputSize(frameSize), onnx);
    stabiliser_.reset();
    message_ = std::string("Depth network loaded, on ") + ds::executionProviderName(depth_->provider());
    return true;
  } catch (const std::exception& e) {
    depth_.reset();
    message_ = std::string("No depth: ") + e.what();
    return false;
  }
}

cv::Mat Effects::depthMap(const cv::Mat& frame) {
  const auto start = std::chrono::steady_clock::now();
  const cv::Mat raw = depth_->estimate(frame);
  depthMs_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  // Normalised on its own, each frame's map would flicker as its extremes
  // wobble; the stabiliser carries the bounds and still pixels over.
  return stabiliser_.process(raw);
}

// The most common hue among the colourful pixels of the object under the
// camera, so colour pop keeps that object's colour and greys the rest. The
// last hue found is kept while no object, a grey one, or one cut off by the
// frame edge is in view: a cut-off region is usually the object joined to a
// hand, whose skin would take over.
int Effects::popHue(const cv::Mat& frame, const ds::FrameResult& result) {
  const ds::Detection* d = result.primaryDetection();
  if (d == nullptr || d->status == ds::DetectionStatus::CutOff || result.regions.labels.empty()) return hue_;
  const cv::Rect box = d->region.box & cv::Rect(0, 0, frame.cols, frame.rows);
  if (box.area() == 0) return hue_;

  cv::Mat hsv;
  cv::cvtColor(frame(box), hsv, cv::COLOR_BGR2HSV);
  const cv::Mat labels = result.regions.labels(box);
  constexpr int kBins = 18;  // 10 of OpenCV's hue units each
  std::array<int, kBins> counts{};
  for (int y = 0; y < hsv.rows; y++) {
    const cv::Vec3b* p = hsv.ptr<cv::Vec3b>(y);
    const int* l = labels.ptr<int>(y);
    for (int x = 0; x < hsv.cols; x++) {
      if (l[x] != d->region.id || p[x][1] < kMinSaturation || p[x][2] < kMinValue) continue;
      counts[static_cast<std::size_t>(std::min(p[x][0] / 10, kBins - 1))]++;
    }
  }
  const auto most = std::max_element(counts.begin(), counts.end());
  // A few dozen pixels: a printed mark, not the object's colour.
  if (*most < 50) return hue_;
  hue_ = static_cast<int>(most - counts.begin()) * 10 + 5;
  return hue_;
}

cv::Mat Effects::apply(const cv::Mat& frame, const ds::FrameResult& result) {
  switch (effect_) {
    case Effect::None:
      return frame;
    case Effect::Sepia:
      return ds::sepia(frame, true);
    case Effect::Cartoon:
      return ds::cartoonise(frame);
    case Effect::Quantise:
      return ds::blurQuantize(frame, 6);
    case Effect::ColourPop:
      return ds::colourPop(frame, popHue(frame, result), 12);
    case Effect::DepthFog:
    case Effect::DepthEdges:
      break;
  }

  if (!loadDepth(frame.size())) {
    effect_ = Effect::None;
    depthMs_ = 0.0;
    return frame;
  }
  const cv::Mat depth = depthMap(frame);
  if (effect_ == Effect::DepthFog) return ds::depthFog(frame, depth, 3.0f);

  // Depth edges: the silhouettes where one surface ends in front of another,
  // drawn over the picture dimmed so they stand out.
  const cv::Mat edges = ds::depthEdgeMask(depth, 12);
  cv::Mat out = frame * 0.55;
  out.setTo(cv::Scalar(255, 255, 80), edges);
  return out;
}

}  // namespace app
