// The temporal depth stabiliser and the flicker measurement. No network
// here, so all of it builds and is tested without ONNX Runtime.

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>

#include <opencv2/imgproc.hpp>

#include "checks.h"
#include "deskscope/depth.h"

namespace deskscope {

using detail::require;

DepthStabiliser::DepthStabiliser(float boundsAlpha, float alphaStatic, float alphaMoving,
                                 float motionFraction)
    : boundsAlpha_(boundsAlpha),
      alphaStatic_(alphaStatic),
      alphaMoving_(alphaMoving),
      motionFraction_(motionFraction) {
  const char* where = "DepthStabiliser";
  require(boundsAlpha > 0.0f && boundsAlpha <= 1.0f, where, "boundsAlpha must be in (0, 1]");
  require(alphaStatic > 0.0f && alphaStatic <= 1.0f, where, "alphaStatic must be in (0, 1]");
  require(alphaMoving >= alphaStatic && alphaMoving <= 1.0f, where,
          "alphaMoving must be in [alphaStatic, 1]");
  require(motionFraction > 0.0f, where, "motionFraction must be positive");
}

void DepthStabiliser::reset() {
  primed_ = false;
  framesSeen_ = 0;
  boundsMin_ = 0.0f;
  boundsMax_ = 1.0f;
  smoothed_.release();
}

cv::Mat DepthStabiliser::process(const cv::Mat& inverseDepth) {
  detail::requireType(inverseDepth, CV_32FC1, "DepthStabiliser::process", "inverseDepth");

  // Stage 1: smoothed normalisation bounds.
  double frameMin = 0.0, frameMax = 0.0;
  cv::minMaxLoc(inverseDepth, &frameMin, &frameMax);
  if (!primed_) {
    // nothing to average against yet, so take this frame's bounds outright
    boundsMin_ = static_cast<float>(frameMin);
    boundsMax_ = static_cast<float>(frameMax);
  } else {
    // The rate starts at 1/n and decays to boundsAlpha, rather than being
    // boundsAlpha from the start. With a fixed rate the bounds inherit
    // whatever the first frame happened to contain and crawl away from it
    // over the rate's time constant: on a recorded clip whose first frame
    // was an outlier, about 250 frames of visibly wrong normalisation.
    // Starting at 1/n makes the early frames a plain running average, which
    // settles at once, and the exponential rate takes over once 1/n falls
    // below it.
    const float warm = 1.0f / static_cast<float>(framesSeen_ + 1);
    const float a = warm > boundsAlpha_ ? warm : boundsAlpha_;
    boundsMin_ += a * (static_cast<float>(frameMin) - boundsMin_);
    boundsMax_ += a * (static_cast<float>(frameMax) - boundsMax_);
  }
  framesSeen_++;

  // guards a flat map against division by zero
  const float range = std::max(boundsMax_ - boundsMin_, 1e-6f);

  // Stage 2: adaptive per-pixel smoothing.
  if (!primed_ || smoothed_.size() != inverseDepth.size()) {
    // first frame, or the frame size changed: nothing to blend with
    smoothed_ = inverseDepth.clone();
  } else {
    // A change of this much counts as full motion. Tied to the depth range
    // rather than fixed in network units, whose scale shifts with the input
    // size: the stabiliser was first tuned at 0.25 units on inputs 160
    // pixels across, where the range was about 3.7, and at 518x294 the same
    // kind of scene spans about 9. The default, 7%, carries that tuning over.
    const float motion = motionFraction_ * range;
    for (int y = 0; y < inverseDepth.rows; y++) {
      const float* in = inverseDepth.ptr<float>(y);
      float* s = smoothed_.ptr<float>(y);
      for (int x = 0; x < inverseDepth.cols; x++) {
        const float w = std::min(std::fabs(in[x] - s[x]) / motion, 1.0f);
        const float alpha = alphaStatic_ + w * (alphaMoving_ - alphaStatic_);
        // Blending into the previous smoothed value, not the previous raw
        // one, lets the smoothing compound across frames instead of being
        // rebuilt from noise each time.
        s[x] = alpha * in[x] + (1.0f - alpha) * s[x];
      }
    }
  }
  primed_ = true;

  // To 8 bits on the smoothed bounds; values beyond them clamp.
  cv::Mat out;
  smoothed_.convertTo(out, CV_8U, 255.0 / range, -boundsMin_ * 255.0 / range);
  return out;
}

Flicker measureFlicker(const std::vector<cv::Mat>& frames) {
  const char* where = "measureFlicker";
  require(frames.size() >= 2, where, "needs at least two frames");
  const cv::Mat& first = frames.front();
  require(!first.empty() && (first.type() == CV_8UC1 || first.type() == CV_32FC1), where,
          "frames must be 8UC1 or 32FC1");
  for (const cv::Mat& f : frames) {
    require(f.type() == first.type() && f.size() == first.size(), where,
            "frames must all have the same size and type");
  }

  Flicker result;
  cv::Mat previous, current, diff;
  first.convertTo(previous, CV_32F);
  for (std::size_t i = 1; i < frames.size(); i++) {
    frames[i].convertTo(current, CV_32F);
    cv::subtract(current, previous, diff);
    result.drift += std::fabs(cv::mean(diff)[0]);
    result.meanChange += cv::mean(cv::abs(diff))[0];
    std::swap(previous, current);
  }
  const double pairs = static_cast<double>(frames.size() - 1);
  result.meanChange /= pairs;
  result.drift /= pairs;
  return result;
}

}  // namespace deskscope
