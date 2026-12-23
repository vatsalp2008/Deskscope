// Monocular depth: a depth network run through ONNX Runtime, and a temporal
// stabiliser that stops its output flickering on video.
//
// The network is Depth Anything V2 Small (see models/README.md). It does not
// measure distance. It returns relative inverse depth: larger values are
// nearer, and the values have no unit and no fixed scale, so the same scene
// can come back scaled differently from one frame to the next. Everything
// here treats them as an ordering, normalised per frame or over time.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "deskscope/onnx_model.h"

namespace deskscope {

// The network splits its input into square patches of this many pixels, so
// both sides of its input must be multiples of it.
constexpr int kDepthPatchSize = 14;

// The resolution the network was trained at, used as the long side of the
// input.
constexpr int kDepthLongSide = 518;

// The network input size for frames of a given size: the long side set to
// longSide and the short side scaled to keep the frame's aspect ratio, each
// rounded to the nearest multiple of kDepthPatchSize (and at least one
// patch). 1280x720 gives 518x294; 640x480 gives 518x392.
//
// Throws std::invalid_argument if frame or longSide is not positive.
cv::Size depthInputSize(cv::Size frame, int longSide = kDepthLongSide);

// Relative depth from one image, with Depth Anything V2.
//
// The network input size is fixed when the estimator is built, because a
// network with fixed shapes runs faster on the CPU and is the only kind Core
// ML accepts for this model (see docs/adr/0003-depth-input-and-provider.md).
// Use depthInputSize to pick one that matches the camera's aspect ratio. A
// frame of another aspect ratio still works; it is stretched to fit.
class DepthEstimator {
 public:
  // True when this build includes ONNX Runtime.
  static bool available();

  // Loads the network.
  //
  // inputSize: the network input, both sides positive multiples of
  //            kDepthPatchSize; the default suits 16:9 frames.
  // Throws std::runtime_error if the build has no ONNX Runtime, the file is
  // missing, or ONNX Runtime cannot load it; std::invalid_argument for a bad
  // input size or a network that does not take one image and return one map.
  explicit DepthEstimator(const std::string& modelPath,
                          cv::Size inputSize = cv::Size(kDepthLongSide, 294),
                          const OnnxOptions& options = {});
  ~DepthEstimator();
  DepthEstimator(DepthEstimator&&) noexcept;
  DepthEstimator& operator=(DepthEstimator&&) noexcept;
  DepthEstimator(const DepthEstimator&) = delete;
  DepthEstimator& operator=(const DepthEstimator&) = delete;

  // Relative inverse depth for one frame.
  //
  // frame: 8-bit BGR or grey, any size.
  // Returns CV_32FC1 at the frame's size, larger where nearer, in the
  // network's own units (not normalised; see normaliseDepth and
  // DepthStabiliser). The network's output is resized back up bilinearly.
  // Throws std::invalid_argument for a bad frame and std::runtime_error if
  // ONNX Runtime fails.
  cv::Mat estimate(const cv::Mat& frame) const;

  cv::Size inputSize() const;

  // The provider actually in use, which is Cpu if Core ML was asked for but
  // could not be used.
  ExecutionProvider provider() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Maps one inverse-depth map onto 8 bits from its own range: the nearest
// value becomes 255 and the farthest 0, the convention of the depth effects
// in imgproc.h. A map with no range at all becomes 0 everywhere.
//
// Normalising each frame on its own is what makes depth flicker on video:
// the extremes are single noisy pixels, and any wobble in them rescales the
// whole map. For video, use DepthStabiliser.
//
// inverseDepth: CV_32FC1. Returns CV_8UC1 of the same size.
cv::Mat normaliseDepth(const cv::Mat& inverseDepth);

// Steadies a stream of inverse-depth maps from video, and normalises them to
// 8 bits.
//
// Normalised one frame at a time, depth changes from frame to frame even
// where the scene does not, and much of the change is the whole map shifting
// at once rather than local noise: the extremes that set the bounds are
// single noisy pixels, and any wobble in them rescales everything else. Two
// causes, two stages:
//
//   1. Smoothed bounds. The minimum and maximum used to normalise are carried
//      across frames as exponential moving averages, so a noisy extreme, or
//      an object entering the frame, moves the scale a little at a time
//      instead of all at once.
//
//   2. Adaptive per-pixel smoothing. Each pixel is blended with its previous
//      smoothed value, with a weight set by how much it changed. Pixels that
//      barely change are smoothed hard; pixels that change a lot, which is
//      real motion, follow the new value almost at once. A single fixed
//      weight would either leave still regions flickering or smear a moving
//      hand across frames.
//
// What the defaults do, as deskscope-bench measures it on the recorded AR
// clips at the default input size (518x294). The clips are handheld, so no
// stretch of them is truly still. On the stillest 20 frames, where the
// picture itself changes by about one grey level a frame, the depth map
// changes by 2.5 grey levels a frame normalised frame by frame, 2.0 with the
// smoothed bounds alone, and 0.7 through the whole stabiliser: most of the
// gain is the second stage. The cost is lag on real motion: on a typical
// stretch of the same clip the stabilised map keeps 59% of the frame-to-frame
// change, and on the fastest 83%. motionFraction trades the two: lower keeps
// more motion and removes less flicker, higher the reverse.
class DepthStabiliser {
 public:
  // boundsAlpha:    how fast the normalisation bounds follow the current
  //                 frame, in (0, 1]. Small is steadier but slower to adapt
  //                 to a new depth range.
  // alphaStatic:    blend weight for the new value where a pixel has not
  //                 changed, in (0, 1]. Small means heavy smoothing.
  // alphaMoving:    blend weight where a pixel has changed by motionFraction
  //                 of the depth range or more, in [alphaStatic, 1]. Near 1
  //                 means follow real motion without lag.
  // motionFraction: the change, as a fraction of the current depth range,
  //                 treated as full motion; above 0. A fraction rather than
  //                 network units, so the setting does not depend on the
  //                 network's scale, which shifts with input size.
  // Throws std::invalid_argument for a value out of range.
  explicit DepthStabiliser(float boundsAlpha = 0.01f, float alphaStatic = 0.01f,
                           float alphaMoving = 0.98f, float motionFraction = 0.07f);

  // Stabilises and normalises the next frame.
  //
  // inverseDepth: CV_32FC1, as DepthEstimator::estimate returns. If its size
  //               differs from the previous frame's, the per-pixel history
  //               starts again; the bounds carry on.
  // Returns CV_8UC1, nearest bright.
  // Throws std::invalid_argument for an empty or wrongly typed map.
  cv::Mat process(const cv::Mat& inverseDepth);

  // Forgets all history, so the next frame is treated as the first.
  void reset();

  // Whether a frame has been processed since construction or reset.
  bool primed() const { return primed_; }

  // The smoothed map from the last process call, in network units, before
  // the 8-bit conversion. For measuring stability without rounding to whole
  // grey levels, which is the same order as the noise being measured. Empty
  // until a frame has been processed.
  const cv::Mat& smoothed() const { return smoothed_; }

  // The current smoothed normalisation bounds, in network units.
  float boundsMin() const { return boundsMin_; }
  float boundsMax() const { return boundsMax_; }

 private:
  float boundsAlpha_;
  float alphaStatic_;
  float alphaMoving_;
  float motionFraction_;

  bool primed_ = false;
  long framesSeen_ = 0;
  float boundsMin_ = 0.0f;
  float boundsMax_ = 1.0f;
  cv::Mat smoothed_;
};

// How much a sequence of depth maps changes from frame to frame. On a
// motionless scene every change is flicker, so lower is better.
struct Flicker {
  // Mean absolute change per pixel between consecutive frames, averaged over
  // the frame pairs: all change, local noise included.
  double meanChange = 0.0;
  // The absolute value of the mean signed change, averaged over the frame
  // pairs: the part that moves the whole map at once, which is what unsteady
  // normalisation bounds cause.
  double drift = 0.0;
};

// Measures the flicker of consecutive depth maps.
//
// frames: at least two maps, all CV_8UC1 or all CV_32FC1, all the same size.
// Throws std::invalid_argument otherwise.
Flicker measureFlicker(const std::vector<cv::Mat>& frames);

}  // namespace deskscope
