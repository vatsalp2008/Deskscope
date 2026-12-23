// Style effects for the live view: the frame restyled before the detections
// are drawn on it, so the boxes and names stay as readable as ever.
//
// Only the picture changes. The pipeline segments and recognises the
// original frame, so an effect never changes what an object is called.
//
// The depth effects need the depth network, which costs far more than
// anything else on screen (see docs/adr/0003-depth-input-and-provider.md), so
// it runs only while a depth effect is on, and is loaded the first time one
// is chosen, when the frame size it must be built for is known.
#pragma once

#include <chrono>
#include <memory>
#include <optional>
#include <string>

#include <opencv2/core.hpp>

#include "deskscope/depth.h"
#include "deskscope/pipeline.h"

namespace app {

enum class Effect { None, Sepia, Cartoon, Quantise, ColourPop, DepthFog, DepthEdges };

// For the status bar: "none", "sepia", "cartoon", "quantise", "colour pop",
// "depth fog", "depth edges".
const char* effectName(Effect effect);

// The effect with a command-line name: none, sepia, cartoon, quantise,
// colour-pop, fog or edges; nothing for any other.
std::optional<Effect> parseEffect(const std::string& name);

bool needsDepth(Effect effect);

// Where the depth network is, for the depth effects.
struct EffectOptions {
  std::string depthModel;  // empty: the depth effects are unavailable
  bool coreMl = false;     // run it on Core ML rather than the CPU
  std::string coreMlCacheDir;
};

class Effects {
 public:
  explicit Effects(EffectOptions options = {});
  ~Effects();
  Effects(const Effects&) = delete;
  Effects& operator=(const Effects&) = delete;

  // Chooses the effect for the next frames. A depth effect without a depth
  // model is refused. Returns what to tell the user.
  std::string select(Effect effect);

  // Keys 0 (off) and 1 to 6 (sepia, cartoon, quantise, colour pop, depth
  // fog, depth edges). Returns what to tell the user, or nothing if the key
  // is not one of these.
  std::optional<std::string> handleKey(int key);

  Effect current() const { return effect_; }

  // The frame with the current effect applied, or the frame itself when
  // none is. Colour pop keeps the hue of the object under the camera, from
  // result's primary detection.
  //
  // If the depth network cannot be loaded, the effect is switched off and
  // the reason is kept for takeMessage.
  cv::Mat apply(const cv::Mat& frame, const deskscope::FrameResult& result);

  // A message from apply, once; empty if there is none.
  std::string takeMessage();

  // How long the depth network took on the last frame, in milliseconds; 0
  // when depth is not running.
  double depthMs() const { return depthMs_; }

  // The status bar's description: "cartoon", "depth fog, depth 38 ms".
  std::string describe() const;

 private:
  bool loadDepth(cv::Size frameSize);
  cv::Mat depthMap(const cv::Mat& frame);
  int popHue(const cv::Mat& frame, const deskscope::FrameResult& result);

  EffectOptions options_;
  Effect effect_ = Effect::None;
  std::unique_ptr<deskscope::DepthEstimator> depth_;
  deskscope::DepthStabiliser stabiliser_;
  double depthMs_ = 0.0;
  int hue_ = 0;  // colour pop: the last hue found on an object; red until then
  std::string message_;
};

}  // namespace app
