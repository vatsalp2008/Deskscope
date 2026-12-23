// What the window shows: the frame with every detection drawn on it,
// optionally the binary or region view in a corner, and under the frame a
// bar with the status and the latest message.
#pragma once

#include <string>

#include <opencv2/core.hpp>

#include "deskscope/segment.h"
#include "session.h"

namespace app {

// The loop's own state, which the session does not know.
struct LoopStatus {
  double fps = 0.0;
  bool paused = false;
  std::string source;
};

// Returns the frame with everything drawn on it and the status bar below,
// so the result is taller than the frame. The palette keeps region colours
// steady from frame to frame, so it lives as long as the window.
cv::Mat renderView(const cv::Mat& frame, const LiveSession& session, const LoopStatus& loop,
                   deskscope::RegionPalette& palette);

}  // namespace app
