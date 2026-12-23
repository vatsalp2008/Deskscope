// Where the app's frames come from: a camera, a video file, one still image,
// or a folder of images replayed in order.
//
// Replaying a folder is how recorded frames go back through the live
// program: the same pipeline, overlay and keys as with the camera, but on
// pictures that can be shown again tomorrow.
#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

namespace app {

class FrameSource {
 public:
  // Opens arg as a camera index, a folder of images, an image or a video, in
  // that order. replayFps paces a folder; a video keeps its own rate.
  // Throws std::runtime_error naming arg if none of them works.
  static FrameSource open(const std::string& arg, double replayFps);

  // The next frame, 8UC3. False at the end of a video or folder. A still
  // image is returned again on every call.
  bool read(cv::Mat& frame);

  // Milliseconds between frames for a recording played at its own pace, or
  // 0 to run as fast as frames arrive.
  int frameInterval() const { return intervalMs_; }

  // True for a still image, which never changes, so the app need not spin.
  bool isStill() const { return kind_ == Kind::Still; }

  const std::string& description() const { return description_; }

 private:
  enum class Kind { Camera, Video, Still, Folder };

  Kind kind_ = Kind::Camera;
  // Owned through a pointer so a source moves cleanly and the device is
  // closed exactly once.
  std::unique_ptr<cv::VideoCapture> capture_;
  cv::Mat still_;
  std::vector<std::string> files_;
  std::size_t next_ = 0;
  int intervalMs_ = 0;
  std::string description_;
};

}  // namespace app
