#include "source.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>

#include "deskscope/dataset.h"

namespace app {

namespace {

bool isNumber(const std::string& s) {
  return !s.empty() && s.find_first_not_of("0123456789") == std::string::npos;
}

int intervalFor(double fps) { return fps > 0.0 ? static_cast<int>(std::lround(1000.0 / fps)) : 0; }

}  // namespace

FrameSource FrameSource::open(const std::string& arg, double replayFps) {
  FrameSource s;

  if (isNumber(arg)) {
    s.kind_ = Kind::Camera;
    s.capture_ = std::make_unique<cv::VideoCapture>(std::stoi(arg));
    if (!s.capture_->isOpened()) throw std::runtime_error("cannot open camera " + arg);
    // 640x480 on purpose. Every stage is a hand-written sweep over the
    // pixels, so a 1080p frame costs seven times as much for no extra shape
    // information, and the minimum object area is set for this size.
    s.capture_->set(cv::CAP_PROP_FRAME_WIDTH, 640);
    s.capture_->set(cv::CAP_PROP_FRAME_HEIGHT, 480);
    s.description_ = "camera " + arg;
    return s;
  }

  std::error_code ec;
  if (std::filesystem::is_directory(arg, ec)) {
    s.kind_ = Kind::Folder;
    s.files_ = deskscope::listImages(arg);
    if (s.files_.empty()) throw std::runtime_error("no images in " + arg);
    s.intervalMs_ = intervalFor(replayFps);
    s.description_ = "replay " + arg;
    return s;
  }

  s.still_ = cv::imread(arg, cv::IMREAD_COLOR);
  if (!s.still_.empty()) {
    s.kind_ = Kind::Still;
    s.description_ = "image " + arg;
    return s;
  }

  s.capture_ = std::make_unique<cv::VideoCapture>(arg);
  if (!s.capture_->isOpened()) {
    throw std::runtime_error("cannot open " + arg + " as a camera, folder, image or video");
  }
  s.kind_ = Kind::Video;
  s.intervalMs_ = intervalFor(s.capture_->get(cv::CAP_PROP_FPS));
  s.description_ = "video " + arg;
  return s;
}

bool FrameSource::read(cv::Mat& frame) {
  switch (kind_) {
    case Kind::Still:
      frame = still_.clone();
      return true;

    case Kind::Folder:
      // an unreadable file is skipped rather than ending the replay
      while (next_ < files_.size()) {
        const std::string& path = files_[next_++];
        frame = cv::imread(path, cv::IMREAD_COLOR);
        if (!frame.empty()) return true;
        std::cerr << "Skipping " << path << ": not an image OpenCV can read\n";
      }
      return false;

    case Kind::Camera:
    case Kind::Video:
      break;
  }
  return capture_ && capture_->read(frame) && !frame.empty();
}

}  // namespace app
