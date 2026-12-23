// Frames from a folder of images, read in name order, or from a video file.
// Shared by the calibration and AR tools.
#pragma once

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/videoio.hpp>

namespace deskscope::tools {

class FrameSource {
 public:
  // Opens a folder of images or a video. Throws std::runtime_error if path is
  // neither, or a folder holds no images.
  explicit FrameSource(const std::string& path) {
    namespace fs = std::filesystem;
    if (fs::is_directory(path)) {
      for (const auto& entry : fs::directory_iterator(path)) {
        if (entry.is_regular_file() && isImage(entry.path())) files_.push_back(entry.path());
      }
      std::sort(files_.begin(), files_.end());
      if (files_.empty()) throw std::runtime_error("no images in " + path);
      return;
    }
    if (!capture_.open(path) || !capture_.isOpened()) {
      throw std::runtime_error("cannot open " + path + " as a folder of images or a video");
    }
  }

  bool isFolder() const { return !files_.empty(); }

  // The next frame, and its file name for a folder. False at the end.
  bool read(cv::Mat& frame, std::string* name = nullptr) {
    if (isFolder()) {
      while (next_ < files_.size()) {
        const std::filesystem::path& p = files_[next_++];
        frame = cv::imread(p.string(), cv::IMREAD_COLOR);
        if (frame.empty()) continue;  // an unreadable file is skipped, not fatal
        if (name) *name = p.filename().string();
        return true;
      }
      return false;
    }
    if (name) *name = std::to_string(index_);
    index_++;
    return capture_.read(frame) && !frame.empty();
  }

  // The video's own frame rate, or 30 when it does not say (and for a folder,
  // which has none).
  double fps() const {
    const double f = isFolder() ? 0.0 : capture_.get(cv::CAP_PROP_FPS);
    return f > 1.0 ? f : 30.0;
  }

  // Frames in the source: exact for a folder, as the container reports it for
  // a video.
  int frameCount() const {
    if (isFolder()) return static_cast<int>(files_.size());
    return static_cast<int>(capture_.get(cv::CAP_PROP_FRAME_COUNT));
  }

 private:
  static bool isImage(const std::filesystem::path& p) {
    std::string ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp" || ext == ".tif" ||
           ext == ".tiff";
  }

  std::vector<std::filesystem::path> files_;
  std::size_t next_ = 0;
  cv::VideoCapture capture_;
  int index_ = 0;
};

}  // namespace deskscope::tools
