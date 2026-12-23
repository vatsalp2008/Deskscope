// Input checks shared by the core sources. Private to the library: every
// public function validates its arguments up front and throws
// std::invalid_argument naming itself and what was wrong, so a bad call fails
// at the boundary rather than as a crash deep inside a pixel loop.
#pragma once

#include <stdexcept>
#include <string>

#include <opencv2/core.hpp>

namespace deskscope::detail {

// A readable name for an OpenCV type, such as "8UC3".
inline std::string typeName(int type) {
  static const char* const depths[] = {"8U", "8S", "16U", "16S", "32S", "32F", "64F", "16F"};
  const int depth = CV_MAT_DEPTH(type);
  const std::string d = (depth >= 0 && depth < 8) ? depths[depth] : "?";
  return d + "C" + std::to_string(CV_MAT_CN(type));
}

// Throws std::invalid_argument with "deskscope::<where>: <what>" unless ok.
inline void require(bool ok, const char* where, const std::string& what) {
  if (!ok) {
    throw std::invalid_argument(std::string("deskscope::") + where + ": " + what);
  }
}

// Requires a non-empty image of exactly the given type.
inline void requireType(const cv::Mat& img, int type, const char* where, const char* name = "image") {
  require(!img.empty(), where, std::string(name) + " is empty");
  require(img.type() == type, where,
          std::string(name) + " must be " + typeName(type) + ", got " + typeName(img.type()));
}

// Requires a non-empty 8-bit image with one or three channels.
inline void requireGreyOrBgr8(const cv::Mat& img, const char* where, const char* name = "image") {
  require(!img.empty(), where, std::string(name) + " is empty");
  require(img.depth() == CV_8U && (img.channels() == 1 || img.channels() == 3), where,
          std::string(name) + " must be 8UC1 or 8UC3, got " + typeName(img.type()));
}

// Clamps an integer into the range a uchar can hold.
inline uchar clamp255(int v) { return static_cast<uchar>(v < 0 ? 0 : (v > 255 ? 255 : v)); }

}  // namespace deskscope::detail
