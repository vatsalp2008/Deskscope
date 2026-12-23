// Synthetic test images, built in code from fixed seeds so every test run
// sees the same pixels and no test depends on an image file.
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

namespace synthetic {

// Uniform noise over the full range of an 8-bit type, or [-255, 255] for
// CV_16S.
inline cv::Mat noise(cv::Size size, int type, std::uint64_t seed) {
  cv::Mat m(size, type);
  cv::RNG rng(seed);
  if (CV_MAT_DEPTH(type) == CV_16S) {
    rng.fill(m, cv::RNG::UNIFORM, -255, 256);
  } else {
    rng.fill(m, cv::RNG::UNIFORM, 0, 256);
  }
  return m;
}

// An 8UC1 mask with each pixel 255 with probability p, else 0.
inline cv::Mat binaryNoise(cv::Size size, double p, std::uint64_t seed) {
  cv::Mat u(size, CV_32F);
  cv::RNG rng(seed);
  rng.fill(u, cv::RNG::UNIFORM, 0.0, 1.0);
  cv::Mat mask = u < p;  // 255 where true
  return mask;
}

// The background every scene is drawn on: near-white paper.
inline const cv::Scalar kPaper(245, 245, 245);

// An asymmetric L, as polygon vertices, centred near `centre`, turned by
// angleDeg and scaled. Asymmetric so a wrong answer cannot hide behind a shape
// that looks the same after rotation.
inline std::vector<cv::Point> lShape(cv::Point2d centre, double angleDeg, double scale) {
  const double base[6][2] = {{-40, -60}, {20, -60}, {20, -30}, {-10, -30}, {-10, 60}, {-40, 60}};
  const double a = angleDeg * CV_PI / 180.0;
  std::vector<cv::Point> pts;
  for (const auto& p : base) {
    const double x = p[0] * scale, y = p[1] * scale;
    pts.emplace_back(static_cast<int>(std::lround(centre.x + x * std::cos(a) - y * std::sin(a))),
                     static_cast<int>(std::lround(centre.y + x * std::sin(a) + y * std::cos(a))));
  }
  return pts;
}

// A rectangle of half-sizes (hw, hh) turned by angleDeg about centre.
inline std::vector<cv::Point> rotatedRect(cv::Point2d centre, double hw, double hh,
                                          double angleDeg) {
  const double a = angleDeg * CV_PI / 180.0;
  const double dx[4] = {-hw, hw, hw, -hw}, dy[4] = {-hh, -hh, hh, hh};
  std::vector<cv::Point> pts;
  for (int i = 0; i < 4; i++) {
    pts.emplace_back(
        static_cast<int>(std::lround(centre.x + dx[i] * std::cos(a) - dy[i] * std::sin(a))),
        static_cast<int>(std::lround(centre.y + dx[i] * std::sin(a) + dy[i] * std::cos(a))));
  }
  return pts;
}

// Dark shapes of several kinds on paper, 640x480 BGR: a rotated rectangle, an
// ellipse at 20 degrees centred at (400, 130), an L (non-convex, so labelling
// has to merge two arms), and a ring (its hole must survive cleanup).
inline cv::Mat shapesScene() {
  cv::Mat img(480, 640, CV_8UC3, kPaper);
  cv::fillPoly(img, std::vector<std::vector<cv::Point>>{rotatedRect({120, 120}, 70, 30, 23)},
               cv::Scalar(30, 30, 30));
  cv::ellipse(img, cv::Point(400, 130), cv::Size(80, 35), 20.0, 0, 360, cv::Scalar(25, 25, 25),
              -1);
  const std::vector<cv::Point> l = {{120, 280}, {200, 280}, {200, 310},
                                    {150, 310}, {150, 400}, {120, 400}};
  cv::fillPoly(img, std::vector<std::vector<cv::Point>>{l}, cv::Scalar(35, 35, 35));
  cv::circle(img, cv::Point(430, 340), 60, cv::Scalar(28, 28, 28), -1);
  cv::circle(img, cv::Point(430, 340), 28, kPaper, -1);
  return img;
}

// The same shapes as a 0/255 mask, foreground white.
inline cv::Mat shapesMask() {
  cv::Mat grey;
  cv::cvtColor(shapesScene(), grey, cv::COLOR_BGR2GRAY);
  return grey < 128;
}

}  // namespace synthetic
