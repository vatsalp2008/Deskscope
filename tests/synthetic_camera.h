// A made-up camera with known numbers, for testing geometry.
//
// A real calibration can only be judged indirectly: the error is small, the
// virtual object looks right. To check that the geometry code is actually
// correct, these helpers draw a flat picture (a checkerboard, a marker, a
// textured image) as a camera with a chosen focal length, principal point,
// lens distortion and pose would see it. The code under test runs on those
// images, and what it recovers is compared with what was put in.
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "deskscope/geometry.h"

namespace synthetic {

// The camera most tests use: 640 x 480, focal length 600, the principal point
// a little off centre so that recovering it means something, and mild barrel
// distortion.
inline deskscope::CameraCalibration testCamera(bool distorted = true) {
  deskscope::CameraCalibration c;
  c.cameraMatrix = cv::Matx33d(600, 0, 322, 0, 600, 236, 0, 0, 1);
  c.distortion = distorted ? std::vector<double>{-0.12, 0.05, 0.0, 0.0, 0.0}
                           : std::vector<double>{};
  c.imageSize = cv::Size(640, 480);
  return c;
}

// A picture lying on the plane z = 0.
struct PlaneTexture {
  cv::Mat image;              // 8UC1 or 8UC3
  cv::Matx33d pixelToWorld;   // texture pixel (u, v, 1) to world (x, y, 1)
};

// A checkerboard with the given inner corners, squarePx pixels per square and
// a white margin of one square, which the detector needs around the board.
// World units are squares, with the first inner corner at the origin and y up,
// as in deskscope::boardPoints.
inline PlaneTexture checkerboardTexture(cv::Size inner = {9, 6}, int squarePx = 40) {
  const int cols = inner.width + 1, rows = inner.height + 1, margin = squarePx;
  cv::Mat img(rows * squarePx + 2 * margin, cols * squarePx + 2 * margin, CV_8UC1,
              cv::Scalar(255));
  for (int r = 0; r < rows; r++) {
    for (int c = 0; c < cols; c++) {
      if ((r + c) % 2 == 0) {
        img(cv::Rect(margin + c * squarePx, margin + r * squarePx, squarePx, squarePx))
            .setTo(cv::Scalar(0));
      }
    }
  }
  // The first inner corner is the boundary between pixels, half a pixel
  // before the first pixel of the second square.
  const double origin = margin + squarePx - 0.5;
  const double s = 1.0 / squarePx;
  return {img, cv::Matx33d(s, 0, -origin * s, 0, -s, origin * s, 0, 0, 1)};
}

// A picture centred on the origin, `unitPx` pixels per world unit.
inline PlaneTexture centredTexture(const cv::Mat& image, double unitPx) {
  const double cx = (image.cols - 1) / 2.0, cy = (image.rows - 1) / 2.0, s = 1.0 / unitPx;
  return {image, cv::Matx33d(s, 0, -cx * s, 0, -s, cy * s, 0, 0, 1)};
}

// A picture covering a rectangle of the plane edge to edge, as
// deskscope::FeatureTarget maps its reference.
inline PlaneTexture textureOnArea(const cv::Mat& image, const deskscope::PlaneRect& area) {
  const double sx = (area.right - area.left) / image.cols;
  const double sy = (area.top - area.bottom) / image.rows;
  return {image, cv::Matx33d(sx, 0, area.left + 0.5 * sx, 0, -sy, area.top - 0.5 * sy, 0, 0, 1)};
}

// A busy image with detail at several scales, for feature matching: blurred
// noise under random rectangles and circles, so there are blobs for SIFT and
// corners for ORB.
inline cv::Mat texturedImage(cv::Size size, std::uint64_t seed) {
  cv::RNG rng(seed);
  cv::Mat coarse(size, CV_32F), fine(size, CV_32F);
  rng.fill(coarse, cv::RNG::NORMAL, 0.0, 1.0);
  rng.fill(fine, cv::RNG::NORMAL, 0.0, 1.0);
  cv::GaussianBlur(coarse, coarse, cv::Size(0, 0), 12.0);
  cv::GaussianBlur(fine, fine, cv::Size(0, 0), 2.0);
  cv::normalize(coarse, coarse, 40, 200, cv::NORM_MINMAX);
  cv::normalize(fine, fine, -30, 30, cv::NORM_MINMAX);
  cv::Mat img;
  cv::Mat(coarse + fine).convertTo(img, CV_8U);
  cv::cvtColor(img, img, cv::COLOR_GRAY2BGR);
  for (int i = 0; i < 60; i++) {
    const cv::Point p(rng.uniform(0, size.width), rng.uniform(0, size.height));
    const cv::Scalar colour(rng.uniform(0, 256), rng.uniform(0, 256), rng.uniform(0, 256));
    if (i % 2) {
      cv::circle(img, p, rng.uniform(4, 30), colour, -1, cv::LINE_AA);
    } else {
      cv::rectangle(img, cv::Rect(p, cv::Size(rng.uniform(6, 50), rng.uniform(6, 50))), colour,
                    -1);
    }
  }
  return img;
}

// A camera looking at the world point `centre` from `distance` units away,
// the plane tilted by tiltX and tiltY degrees and turned in itself by roll,
// then the whole view slid by (shiftX, shiftY) units in camera coordinates.
inline deskscope::Pose lookAt(cv::Point3d centre, double distance, double tiltX = 0.0,
                              double tiltY = 0.0, double roll = 0.0, double shiftX = 0.0,
                              double shiftY = 0.0) {
  const double ax = tiltX * CV_PI / 180.0, ay = tiltY * CV_PI / 180.0, az = roll * CV_PI / 180.0;
  const cv::Matx33d rx(1, 0, 0, 0, std::cos(ax), -std::sin(ax), 0, std::sin(ax), std::cos(ax));
  const cv::Matx33d ry(std::cos(ay), 0, std::sin(ay), 0, 1, 0, -std::sin(ay), 0, std::cos(ay));
  const cv::Matx33d rz(std::cos(az), -std::sin(az), 0, std::sin(az), std::cos(az), 0, 0, 0, 1);
  // The plane's world has y up and z toward the viewer; the camera's has y
  // down and z looking away. A half turn about x lines them up, so with no
  // tilt the camera looks straight at the plane's face.
  const cv::Matx33d flip(1, 0, 0, 0, -1, 0, 0, 0, -1);
  const cv::Matx33d r = rz * ry * rx * flip;
  const cv::Vec3d t = cv::Vec3d(shiftX, shiftY, distance) - r * cv::Vec3d(centre);
  cv::Vec3d rvec;
  cv::Rodrigues(r, rvec);
  return {rvec, t};
}

// Draws the texture as the camera sees it at the pose: a perspective warp,
// then the lens distortion, then a slight blur, since no real lens focuses
// perfectly.
inline cv::Mat render(const PlaneTexture& texture, const deskscope::CameraCalibration& camera,
                      const deskscope::Pose& pose, const cv::Scalar& background = {60, 60, 60}) {
  cv::Matx33d r;
  cv::Rodrigues(pose.rvec, r);
  const cv::Matx33d plane(r(0, 0), r(0, 1), pose.tvec[0], r(1, 0), r(1, 1), pose.tvec[1],
                          r(2, 0), r(2, 1), pose.tvec[2]);
  const cv::Matx33d h = camera.cameraMatrix * plane * texture.pixelToWorld;

  cv::Mat ideal;
  cv::warpPerspective(texture.image, ideal, cv::Mat(h), camera.imageSize, cv::INTER_LINEAR,
                      cv::BORDER_CONSTANT, background);

  cv::Mat out = ideal;
  bool distorted = false;
  for (double d : camera.distortion) distorted = distorted || d != 0.0;
  if (distorted) {
    // Each pixel of the distorted image comes from where undistortPoints
    // says it would be without the lens.
    std::vector<cv::Point2f> grid, undistorted;
    for (int y = 0; y < camera.imageSize.height; y++) {
      for (int x = 0; x < camera.imageSize.width; x++) grid.emplace_back(x, y);
    }
    cv::undistortPoints(grid, undistorted, camera.cameraMatrix, camera.distortion, cv::noArray(),
                        camera.cameraMatrix);
    cv::Mat mapX(camera.imageSize, CV_32F), mapY(camera.imageSize, CV_32F);
    for (int y = 0, i = 0; y < camera.imageSize.height; y++) {
      for (int x = 0; x < camera.imageSize.width; x++, i++) {
        mapX.at<float>(y, x) = undistorted[i].x;
        mapY.at<float>(y, x) = undistorted[i].y;
      }
    }
    cv::remap(ideal, out, mapX, mapY, cv::INTER_LINEAR, cv::BORDER_CONSTANT, background);
  }
  cv::GaussianBlur(out, out, cv::Size(0, 0), 0.7);
  return out;
}

// The angle in degrees between two rotations given as Rodrigues vectors.
inline double rotationAngleDeg(const cv::Vec3d& a, const cv::Vec3d& b) {
  cv::Matx33d ra, rb;
  cv::Rodrigues(a, ra);
  cv::Rodrigues(b, rb);
  cv::Vec3d d;
  cv::Rodrigues(ra.t() * rb, d);
  return cv::norm(d) * 180.0 / CV_PI;
}

}  // namespace synthetic
