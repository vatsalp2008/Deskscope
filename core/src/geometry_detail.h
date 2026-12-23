// Helpers shared by the geometry sources. Private to the library.
#pragma once

#include <opencv2/core.hpp>

#include "deskscope/geometry.h"

namespace deskscope::detail {

// Points closer to the camera than this, in world units along its axis, are
// treated as behind it. Exactly zero would let a point a hair in front
// project to a pixel millions of pixels away.
inline constexpr double kNearPlane = 0.05;

// Requires a usable calibration: a focal length, and a distortion vector of a
// length OpenCV accepts.
void requireCalibration(const CameraCalibration& calibration, const char* where);

// The depth of a world point in camera coordinates: the third row of R p + t.
double cameraDepth(const cv::Matx33d& rotation, const cv::Vec3d& translation,
                   const cv::Point3d& p);

}  // namespace deskscope::detail
