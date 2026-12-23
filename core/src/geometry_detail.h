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

// The inverse depth 1/Z of a plane at each pixel, which for a pinhole camera
// is an affine function of the pixel position: 1/Z = a x + b y + c, returned
// as (a, b, c). The plane passes through `point` with normal `normal`, both
// in camera coordinates. Lens distortion is ignored: depth changes slowly
// across a plane, so the few pixels distortion moves it by barely change the
// value. Returns false if the plane passes through the camera, where it is
// seen edge on.
bool planeInverseDepthCoefficients(const cv::Matx33d& cameraMatrix, const cv::Vec3d& normal,
                                   const cv::Vec3d& point, cv::Vec3d& coefficients);

}  // namespace deskscope::detail
