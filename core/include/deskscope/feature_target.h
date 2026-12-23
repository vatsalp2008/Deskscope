// A picture as the target: a painting found in each frame by its feature
// points, instead of a checkerboard by its corners.
//
// The picture itself says where every feature is on the target: it covers a
// known rectangle of the target's plane (boardImageSheet() for a picture
// shown in place of the checkerboard), so picture pixel (u, v) is world point
// (x, y, 0). Finding the camera's pose is then the same problem as with the
// checkerboard, image points matched to known world points, except that the
// matches come from descriptors instead of a fixed grid:
//
//   1. detect features in the frame and describe them (SIFT or ORB);
//   2. match each to the picture's nearest descriptor, kept only if clearly
//      nearer than the second nearest (Lowe's ratio test);
//   3. keep the matches that agree on one plane: a homography fitted with
//      RANSAC, on lens-corrected positions so a straight-line model holds;
//   4. solve the pose from those, with solvePnP's planar method (IPPE).
//
// Detecting and matching every frame is slow, so between detections points
// are followed with Lucas-Kanade optical flow and the pose comes from them.
// SIFT and ORB points are poor to track (SIFT's sit in the middle of blobs),
// so the tracked points are corners found inside the picture right after a
// detection, placed on the picture by meeting their viewing rays with its
// plane. A point is kept only if tracking it back to the previous frame
// returns it to where it started and it passes the same plane check as a
// match, so a point that slid off its feature drops out; the pose is then
// refined from the previous frame's. Detection runs again every few frames,
// or as soon as too few points are left, which also stops slow drift from
// building up.
#pragma once

#include <optional>
#include <vector>

#include <opencv2/core.hpp>

#include "deskscope/geometry.h"

// Declared only, so that including this header does not need features2d.
namespace cv {
class Feature2D;
}

namespace deskscope {

enum class FeatureType { Sift, Orb };

// What happened on the last frame.
struct FeatureTargetStats {
  int keypoints = 0;     // features detected in the frame (0 when tracking)
  int matches = 0;       // matches passing the ratio test (0 when tracking)
  int inliers = 0;       // points the pose was solved from
  bool tracked = false;  // true if the frame was tracked rather than detected
  double error = 0.0;    // RMS reprojection of those points, pixels
};

class FeatureTarget {
 public:
  // reference: the picture, 8UC1 or 8UC3, as it is shown.
  // area:      the rectangle of the target's plane the picture covers, edge
  //            to edge.
  // Throws std::invalid_argument if the picture is empty, the area is
  // degenerate, or the picture has too few features to be found by.
  FeatureTarget(const cv::Mat& reference, const PlaneRect& area,
                FeatureType type = FeatureType::Sift);

  // The picture's pose in this frame, or nothing if it is not found. Frames
  // are expected in order: tracking follows points from the previous frame.
  std::optional<Pose> locate(const cv::Mat& frame, const CameraCalibration& calibration);

  // Forgets the tracked points, so the next frame is a full detection. Call
  // between unrelated frames.
  void reset();

  const FeatureTargetStats& lastStats() const { return stats_; }

  // The image points the last pose was solved from, and their world points:
  // matched features after a detection, followed corners while tracking.
  const std::vector<cv::Point2f>& imagePoints() const { return shownImage_; }
  const std::vector<cv::Point3f>& worldPoints() const { return shownWorld_; }

  // Features found in the reference picture.
  int referenceFeatures() const { return static_cast<int>(refPixels_.size()); }

 private:
  std::optional<Pose> detect(const cv::Mat& grey, const CameraCalibration& calibration);
  std::optional<Pose> track(const cv::Mat& grey, const CameraCalibration& calibration);
  void accept(const cv::Mat& grey, const Pose& pose, std::vector<cv::Point2f> image,
              std::vector<cv::Point3f> world);

  FeatureType type_;
  PlaneRect area_;
  cv::Ptr<cv::Feature2D> detector_;
  std::vector<cv::Point2f> refPixels_;  // picture features, in picture pixels
  std::vector<cv::Point3f> refWorld_;   // the same, on the target's plane
  cv::Mat refDescriptors_;

  cv::Mat prevGrey_;
  std::vector<cv::Point2f> trackImage_;
  std::vector<cv::Point3f> trackWorld_;
  std::vector<cv::Point2f> shownImage_;
  std::vector<cv::Point3f> shownWorld_;
  int atDetection_ = 0;  // points being tracked right after the last detection
  int sinceDetect_ = 0;  // frames tracked since then
  Pose lastPose_;
  FeatureTargetStats stats_;
};

// The homography taking reference pixels to image pixels, found by feature
// matching and RANSAC, or nothing if fewer than 15 matches agree on one.
// Needs no calibration; it is the plane-finding step of FeatureTarget on its
// own.
//
// reference, image: 8UC1 or 8UC3.
std::optional<cv::Matx33d> matchHomography(const cv::Mat& reference, const cv::Mat& image,
                                           FeatureType type = FeatureType::Sift);

// A picture scaled to cover a canvas and cropped evenly to it, so there are
// no blank margins with nothing to match. This is how the painting was laid
// out to be shown full screen in place of the checkerboard image.
//
// picture: 8UC1 or 8UC3. canvas: positive size.
cv::Mat coverCanvas(const cv::Mat& picture, cv::Size canvas);

}  // namespace deskscope
