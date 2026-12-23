// The picture target. How it works is described in feature_target.h.

#include "deskscope/feature_target.h"

#include <algorithm>
#include <cmath>
#include <utility>

#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include "checks.h"
#include "geometry_detail.h"

namespace deskscope {

namespace {

// Lowe's ratio test: the best match must beat the second best by this much.
constexpr float kRatio = 0.75f;

// Fewest points a pose or homography is trusted from.
constexpr int kMinPoints = 15;

// RANSAC tolerance in pixels, for the homography and the tracked pose.
constexpr double kRansacPixels = 3.0;

// A detected pose whose points reproject worse than this on average is wrong,
// whatever RANSAC says.
constexpr double kMaxError = 3.0;

// Detect again after this many tracked frames, or once fewer than this share
// of the points found at the last detection are still followed.
constexpr int kRedetectFrames = 10;
constexpr double kKeepShare = 0.5;

// A tracked point must come back to within this many pixels of where it
// started when tracked from the new frame to the old one.
constexpr double kRoundTrip = 1.0;

// Corners seeded for tracking after each detection, and their spacing.
constexpr int kTrackCorners = 400;
constexpr double kTrackSpacing = 7.0;

// The picture is described at about the size it appears in the camera, not
// at full size: the camera never sees its finest detail, so features found
// only at full size would never match and would only slow matching down.
constexpr int kReferenceWidth = 1000;
constexpr int kReferenceFeatures = 3000;
constexpr int kFrameFeatures = 1500;

cv::Mat toGrey(const cv::Mat& img) {
  if (img.channels() == 1) return img;
  cv::Mat grey;
  cv::cvtColor(img, grey, cv::COLOR_BGR2GRAY);
  return grey;
}

cv::Ptr<cv::Feature2D> makeDetector(FeatureType type, int features) {
  if (type == FeatureType::Sift) return cv::SIFT::create(features);
  return cv::ORB::create(features);
}

// Brute force rather than FLANN for SIFT too: FLANN's trees are randomised,
// and a replay of a recording should give the same numbers every time.
cv::Ptr<cv::DescriptorMatcher> makeMatcher(FeatureType type) {
  return cv::BFMatcher::create(type == FeatureType::Sift ? cv::NORM_L2 : cv::NORM_HAMMING);
}

// Keypoints and descriptors of an image no wider than maxWidth, with the
// keypoints given in the full image's pixels.
void describe(const cv::Mat& grey, cv::Feature2D& detector, int maxWidth,
              std::vector<cv::Point2f>& pixels, cv::Mat& descriptors) {
  cv::Mat img = grey;
  double scale = 1.0;
  if (maxWidth > 0 && grey.cols > maxWidth) {
    scale = static_cast<double>(maxWidth) / grey.cols;
    cv::resize(grey, img, cv::Size(), scale, scale, cv::INTER_AREA);
  }
  std::vector<cv::KeyPoint> keys;
  detector.detectAndCompute(img, cv::noArray(), keys, descriptors);
  pixels.clear();
  for (const cv::KeyPoint& k : keys) {
    pixels.emplace_back(static_cast<float>((k.pt.x + 0.5) / scale - 0.5),
                        static_cast<float>((k.pt.y + 0.5) / scale - 0.5));
  }
}

// Pairs (query index, train index) passing the ratio test.
std::vector<std::pair<int, int>> ratioMatches(FeatureType type, const cv::Mat& query,
                                              const cv::Mat& train) {
  std::vector<std::pair<int, int>> out;
  if (query.empty() || train.rows < 2) return out;
  std::vector<std::vector<cv::DMatch>> knn;
  makeMatcher(type)->knnMatch(query, train, knn, 2);
  for (const auto& m : knn) {
    if (m.size() < 2 || m[0].distance >= kRatio * m[1].distance) continue;
    out.emplace_back(m[0].queryIdx, m[0].trainIdx);
  }
  return out;
}

// The matches that agree on one plane: a homography from the target's plane
// to the image, fitted with RANSAC. It runs on lens-corrected positions,
// since a homography is a straight-line model and the lens bends lines near
// the image edges. False if fewer than kMinPoints agree.
bool keepCoplanar(const std::vector<cv::Point3f>& world, const std::vector<cv::Point2f>& image,
                  const CameraCalibration& calibration, std::vector<cv::Point3f>& keptWorld,
                  std::vector<cv::Point2f>& keptImage) {
  keptWorld.clear();
  keptImage.clear();
  if (static_cast<int>(world.size()) < kMinPoints) return false;
  std::vector<cv::Point2f> plane, ideal;
  for (const cv::Point3f& p : world) plane.emplace_back(p.x, p.y);
  cv::undistortPoints(image, ideal, calibration.cameraMatrix, calibration.distortion,
                      cv::noArray(), calibration.cameraMatrix);
  std::vector<uchar> mask;
  const cv::Mat h = cv::findHomography(plane, ideal, cv::RANSAC, kRansacPixels, mask);
  if (h.empty()) return false;
  for (std::size_t i = 0; i < mask.size(); i++) {
    if (!mask[i]) continue;
    keptWorld.push_back(world[i]);
    keptImage.push_back(image[i]);
  }
  return static_cast<int>(keptImage.size()) >= kMinPoints;
}

}  // namespace

FeatureTarget::FeatureTarget(const cv::Mat& reference, const PlaneRect& area, FeatureType type)
    : type_(type), area_(area) {
  detail::requireGreyOrBgr8(reference, "FeatureTarget", "reference");
  detail::require(area.right > area.left && area.top > area.bottom, "FeatureTarget",
                  "the area must have right > left and top > bottom");

  const cv::Mat grey = toGrey(reference);
  detector_ = makeDetector(type, kFrameFeatures);
  const cv::Ptr<cv::Feature2D> refDetector = makeDetector(type, kReferenceFeatures);
  describe(grey, *refDetector, kReferenceWidth, refPixels_, refDescriptors_);
  detail::require(static_cast<int>(refPixels_.size()) >= kMinPoints, "FeatureTarget",
                  "the reference has only " + std::to_string(refPixels_.size()) +
                      " features; it needs at least " + std::to_string(kMinPoints));

  // Picture pixel -> plane. The picture's outer edges, half a pixel beyond
  // its first and last pixel centres, sit exactly on the area's edges.
  const double sx = (area.right - area.left) / grey.cols;
  const double sy = (area.top - area.bottom) / grey.rows;
  for (const cv::Point2f& p : refPixels_) {
    refWorld_.emplace_back(static_cast<float>(area.left + (p.x + 0.5) * sx),
                           static_cast<float>(area.top - (p.y + 0.5) * sy), 0.0f);
  }
}

void FeatureTarget::reset() {
  prevGrey_.release();
  trackImage_.clear();
  trackWorld_.clear();
  shownImage_.clear();
  shownWorld_.clear();
  atDetection_ = 0;
  sinceDetect_ = 0;
}

void FeatureTarget::accept(const cv::Mat& grey, const Pose& pose, std::vector<cv::Point2f> image,
                           std::vector<cv::Point3f> world) {
  shownImage_ = std::move(image);
  shownWorld_ = std::move(world);
  prevGrey_ = grey.clone();
  lastPose_ = pose;
}

std::optional<Pose> FeatureTarget::detect(const cv::Mat& grey,
                                          const CameraCalibration& calibration) {
  stats_.tracked = false;
  std::vector<cv::Point2f> pixels;
  cv::Mat descriptors;
  describe(grey, *detector_, 0, pixels, descriptors);
  stats_.keypoints = static_cast<int>(pixels.size());
  if (stats_.keypoints < kMinPoints) return std::nullopt;

  std::vector<cv::Point2f> image;
  std::vector<cv::Point3f> world;
  for (const auto& [q, t] : ratioMatches(type_, descriptors, refDescriptors_)) {
    image.push_back(pixels[q]);
    world.push_back(refWorld_[t]);
  }
  stats_.matches = static_cast<int>(image.size());
  std::vector<cv::Point2f> keptImage;
  std::vector<cv::Point3f> keptWorld;
  if (!keepCoplanar(world, image, calibration, keptWorld, keptImage)) return std::nullopt;

  // IPPE is solvePnP's method made for points on a plane.
  cv::Vec3d rvec, tvec;
  if (!cv::solvePnP(keptWorld, keptImage, calibration.cameraMatrix, calibration.distortion, rvec,
                    tvec, false, cv::SOLVEPNP_IPPE)) {
    return std::nullopt;
  }
  const Pose pose{rvec, tvec};
  const double err = reprojectionError(keptWorld, keptImage, pose, calibration);
  if (err > kMaxError) return std::nullopt;
  stats_.inliers = static_cast<int>(keptImage.size());
  stats_.error = err;

  // Points to follow from here: corners inside the picture, kept a little
  // away from its edges, each placed on the picture where its viewing ray
  // meets the plane z = 0.
  std::vector<cv::Point2f> q = projectPoints(area_.corners(), pose, calibration);
  std::vector<cv::Point> poly;
  for (const cv::Point2f& p : q) poly.emplace_back(cvRound(p.x), cvRound(p.y));
  cv::Mat inside = cv::Mat::zeros(grey.size(), CV_8U);
  cv::fillConvexPoly(inside, poly, cv::Scalar(255));
  cv::erode(inside, inside, cv::Mat(), cv::Point(-1, -1), 8);

  std::vector<cv::Point2f> corners;
  cv::goodFeaturesToTrack(grey, corners, kTrackCorners, 0.01, kTrackSpacing, inside, 5);
  trackImage_.clear();
  trackWorld_.clear();
  if (!corners.empty()) {
    // The ray through a corner, in camera coordinates, is (x, y, 1) after
    // removing the lens distortion. In world coordinates a point on it is
    // R^T (s * ray - t), and z = 0 fixes s.
    std::vector<cv::Point2f> normalised;
    cv::undistortPoints(corners, normalised, calibration.cameraMatrix, calibration.distortion);
    cv::Matx33d r;
    cv::Rodrigues(pose.rvec, r);
    const cv::Matx33d rt = r.t();
    const cv::Vec3d rtt = rt * pose.tvec;
    for (std::size_t i = 0; i < corners.size(); i++) {
      const cv::Vec3d a = rt * cv::Vec3d(normalised[i].x, normalised[i].y, 1.0);
      if (std::fabs(a[2]) < 1e-9) continue;
      const double s = rtt[2] / a[2];
      if (s <= 0.0) continue;
      const cv::Vec3d x = s * a - rtt;
      trackImage_.push_back(corners[i]);
      trackWorld_.emplace_back(static_cast<float>(x[0]), static_cast<float>(x[1]), 0.0f);
    }
  }
  if (static_cast<int>(trackImage_.size()) < kMinPoints) {
    trackImage_ = keptImage;
    trackWorld_ = keptWorld;
  }
  atDetection_ = static_cast<int>(trackImage_.size());
  sinceDetect_ = 0;
  accept(grey, pose, std::move(keptImage), std::move(keptWorld));
  return pose;
}

std::optional<Pose> FeatureTarget::track(const cv::Mat& grey,
                                         const CameraCalibration& calibration) {
  stats_.tracked = true;
  stats_.keypoints = 0;
  stats_.matches = 0;
  if (static_cast<int>(trackImage_.size()) < kMinPoints || prevGrey_.empty() ||
      prevGrey_.size() != grey.size()) {
    return std::nullopt;
  }

  std::vector<cv::Point2f> next, back;
  std::vector<uchar> ok1, ok2;
  std::vector<float> flowError;
  const cv::Size win(21, 21);
  cv::calcOpticalFlowPyrLK(prevGrey_, grey, trackImage_, next, ok1, flowError, win, 3);
  cv::calcOpticalFlowPyrLK(grey, prevGrey_, next, back, ok2, flowError, win, 3);

  std::vector<cv::Point2f> image;
  std::vector<cv::Point3f> world;
  for (std::size_t i = 0; i < next.size(); i++) {
    if (ok1[i] && ok2[i] && cv::norm(back[i] - trackImage_[i]) < kRoundTrip) {
      image.push_back(next[i]);
      world.push_back(trackWorld_[i]);
    }
  }
  if (static_cast<int>(image.size()) < kMinPoints) return std::nullopt;

  // Points that slid off their feature are dropped by the same plane check
  // as at detection. The pose is then fitted to the rest starting from the
  // last one, which a frame later is close. A flat target always allows a
  // second, mirror-image pose that fits nearly as well; a local fit from
  // the last pose stays with the right one, where a fresh solution from
  // small random subsets (as in solvePnPRansac) can land on the mirror image.
  std::vector<cv::Point2f> keptImage;
  std::vector<cv::Point3f> keptWorld;
  if (!keepCoplanar(world, image, calibration, keptWorld, keptImage)) return std::nullopt;
  cv::Vec3d rvec = lastPose_.rvec, tvec = lastPose_.tvec;
  if (!cv::solvePnP(keptWorld, keptImage, calibration.cameraMatrix, calibration.distortion, rvec,
                    tvec, true, cv::SOLVEPNP_ITERATIVE)) {
    return std::nullopt;
  }

  const Pose pose{rvec, tvec};
  const double err = reprojectionError(keptWorld, keptImage, pose, calibration);
  if (err > kMaxError) return std::nullopt;
  stats_.inliers = static_cast<int>(keptImage.size());
  stats_.error = err;
  trackImage_ = keptImage;
  trackWorld_ = keptWorld;
  sinceDetect_++;
  accept(grey, pose, std::move(keptImage), std::move(keptWorld));
  return pose;
}

std::optional<Pose> FeatureTarget::locate(const cv::Mat& frame,
                                          const CameraCalibration& calibration) {
  detail::requireGreyOrBgr8(frame, "FeatureTarget::locate", "frame");
  detail::requireCalibration(calibration, "FeatureTarget::locate");
  stats_ = FeatureTargetStats();
  const cv::Mat grey = toGrey(frame);

  // Track when there is something to track and it is not yet time to detect
  // again; fall back on the other if the first choice fails.
  const bool detectFirst = trackImage_.empty() || sinceDetect_ >= kRedetectFrames ||
                           trackImage_.size() < kKeepShare * atDetection_;
  std::optional<Pose> pose;
  if (detectFirst) {
    pose = detect(grey, calibration);
    if (!pose && !trackImage_.empty()) pose = track(grey, calibration);
  } else {
    pose = track(grey, calibration);
    if (!pose) pose = detect(grey, calibration);
  }
  if (!pose) {
    reset();
    stats_.inliers = 0;
  }
  return pose;
}

std::optional<cv::Matx33d> matchHomography(const cv::Mat& reference, const cv::Mat& image,
                                           FeatureType type) {
  detail::requireGreyOrBgr8(reference, "matchHomography", "reference");
  detail::requireGreyOrBgr8(image, "matchHomography", "image");

  std::vector<cv::Point2f> refPixels, imgPixels;
  cv::Mat refDesc, imgDesc;
  describe(toGrey(reference), *makeDetector(type, kReferenceFeatures), kReferenceWidth, refPixels,
           refDesc);
  describe(toGrey(image), *makeDetector(type, kFrameFeatures), 0, imgPixels, imgDesc);

  std::vector<cv::Point2f> from, to;
  for (const auto& [q, t] : ratioMatches(type, imgDesc, refDesc)) {
    to.push_back(imgPixels[q]);
    from.push_back(refPixels[t]);
  }
  if (static_cast<int>(from.size()) < kMinPoints) return std::nullopt;
  std::vector<uchar> mask;
  const cv::Mat h = cv::findHomography(from, to, cv::RANSAC, kRansacPixels, mask);
  if (h.empty() || cv::countNonZero(mask) < kMinPoints) return std::nullopt;
  return cv::Matx33d(h);
}

cv::Mat coverCanvas(const cv::Mat& picture, cv::Size canvas) {
  detail::requireGreyOrBgr8(picture, "coverCanvas", "picture");
  detail::require(canvas.width > 0 && canvas.height > 0, "coverCanvas",
                  "the canvas size must be positive");
  const double s = std::max(static_cast<double>(canvas.width) / picture.cols,
                            static_cast<double>(canvas.height) / picture.rows);
  const cv::Size scaled(std::max(canvas.width, cvRound(picture.cols * s)),
                        std::max(canvas.height, cvRound(picture.rows * s)));
  cv::Mat big;
  cv::resize(picture, big, scaled, 0, 0, s < 1.0 ? cv::INTER_AREA : cv::INTER_CUBIC);
  const cv::Rect crop((big.cols - canvas.width) / 2, (big.rows - canvas.height) / 2, canvas.width,
                      canvas.height);
  return big(crop).clone();
}

}  // namespace deskscope
