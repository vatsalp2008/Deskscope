// Calibration, the checkerboard, pose and projection. Conventions are
// documented in geometry.h.

#include "deskscope/geometry.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <stdexcept>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include "checks.h"
#include "geometry_detail.h"

namespace deskscope {

namespace {

// Distortion models calibrateCamera and projectPoints understand.
bool validDistortionLength(std::size_t n) {
  return n == 0 || n == 4 || n == 5 || n == 8 || n == 12 || n == 14;
}

void requireBoard(const BoardSpec& board, const char* where) {
  detail::require(board.innerCorners.width >= 2 && board.innerCorners.height >= 2, where,
                  "a board needs at least 2 x 2 inner corners");
  detail::require(board.squareSize > 0.0, where, "the square size must be positive");
}

void requireCorrespondence(const std::vector<cv::Point3f>& world,
                           const std::vector<cv::Point2f>& image, std::size_t minimum,
                           const char* where) {
  detail::require(world.size() == image.size(), where,
                  "got " + std::to_string(world.size()) + " world points and " +
                      std::to_string(image.size()) + " image points");
  detail::require(world.size() >= minimum, where,
                  "needs at least " + std::to_string(minimum) + " points");
}

// Detection runs on a copy no wider than this. findChessboardCorners slows
// sharply with image size; at 1280 pixels wide it costs enough to matter on
// every frame of a video, and at about 800 it is fast and still finds the
// board. The corners are refined on the full-size image afterwards, so no
// accuracy is lost.
constexpr int kDetectWidth = 800;

}  // namespace

// ---------------------------------------------------------------------------
// Calibration
// ---------------------------------------------------------------------------

namespace detail {

void requireCalibration(const CameraCalibration& calibration, const char* where) {
  require(calibration.cameraMatrix(0, 0) > 0.0 && calibration.cameraMatrix(1, 1) > 0.0, where,
          "the calibration has no focal length");
  require(validDistortionLength(calibration.distortion.size()), where,
          "the calibration has " + std::to_string(calibration.distortion.size()) +
              " distortion coefficients; OpenCV takes 4, 5, 8, 12 or 14");
}

double cameraDepth(const cv::Matx33d& rotation, const cv::Vec3d& translation,
                   const cv::Point3d& p) {
  return rotation(2, 0) * p.x + rotation(2, 1) * p.y + rotation(2, 2) * p.z + translation[2];
}

bool planeInverseDepthCoefficients(const cv::Matx33d& cameraMatrix, const cv::Vec3d& normal,
                                   const cv::Vec3d& point, cv::Vec3d& coefficients) {
  // The ray through pixel (x, y) is r = ((x - cx) / fx, (y - cy) / fy, 1),
  // and meets the plane n . X = n . p at X = r (n . p) / (n . r), whose depth
  // is the third coordinate. So 1/Z = (n . r) / (n . p), affine in x and y.
  const double np = normal.dot(point);
  if (std::fabs(np) < 1e-12) return false;
  const double fx = cameraMatrix(0, 0), fy = cameraMatrix(1, 1);
  const double cx = cameraMatrix(0, 2), cy = cameraMatrix(1, 2);
  coefficients = cv::Vec3d(normal[0] / fx, normal[1] / fy,
                           normal[2] - normal[0] * cx / fx - normal[1] * cy / fy) /
                 np;
  return true;
}

}  // namespace detail

CameraCalibration loadCalibration(const std::string& path) {
  const std::string where = "deskscope::loadCalibration: ";
  // Checked first: OpenCV would also log its own complaint to stderr.
  if (!std::filesystem::is_regular_file(path)) throw std::runtime_error(where + "no file " + path);
  cv::FileStorage fs;
  try {
    fs.open(path, cv::FileStorage::READ);
  } catch (const cv::Exception& e) {
    throw std::runtime_error(where + path + " is not a readable calibration: " + e.what());
  }
  if (!fs.isOpened()) throw std::runtime_error(where + "cannot open " + path);

  cv::Mat k, d;
  int width = 0, height = 0;
  fs["camera_matrix"] >> k;
  fs["distortion_coefficients"] >> d;
  fs["image_width"] >> width;
  fs["image_height"] >> height;
  if (k.rows != 3 || k.cols != 3 || k.channels() != 1) {
    throw std::runtime_error(where + path + " has no 3x3 camera_matrix");
  }
  if (width <= 0 || height <= 0) {
    throw std::runtime_error(where + path + " has no image_width and image_height");
  }

  CameraCalibration c;
  k.convertTo(k, CV_64F);
  c.cameraMatrix = cv::Matx33d(k);
  if (!d.empty()) {
    d.convertTo(d, CV_64F);
    d = d.reshape(1, 1);
    c.distortion.assign(d.ptr<double>(), d.ptr<double>() + d.cols);
    if (!validDistortionLength(c.distortion.size())) {
      throw std::runtime_error(where + path + " has " + std::to_string(c.distortion.size()) +
                               " distortion coefficients");
    }
  }
  c.imageSize = cv::Size(width, height);
  if (!fs["reprojection_error"].empty()) fs["reprojection_error"] >> c.reprojectionError;
  if (!fs["views"].empty()) fs["views"] >> c.views;
  return c;
}

void saveCalibration(const std::string& path, const CameraCalibration& calibration) {
  detail::requireCalibration(calibration, "saveCalibration");
  const std::string where = "deskscope::saveCalibration: ";
  try {
    cv::FileStorage fs(path, cv::FileStorage::WRITE);
    if (!fs.isOpened()) throw std::runtime_error(where + "cannot write " + path);

    std::vector<double> dist = calibration.distortion;
    if (dist.empty()) dist.assign(5, 0.0);

    fs << "image_width" << calibration.imageSize.width;
    fs << "image_height" << calibration.imageSize.height;
    fs << "camera_matrix" << cv::Mat(calibration.cameraMatrix);
    fs << "distortion_coefficients" << cv::Mat(dist).reshape(1, 1);
    fs << "reprojection_error" << calibration.reprojectionError;
    fs << "views" << calibration.views;
    fs.release();
  } catch (const cv::Exception& e) {
    throw std::runtime_error(where + "cannot write " + path + ": " + e.what());
  }
}

CameraCalibration scaleCalibration(const CameraCalibration& calibration, cv::Size frameSize) {
  detail::requireCalibration(calibration, "scaleCalibration");
  detail::require(frameSize.width > 0 && frameSize.height > 0, "scaleCalibration",
                  "the frame size must be positive");
  detail::require(calibration.imageSize.width > 0 && calibration.imageSize.height > 0,
                  "scaleCalibration", "the calibration has no image size");
  if (frameSize == calibration.imageSize) return calibration;

  const double sx = static_cast<double>(frameSize.width) / calibration.imageSize.width;
  const double sy = static_cast<double>(frameSize.height) / calibration.imageSize.height;
  detail::require(std::fabs(sx - sy) <= 0.01 * sx, "scaleCalibration",
                  "frames of " + std::to_string(frameSize.width) + "x" +
                      std::to_string(frameSize.height) +
                      " are a different shape from the calibration's " +
                      std::to_string(calibration.imageSize.width) + "x" +
                      std::to_string(calibration.imageSize.height) + "; calibrate at this size");

  // Pixel centres sit at integer coordinates, so a pixel's continuous
  // position is x + 0.5. Scaling that, not x, keeps the principal point on the
  // same spot of the sensor.
  CameraCalibration c = calibration;
  c.cameraMatrix(0, 0) *= sx;
  c.cameraMatrix(1, 1) *= sy;
  c.cameraMatrix(0, 1) *= sx;
  c.cameraMatrix(0, 2) = (calibration.cameraMatrix(0, 2) + 0.5) * sx - 0.5;
  c.cameraMatrix(1, 2) = (calibration.cameraMatrix(1, 2) + 0.5) * sy - 0.5;
  c.imageSize = frameSize;
  return c;
}

cv::Vec2d fieldOfView(const CameraCalibration& calibration) {
  detail::requireCalibration(calibration, "fieldOfView");
  const double toDeg = 180.0 / CV_PI;
  return {2.0 * std::atan(calibration.imageSize.width / (2.0 * calibration.cameraMatrix(0, 0))) *
              toDeg,
          2.0 * std::atan(calibration.imageSize.height / (2.0 * calibration.cameraMatrix(1, 1))) *
              toDeg};
}

// ---------------------------------------------------------------------------
// Pose and projection
// ---------------------------------------------------------------------------

std::optional<Pose> solvePose(const std::vector<cv::Point3f>& world,
                              const std::vector<cv::Point2f>& image,
                              const CameraCalibration& calibration) {
  requireCorrespondence(world, image, 4, "solvePose");
  detail::requireCalibration(calibration, "solvePose");
  cv::Vec3d rvec, tvec;
  if (!cv::solvePnP(world, image, calibration.cameraMatrix, calibration.distortion, rvec, tvec,
                    false, cv::SOLVEPNP_ITERATIVE)) {
    return std::nullopt;
  }
  return Pose{rvec, tvec};
}

std::vector<cv::Point2f> projectPoints(const std::vector<cv::Point3f>& world, const Pose& pose,
                                       const CameraCalibration& calibration) {
  detail::requireCalibration(calibration, "projectPoints");
  std::vector<cv::Point2f> image;
  if (world.empty()) return image;
  cv::projectPoints(world, pose.rvec, pose.tvec, calibration.cameraMatrix, calibration.distortion,
                    image);
  return image;
}

double reprojectionError(const std::vector<cv::Point3f>& world,
                         const std::vector<cv::Point2f>& image, const Pose& pose,
                         const CameraCalibration& calibration) {
  requireCorrespondence(world, image, 1, "reprojectionError");
  const std::vector<cv::Point2f> projected = projectPoints(world, pose, calibration);
  double sum = 0.0;
  for (std::size_t i = 0; i < image.size(); i++) {
    const cv::Point2f d = projected[i] - image[i];
    sum += static_cast<double>(d.dot(d));
  }
  return std::sqrt(sum / static_cast<double>(image.size()));
}

cv::Vec3d cameraPosition(const Pose& pose) {
  cv::Matx33d r;
  cv::Rodrigues(pose.rvec, r);
  return -(r.t() * pose.tvec);
}

// ---------------------------------------------------------------------------
// The checkerboard
// ---------------------------------------------------------------------------

std::vector<cv::Point3f> boardPoints(const BoardSpec& board) {
  requireBoard(board, "boardPoints");
  const float s = static_cast<float>(board.squareSize);
  std::vector<cv::Point3f> pts;
  pts.reserve(static_cast<std::size_t>(board.innerCorners.area()));
  for (int r = 0; r < board.innerCorners.height; r++) {
    for (int c = 0; c < board.innerCorners.width; c++) {
      pts.emplace_back(static_cast<float>(c) * s, -static_cast<float>(r) * s, 0.0f);
    }
  }
  return pts;
}

std::vector<cv::Point3f> boardOutline(const BoardSpec& board) {
  requireBoard(board, "boardOutline");
  const float s = static_cast<float>(board.squareSize);
  const float right = static_cast<float>(board.innerCorners.width) * s;
  const float bottom = -static_cast<float>(board.innerCorners.height) * s;
  return {{-s, s, 0.0f}, {right, s, 0.0f}, {right, bottom, 0.0f}, {-s, bottom, 0.0f}};
}

std::optional<std::vector<cv::Point2f>> findBoardCorners(const cv::Mat& image,
                                                         cv::Size innerCorners) {
  detail::requireGreyOrBgr8(image, "findBoardCorners");
  detail::require(innerCorners.width >= 2 && innerCorners.height >= 2, "findBoardCorners",
                  "a board needs at least 2 x 2 inner corners");

  cv::Mat grey;
  if (image.channels() == 3) {
    cv::cvtColor(image, grey, cv::COLOR_BGR2GRAY);
  } else {
    grey = image;
  }

  double scale = 1.0;
  cv::Mat small = grey;
  if (grey.cols > kDetectWidth) {
    scale = static_cast<double>(kDetectWidth) / grey.cols;
    cv::resize(grey, small, cv::Size(), scale, scale, cv::INTER_AREA);
  }

  // FAST_CHECK gives up quickly on frames with no board, which in a video is
  // most of the frames where it is lost. Adaptive thresholding and
  // normalisation cope with the uneven brightness of a screen seen at an
  // angle.
  const int flags =
      cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE | cv::CALIB_CB_FAST_CHECK;
  std::vector<cv::Point2f> corners;
  if (!cv::findChessboardCorners(small, innerCorners, corners, flags)) return std::nullopt;
  // Corners found at reduced size: a pixel centre at x in the small image is
  // at (x + 0.5) / scale - 0.5 in the full one.
  for (cv::Point2f& p : corners) {
    p.x = static_cast<float>((p.x + 0.5) / scale - 0.5);
    p.y = static_cast<float>((p.y + 0.5) / scale - 0.5);
  }

  // The sub-pixel search window must stay well inside one square, or the
  // refinement can slide onto a neighbouring corner. So it follows the
  // spacing of adjacent corners in the image: a quarter of the spacing either
  // side, between 2 and 11 pixels.
  double spacing = 1e9;
  for (int r = 0; r < innerCorners.height; r++) {
    for (int c = 0; c + 1 < innerCorners.width; c++) {
      const cv::Point2f d =
          corners[r * innerCorners.width + c + 1] - corners[r * innerCorners.width + c];
      spacing = std::min(spacing, std::sqrt(static_cast<double>(d.dot(d))));
    }
  }
  const int half = std::clamp(static_cast<int>(spacing / 4.0), 2, 11);
  cv::cornerSubPix(grey, corners, cv::Size(half, half), cv::Size(-1, -1),
                   cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 30, 0.01));
  return corners;
}

BoardCalibration calibrateFromBoards(const std::vector<std::vector<cv::Point2f>>& views,
                                     const BoardSpec& board, cv::Size imageSize) {
  requireBoard(board, "calibrateFromBoards");
  detail::require(views.size() >= 3, "calibrateFromBoards",
                  "needs at least 3 views, got " + std::to_string(views.size()));
  detail::require(imageSize.width > 0 && imageSize.height > 0, "calibrateFromBoards",
                  "the image size must be positive");
  const std::vector<cv::Point3f> pts = boardPoints(board);
  for (std::size_t i = 0; i < views.size(); i++) {
    detail::require(views[i].size() == pts.size(), "calibrateFromBoards",
                    "view " + std::to_string(i) + " has " + std::to_string(views[i].size()) +
                        " corners; the board has " + std::to_string(pts.size()));
  }

  // The starting matrix only fixes the ratio of the two focal lengths, at 1:
  // without CALIB_USE_INTRINSIC_GUESS the values themselves are estimated.
  cv::Mat k = cv::Mat::eye(3, 3, CV_64F);
  k.at<double>(0, 2) = imageSize.width / 2.0;
  k.at<double>(1, 2) = imageSize.height / 2.0;
  cv::Mat d;
  std::vector<cv::Mat> rvecs, tvecs;
  const std::vector<std::vector<cv::Point3f>> world(views.size(), pts);
  const double rms = cv::calibrateCamera(world, views, imageSize, k, d, rvecs, tvecs,
                                         cv::CALIB_FIX_ASPECT_RATIO);

  BoardCalibration result;
  result.camera.cameraMatrix = cv::Matx33d(k);
  d = d.reshape(1, 1);
  result.camera.distortion.assign(d.ptr<double>(), d.ptr<double>() + d.cols);
  result.camera.imageSize = imageSize;
  result.camera.reprojectionError = rms;
  result.camera.views = static_cast<int>(views.size());
  for (std::size_t i = 0; i < views.size(); i++) {
    const Pose p{cv::Vec3d(rvecs[i]), cv::Vec3d(tvecs[i])};
    result.poses.push_back(p);
    result.viewErrors.push_back(reprojectionError(pts, views[i], p, result.camera));
  }
  return result;
}

// ---------------------------------------------------------------------------
// The target image on screen
// ---------------------------------------------------------------------------

std::vector<cv::Point3f> PlaneRect::corners() const {
  const float l = static_cast<float>(left), t = static_cast<float>(top);
  const float r = static_cast<float>(right), b = static_cast<float>(bottom);
  return {{l, t, 0.0f}, {r, t, 0.0f}, {r, b, 0.0f}, {l, b, 0.0f}};
}

cv::Size boardImageSize() { return {1830, 1330}; }

PlaneRect boardImageSheet() {
  // Measured from the image: squares of 166.25 pixels, the first inner corner
  // at pixel (184, 184), which leaves a thin margin top and left and almost a
  // whole square right and bottom.
  const double square = 166.25, first = 184.0;
  const cv::Size size = boardImageSize();
  return {-first / square, first / square, (size.width - first) / square,
          -(size.height - first) / square};
}

// ---------------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------------

namespace {

// Projects points and reports, for each, whether it is in front of the
// camera; projectPoints happily returns a pixel for a point behind it.
struct Projected {
  std::vector<cv::Point2f> px;
  std::vector<bool> inFront;
};

Projected projectWithDepth(const std::vector<cv::Point3f>& world, const Pose& pose,
                           const CameraCalibration& calibration) {
  Projected out;
  out.px = projectPoints(world, pose, calibration);
  cv::Matx33d r;
  cv::Rodrigues(pose.rvec, r);
  for (const cv::Point3f& p : world) {
    out.inFront.push_back(detail::cameraDepth(r, pose.tvec, p) > detail::kNearPlane);
  }
  return out;
}

void putLabel(cv::Mat& img, const std::string& text, cv::Point at, const cv::Scalar& colour) {
  cv::putText(img, text, at, cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 0), 4, cv::LINE_AA);
  cv::putText(img, text, at, cv::FONT_HERSHEY_SIMPLEX, 0.7, colour, 2, cv::LINE_AA);
}

}  // namespace

void drawAxes(cv::Mat& img, const Pose& pose, const CameraCalibration& calibration,
              double length) {
  detail::requireType(img, CV_8UC3, "drawAxes");
  detail::require(length > 0.0, "drawAxes", "the length must be positive");
  const float l = static_cast<float>(length);
  const Projected q =
      projectWithDepth({{0, 0, 0}, {l, 0, 0}, {0, l, 0}, {0, 0, l}}, pose, calibration);
  for (bool front : q.inFront) {
    if (!front) return;
  }

  const cv::Scalar colour[3] = {cv::Scalar(0, 0, 255), cv::Scalar(0, 200, 0),
                                cv::Scalar(255, 90, 0)};
  const char* const label[3] = {"X", "Y", "Z"};
  for (int i = 0; i < 3; i++) {
    cv::arrowedLine(img, q.px[0], q.px[i + 1], colour[i], 3, cv::LINE_AA, 0, 0.15);
    putLabel(img, label[i],
             cv::Point(cvRound(q.px[i + 1].x) + 6, cvRound(q.px[i + 1].y) - 6), colour[i]);
  }
  cv::circle(img, q.px[0], 5, cv::Scalar(255, 255, 255), -1, cv::LINE_AA);
}

void drawWireBox(cv::Mat& img, const Pose& pose, const CameraCalibration& calibration,
                 const cv::Point3d& low, const cv::Point3d& high, const cv::Scalar& colour,
                 int thickness) {
  detail::requireType(img, CV_8UC3, "drawWireBox");
  std::vector<cv::Point3f> v;
  for (int i = 0; i < 8; i++) {
    v.emplace_back(static_cast<float>(i & 1 ? high.x : low.x),
                   static_cast<float>(i & 2 ? high.y : low.y),
                   static_cast<float>(i & 4 ? high.z : low.z));
  }
  const Projected q = projectWithDepth(v, pose, calibration);
  // Corner i and corner i ^ bit differ in one coordinate: those are the edges.
  for (int i = 0; i < 8; i++) {
    for (int bit = 1; bit < 8; bit <<= 1) {
      const int j = i ^ bit;
      if (j < i || !q.inFront[i] || !q.inFront[j]) continue;
      cv::line(img, q.px[i], q.px[j], colour, thickness, cv::LINE_AA);
    }
  }
}

void drawOutline(cv::Mat& img, const Pose& pose, const CameraCalibration& calibration,
                 const std::vector<cv::Point3f>& corners, const cv::Scalar& colour,
                 int thickness) {
  detail::requireType(img, CV_8UC3, "drawOutline");
  const Projected q = projectWithDepth(corners, pose, calibration);
  for (std::size_t i = 0; i < corners.size(); i++) {
    const std::size_t j = (i + 1) % corners.size();
    if (!q.inFront[i] || !q.inFront[j]) continue;
    cv::line(img, q.px[i], q.px[j], colour, thickness, cv::LINE_AA);
  }
}

}  // namespace deskscope
