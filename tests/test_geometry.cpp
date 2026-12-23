// Geometry: the checkerboard, calibration against a camera with known
// numbers, pose round trips, saving and loading, and drawing.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include "deskscope/geometry.h"
#include "synthetic_camera.h"

namespace ds = deskscope;

namespace {

// A file in the system's temporary folder, removed when the test ends.
class TempFile {
 public:
  explicit TempFile(const std::string& name)
      : path_((std::filesystem::temp_directory_path() / ("deskscope_test_" + name)).string()) {}
  ~TempFile() { std::filesystem::remove(path_); }
  const std::string& path() const { return path_; }

 private:
  std::string path_;
};

// Pixels that differ between two images.
int changedPixels(const cv::Mat& a, const cv::Mat& b) {
  cv::Mat d, grey;
  cv::absdiff(a, b, d);
  cv::cvtColor(d, grey, cv::COLOR_BGR2GRAY);
  return cv::countNonZero(grey);
}

// Views of the board spread over the frame at varied tilts, as a careful
// calibration session would take them.
std::vector<ds::Pose> calibrationPoses() {
  const cv::Point3d middle(4.0, -2.5, 0.0);  // the middle of the 9 x 6 inner corners
  // distance, tilt about x and y, roll, then a sideways slide
  const double views[12][6] = {
      {15, 0, 0, 0, 0, 0},      {14, 25, 0, 5, 0, 0},     {14, -25, 0, -5, 0, 0},
      {15, 0, 28, 0, 0, 0},     {15, 0, -28, 3, 0, 0},    {16, 20, 20, 10, 0, 0},
      {16, -20, -20, -10, 0, 0}, {17, 15, -22, 0, -2, -1.5}, {17, -15, 22, 0, 2, 1.5},
      {18, 10, 10, 20, 2.5, -2}, {18, -10, 10, -20, -2.5, 2}, {13, 30, -10, 0, 0, 0},
  };
  std::vector<ds::Pose> poses;
  for (const auto& v : views) {
    poses.push_back(synthetic::lookAt(middle, v[0], v[1], v[2], v[3], v[4], v[5]));
  }
  return poses;
}

}  // namespace

// ---------------------------------------------------------------------------
// The checkerboard
// ---------------------------------------------------------------------------

TEST(Board, PointsRunRowByRowFromTheOrigin) {
  const std::vector<cv::Point3f> p = ds::boardPoints(ds::BoardSpec{});
  ASSERT_EQ(p.size(), 54u);
  EXPECT_EQ(p[0], cv::Point3f(0, 0, 0));
  EXPECT_EQ(p[1], cv::Point3f(1, 0, 0));
  EXPECT_EQ(p[9], cv::Point3f(0, -1, 0));
  EXPECT_EQ(p[53], cv::Point3f(8, -5, 0));

  const std::vector<cv::Point3f> scaled = ds::boardPoints(ds::BoardSpec{{9, 6}, 2.5});
  EXPECT_EQ(scaled[53], cv::Point3f(20, -12.5f, 0));
}

TEST(Board, OutlineIsOneSquareBeyondTheInnerCorners) {
  const std::vector<cv::Point3f> o = ds::boardOutline(ds::BoardSpec{});
  ASSERT_EQ(o.size(), 4u);
  EXPECT_EQ(o[0], cv::Point3f(-1, 1, 0));
  EXPECT_EQ(o[2], cv::Point3f(9, -6, 0));
}

TEST(Board, CornersFoundToSubPixelAccuracy) {
  const ds::CameraCalibration cam = synthetic::testCamera();
  const ds::Pose pose = synthetic::lookAt({4.0, -2.5, 0.0}, 14, 20, -15, 8);
  const cv::Mat img = synthetic::render(synthetic::checkerboardTexture(), cam, pose);

  const auto corners = ds::findBoardCorners(img, {9, 6});
  ASSERT_TRUE(corners.has_value());
  const std::vector<cv::Point2f> truth =
      ds::projectPoints(ds::boardPoints(ds::BoardSpec{}), pose, cam);
  ASSERT_EQ(corners->size(), truth.size());
  double worst = 0.0;
  for (std::size_t i = 0; i < truth.size(); i++) {
    worst = std::max(worst, static_cast<double>(cv::norm((*corners)[i] - truth[i])));
  }
  // In order (the first detected corner is the world origin) and close.
  EXPECT_LT(worst, 0.25);
}

TEST(Board, FoundInFramesWiderThanTheDetectionSize) {
  // Large frames are searched at reduced size and refined at full size.
  ds::CameraCalibration cam = synthetic::testCamera(false);
  cam = ds::scaleCalibration(cam, {1280, 960});
  const ds::Pose pose = synthetic::lookAt({4.0, -2.5, 0.0}, 14, -15, 10, -5);
  const cv::Mat img = synthetic::render(synthetic::checkerboardTexture({9, 6}, 80), cam, pose);

  const auto corners = ds::findBoardCorners(img, {9, 6});
  ASSERT_TRUE(corners.has_value());
  const std::vector<cv::Point2f> truth =
      ds::projectPoints(ds::boardPoints(ds::BoardSpec{}), pose, cam);
  EXPECT_LT(cv::norm((*corners)[0] - truth[0]), 0.3);
  EXPECT_LT(cv::norm((*corners)[53] - truth[53]), 0.3);
}

TEST(Board, NotFoundWhereThereIsNone) {
  const cv::Mat blank(480, 640, CV_8UC3, cv::Scalar(128, 128, 128));
  EXPECT_FALSE(ds::findBoardCorners(blank, {9, 6}).has_value());
}

TEST(Board, RejectsBadInput) {
  EXPECT_THROW(ds::findBoardCorners(cv::Mat(), {9, 6}), std::invalid_argument);
  EXPECT_THROW(ds::findBoardCorners(cv::Mat(10, 10, CV_32F), {9, 6}), std::invalid_argument);
  EXPECT_THROW(ds::boardPoints(ds::BoardSpec{{1, 6}, 1.0}), std::invalid_argument);
  EXPECT_THROW(ds::boardPoints(ds::BoardSpec{{9, 6}, 0.0}), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// Calibration
// ---------------------------------------------------------------------------

TEST(Calibration, RecoversAKnownCamera) {
  const ds::CameraCalibration truth = synthetic::testCamera();
  const synthetic::PlaneTexture board = synthetic::checkerboardTexture();
  const std::vector<ds::Pose> poses = calibrationPoses();

  std::vector<std::vector<cv::Point2f>> views;
  for (const ds::Pose& p : poses) {
    const auto corners = ds::findBoardCorners(synthetic::render(board, truth, p), {9, 6});
    ASSERT_TRUE(corners.has_value());
    views.push_back(*corners);
  }

  const ds::BoardCalibration result =
      ds::calibrateFromBoards(views, ds::BoardSpec{}, truth.imageSize);
  const ds::CameraCalibration& cam = result.camera;
  EXPECT_NEAR(cam.cameraMatrix(0, 0), 600.0, 3.0);  // within half a percent
  EXPECT_EQ(cam.cameraMatrix(0, 0), cam.cameraMatrix(1, 1));  // square pixels
  EXPECT_NEAR(cam.cameraMatrix(0, 2), 322.0, 2.0);
  EXPECT_NEAR(cam.cameraMatrix(1, 2), 236.0, 2.0);
  ASSERT_EQ(cam.distortion.size(), 5u);
  EXPECT_NEAR(cam.distortion[0], -0.12, 0.03);
  EXPECT_LT(cam.reprojectionError, 0.2);
  EXPECT_EQ(cam.views, static_cast<int>(poses.size()));
  EXPECT_EQ(cam.imageSize, truth.imageSize);

  // Each view's board pose comes back too.
  ASSERT_EQ(result.poses.size(), poses.size());
  ASSERT_EQ(result.viewErrors.size(), poses.size());
  for (std::size_t i = 0; i < poses.size(); i++) {
    SCOPED_TRACE(i);
    EXPECT_LT(synthetic::rotationAngleDeg(result.poses[i].rvec, poses[i].rvec), 0.5);
    EXPECT_LT(cv::norm(result.poses[i].tvec - poses[i].tvec), 0.01 * cv::norm(poses[i].tvec));
  }
}

TEST(Calibration, NeedsEnoughViewsOfTheRightBoard) {
  const std::vector<cv::Point2f> view(54, cv::Point2f(1, 1));
  EXPECT_THROW(ds::calibrateFromBoards({view, view}, ds::BoardSpec{}, {640, 480}),
               std::invalid_argument);
  const std::vector<cv::Point2f> wrong(40, cv::Point2f(1, 1));
  EXPECT_THROW(ds::calibrateFromBoards({view, view, wrong}, ds::BoardSpec{}, {640, 480}),
               std::invalid_argument);
}

TEST(Calibration, SavesAndLoads) {
  ds::CameraCalibration c = synthetic::testCamera();
  c.reprojectionError = 0.2176;
  c.views = 38;
  const TempFile file("calibration.yml");
  ds::saveCalibration(file.path(), c);
  const ds::CameraCalibration back = ds::loadCalibration(file.path());

  for (int i = 0; i < 9; i++) EXPECT_DOUBLE_EQ(back.cameraMatrix.val[i], c.cameraMatrix.val[i]);
  ASSERT_EQ(back.distortion.size(), c.distortion.size());
  for (std::size_t i = 0; i < c.distortion.size(); i++) {
    EXPECT_DOUBLE_EQ(back.distortion[i], c.distortion[i]);
  }
  EXPECT_EQ(back.imageSize, c.imageSize);
  EXPECT_DOUBLE_EQ(back.reprojectionError, c.reprojectionError);
  EXPECT_EQ(back.views, c.views);
}

TEST(Calibration, NoDistortionIsSavedAsZeros) {
  const TempFile file("pinhole.yml");
  ds::saveCalibration(file.path(), synthetic::testCamera(false));
  const ds::CameraCalibration back = ds::loadCalibration(file.path());
  EXPECT_EQ(back.distortion, std::vector<double>(5, 0.0));
}

TEST(Calibration, LoadsAFileWithExtraFields) {
  // The layout of calibrations saved with the pose of every view and notes
  // about the camera; only the fields that matter are read.
  const TempFile file("stored.yml");
  {
    std::ofstream out(file.path());
    out << "%YAML:1.0\n---\n"
           "camera: phone\n"
           "calibrated: \"2026-11-11 01:13\"\n"
           "image_width: 1280\n"
           "image_height: 720\n"
           "camera_matrix: !!opencv-matrix\n"
           "   rows: 3\n   cols: 3\n   dt: d\n"
           "   data: [ 1457.37, 0., 642.73, 0., 1457.37, 358.76, 0., 0., 1. ]\n"
           "distortion_coefficients: !!opencv-matrix\n"
           "   rows: 1\n   cols: 5\n   dt: d\n"
           "   data: [ -0.122, 1.314, -0.0007, -0.0003, -4.232 ]\n"
           "reprojection_error: 0.2176\n"
           "views: 38\n"
           "rotations:\n"
           "   - !!opencv-matrix\n      rows: 3\n      cols: 1\n      dt: d\n"
           "      data: [ -3.05, -0.016, 0.035 ]\n";
  }
  const ds::CameraCalibration c = ds::loadCalibration(file.path());
  EXPECT_DOUBLE_EQ(c.cameraMatrix(0, 0), 1457.37);
  EXPECT_DOUBLE_EQ(c.cameraMatrix(1, 2), 358.76);
  ASSERT_EQ(c.distortion.size(), 5u);
  EXPECT_DOUBLE_EQ(c.distortion[4], -4.232);
  EXPECT_EQ(c.imageSize, cv::Size(1280, 720));
  EXPECT_DOUBLE_EQ(c.reprojectionError, 0.2176);
  EXPECT_EQ(c.views, 38);
}

TEST(Calibration, MissingOrIncompleteFilesThrow) {
  EXPECT_THROW(ds::loadCalibration("/nonexistent/deskscope/calibration.yml"), std::runtime_error);
  const TempFile file("incomplete.yml");
  {
    std::ofstream out(file.path());
    out << "%YAML:1.0\n---\nimage_width: 640\nimage_height: 480\n";
  }
  EXPECT_THROW(ds::loadCalibration(file.path()), std::runtime_error);
}

TEST(Calibration, ScalesToAnotherSizeOfTheSameShape) {
  ds::CameraCalibration c;
  c.cameraMatrix = cv::Matx33d(1000, 0, 639.5, 0, 1000, 359.5, 0, 0, 1);
  c.imageSize = {1280, 720};
  const ds::CameraCalibration big = ds::scaleCalibration(c, {1920, 1080});
  EXPECT_DOUBLE_EQ(big.cameraMatrix(0, 0), 1500.0);
  EXPECT_DOUBLE_EQ(big.cameraMatrix(1, 1), 1500.0);
  // The exact centre of a 1280-wide image is the exact centre of a 1920-wide one.
  EXPECT_DOUBLE_EQ(big.cameraMatrix(0, 2), 959.5);
  EXPECT_DOUBLE_EQ(big.cameraMatrix(1, 2), 539.5);
  EXPECT_EQ(big.imageSize, cv::Size(1920, 1080));

  EXPECT_THROW(ds::scaleCalibration(c, {640, 480}), std::invalid_argument);
}

TEST(Calibration, FieldOfView) {
  ds::CameraCalibration c;
  c.cameraMatrix = cv::Matx33d(320, 0, 320, 0, 320, 240, 0, 0, 1);
  c.imageSize = {640, 480};
  const cv::Vec2d fov = ds::fieldOfView(c);
  EXPECT_NEAR(fov[0], 90.0, 1e-9);
  EXPECT_NEAR(fov[1], 2.0 * std::atan(0.75) * 180.0 / CV_PI, 1e-9);
}

// ---------------------------------------------------------------------------
// Pose
// ---------------------------------------------------------------------------

TEST(Pose, RoundTripsThroughProjection) {
  const ds::CameraCalibration cam = synthetic::testCamera();
  const std::vector<cv::Point3f> world = ds::boardPoints(ds::BoardSpec{});
  for (const ds::Pose& truth : calibrationPoses()) {
    const std::vector<cv::Point2f> image = ds::projectPoints(world, truth, cam);
    const auto pose = ds::solvePose(world, image, cam);
    ASSERT_TRUE(pose.has_value());
    EXPECT_LT(synthetic::rotationAngleDeg(pose->rvec, truth.rvec), 1e-3);
    EXPECT_LT(cv::norm(pose->tvec - truth.tvec), 1e-3);
    EXPECT_LT(ds::reprojectionError(world, image, *pose, cam), 1e-3);
  }
}

TEST(Pose, FromARenderedBoard) {
  const ds::CameraCalibration cam = synthetic::testCamera();
  const ds::Pose truth = synthetic::lookAt({4.0, -2.5, 0.0}, 15, -22, 18, 12, 1.0, -0.5);
  const cv::Mat img = synthetic::render(synthetic::checkerboardTexture(), cam, truth);

  const auto corners = ds::findBoardCorners(img, {9, 6});
  ASSERT_TRUE(corners.has_value());
  const std::vector<cv::Point3f> world = ds::boardPoints(ds::BoardSpec{});
  const auto pose = ds::solvePose(world, *corners, cam);
  ASSERT_TRUE(pose.has_value());
  EXPECT_LT(synthetic::rotationAngleDeg(pose->rvec, truth.rvec), 0.2);
  EXPECT_LT(cv::norm(pose->tvec - truth.tvec), 0.005 * cv::norm(truth.tvec));
  EXPECT_LT(ds::reprojectionError(world, *corners, *pose, cam), 0.15);
}

TEST(Pose, CameraPositionIsWhereTheCameraLooksFrom) {
  // Looking straight at the board's middle from 12 squares away puts the
  // camera 12 squares above that point.
  const ds::Pose pose = synthetic::lookAt({4.0, -2.5, 0.0}, 12);
  const cv::Vec3d c = ds::cameraPosition(pose);
  EXPECT_NEAR(c[0], 4.0, 1e-9);
  EXPECT_NEAR(c[1], -2.5, 1e-9);
  EXPECT_NEAR(c[2], 12.0, 1e-9);
}

TEST(Pose, RejectsMismatchedPoints) {
  const ds::CameraCalibration cam = synthetic::testCamera();
  const std::vector<cv::Point3f> world(4, cv::Point3f(0, 0, 0));
  const std::vector<cv::Point2f> image(3, cv::Point2f(0, 0));
  EXPECT_THROW(ds::solvePose(world, image, cam), std::invalid_argument);
  EXPECT_THROW(ds::reprojectionError(world, image, ds::Pose{}, cam), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------------

TEST(Drawing, AxesBoxAndOutlineLandOnTheImage) {
  const ds::CameraCalibration cam = synthetic::testCamera();
  const ds::Pose pose = synthetic::lookAt({4.0, -2.5, 0.0}, 15, 30, 0, 0);
  const cv::Mat blank(480, 640, CV_8UC3, cv::Scalar(90, 90, 90));

  cv::Mat img = blank.clone();
  ds::drawAxes(img, pose, cam, 3.0);
  EXPECT_GT(changedPixels(img, blank), 300);

  img = blank.clone();
  ds::drawWireBox(img, pose, cam, {1, -4, 0}, {3, -2, 2}, cv::Scalar(0, 255, 255));
  EXPECT_GT(changedPixels(img, blank), 300);

  img = blank.clone();
  ds::drawOutline(img, pose, cam, ds::boardOutline(ds::BoardSpec{}), cv::Scalar(0, 255, 0));
  EXPECT_GT(changedPixels(img, blank), 300);
}

TEST(Drawing, NothingBehindTheCamera) {
  const ds::CameraCalibration cam = synthetic::testCamera();
  ds::Pose behind = synthetic::lookAt({0, 0, 0}, 10);
  behind.tvec[2] = -10.0;  // the board is behind the camera
  const cv::Mat blank(480, 640, CV_8UC3, cv::Scalar(90, 90, 90));
  cv::Mat img = blank.clone();
  ds::drawAxes(img, behind, cam, 3.0);
  ds::drawWireBox(img, behind, cam, {0, 0, 0}, {1, 1, 1}, cv::Scalar(0, 255, 255));
  ds::drawOutline(img, behind, cam, ds::boardOutline(ds::BoardSpec{}), cv::Scalar(0, 255, 0));
  EXPECT_EQ(changedPixels(img, blank), 0);
}

TEST(Drawing, BoardImageSheetFramesTheBoard) {
  const ds::PlaneRect sheet = ds::boardImageSheet();
  // The sheet reaches past the outer squares on every side, a little on the
  // top and left, almost a square on the right and bottom.
  EXPECT_LT(sheet.left, 0.0);
  EXPECT_GT(sheet.top, 0.0);
  EXPECT_GT(sheet.right, 9.0);
  EXPECT_LT(sheet.bottom, -6.0);
  // Its proportions are the image's.
  const cv::Size size = ds::boardImageSize();
  EXPECT_NEAR((sheet.right - sheet.left) / (sheet.top - sheet.bottom),
              static_cast<double>(size.width) / size.height, 1e-9);
}
