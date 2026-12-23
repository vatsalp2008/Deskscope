// ArUco markers: found in a rendered view with the right id and pose. Builds
// without ArUco support check that the functions say so instead, and skip the
// rest.

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "deskscope/markers.h"
#include "synthetic_camera.h"

namespace ds = deskscope;

namespace {

constexpr int kMarkerPx = 240;  // pixels per marker side in the textures

// Markers side by side on white, one unit (one marker side) apart centre to
// centre plus a gap, with the first marker's centre at the world origin.
synthetic::PlaneTexture markerSheet(const std::vector<int>& ids) {
  const int margin = kMarkerPx / 2, step = kMarkerPx + margin;
  cv::Mat sheet(kMarkerPx + 2 * margin, static_cast<int>(ids.size()) * step + margin, CV_8UC1,
                cv::Scalar(255));
  for (std::size_t i = 0; i < ids.size(); i++) {
    ds::markerImage(ids[i], kMarkerPx)
        .copyTo(sheet(cv::Rect(margin + static_cast<int>(i) * step, margin, kMarkerPx, kMarkerPx)));
  }
  // Marker side = one unit. The first marker's outer edge starts at pixel
  // boundary margin - 0.5, so its centre is half a side further on.
  const double s = 1.0 / kMarkerPx;
  const double cx = margin - 0.5 + kMarkerPx / 2.0, cy = cx;
  return {sheet, cv::Matx33d(s, 0, -cx * s, 0, -s, cy * s, 0, 0, 1)};
}

}  // namespace

TEST(Markers, BackendMatchesAvailability) {
  EXPECT_EQ(ds::markersAvailable(), std::string(ds::markerBackend()) != "none");
  if (!ds::markersAvailable()) {
    const cv::Mat img(100, 100, CV_8UC1, cv::Scalar(255));
    EXPECT_THROW(ds::detectMarkers(img, synthetic::testCamera()), std::runtime_error);
    EXPECT_THROW(ds::markerImage(0, 100), std::runtime_error);
  }
}

TEST(Markers, CornersInDetectionOrder) {
  const std::vector<cv::Point3f> c = ds::markerCorners();
  ASSERT_EQ(c.size(), 4u);
  EXPECT_EQ(c[0], cv::Point3f(-0.5f, 0.5f, 0.0f));  // top-left
  EXPECT_EQ(c[2], cv::Point3f(0.5f, -0.5f, 0.0f));  // bottom-right
}

TEST(Markers, FoundWithTheirIdAndPose) {
  if (!ds::markersAvailable()) GTEST_SKIP() << "built without ArUco support";
  const ds::CameraCalibration cam = synthetic::testCamera();
  const ds::Pose truth = synthetic::lookAt({0, 0, 0}, 4.0, 25, -15, 10);
  const cv::Mat img = synthetic::render(markerSheet({2}), cam, truth, cv::Scalar(255, 255, 255));

  const std::vector<ds::MarkerDetection> found = ds::detectMarkers(img, cam);
  ASSERT_EQ(found.size(), 1u);
  EXPECT_EQ(found[0].id, 2);
  const std::vector<cv::Point2f> expected = ds::projectPoints(ds::markerCorners(), truth, cam);
  for (int i = 0; i < 4; i++) {
    SCOPED_TRACE(i);
    EXPECT_LT(cv::norm(found[0].corners[i] - expected[i]), 0.5);
  }
  EXPECT_LT(synthetic::rotationAngleDeg(found[0].pose.rvec, truth.rvec), 1.5);
  EXPECT_LT(cv::norm(found[0].pose.tvec - truth.tvec), 0.02 * cv::norm(truth.tvec));
  EXPECT_LT(found[0].error, 0.5);
}

TEST(Markers, SeveralAtOnceFarthestFirst) {
  if (!ds::markersAvailable()) GTEST_SKIP() << "built without ArUco support";
  const ds::CameraCalibration cam = synthetic::testCamera();
  // Turned about y so the second marker, to the right, is farther away.
  const ds::Pose pose = synthetic::lookAt({0.75, 0, 0}, 5.0, 0, -35, 0);
  const cv::Mat img = synthetic::render(markerSheet({0, 1}), cam, pose, cv::Scalar(255, 255, 255));

  const std::vector<ds::MarkerDetection> found = ds::detectMarkers(img, cam);
  ASSERT_EQ(found.size(), 2u);
  EXPECT_EQ(found[0].id, 1);
  EXPECT_EQ(found[1].id, 0);
  EXPECT_GT(cv::norm(found[0].pose.tvec), cv::norm(found[1].pose.tvec));
}

TEST(Markers, IdsBeyondTheCountAreDropped) {
  if (!ds::markersAvailable()) GTEST_SKIP() << "built without ArUco support";
  const ds::CameraCalibration cam = synthetic::testCamera();
  const ds::Pose pose = synthetic::lookAt({0, 0, 0}, 4.0, 10, 10, 0);
  const cv::Mat img = synthetic::render(markerSheet({5}), cam, pose, cv::Scalar(255, 255, 255));
  EXPECT_TRUE(ds::detectMarkers(img, cam, 4).empty());
  EXPECT_EQ(ds::detectMarkers(img, cam, 6).size(), 1u);
}

TEST(Markers, RejectsBadInput) {
  const cv::Mat img(100, 100, CV_8UC1, cv::Scalar(255));
  EXPECT_THROW(ds::detectMarkers(cv::Mat(), synthetic::testCamera()), std::invalid_argument);
  EXPECT_THROW(ds::detectMarkers(img, synthetic::testCamera(), 0), std::invalid_argument);
  EXPECT_THROW(ds::markerImage(50, 100), std::invalid_argument);
}
