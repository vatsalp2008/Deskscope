// The virtual scene: built the same way at every moment, animated, and drawn
// solid or as lines without throwing, and not at all from behind.

#include <gtest/gtest.h>

#include <stdexcept>

#include <opencv2/imgproc.hpp>

#include "deskscope/ar_scene.h"
#include "synthetic_camera.h"

namespace ds = deskscope;

namespace {

int changedPixels(const cv::Mat& a, const cv::Mat& b) {
  cv::Mat d, grey;
  cv::absdiff(a, b, d);
  cv::cvtColor(d, grey, cv::COLOR_BGR2GRAY);
  return cv::countNonZero(grey);
}

// Looking down at the board's middle from the front, as a person at a desk
// would.
ds::Pose deskView() { return synthetic::lookAt({4.0, -2.5, 0.0}, 18, 45, 0, 0); }

}  // namespace

TEST(Scene, AnimatesWithoutChangingShape) {
  const ds::Mesh a = ds::buildScene(0.0), b = ds::buildScene(2.5);
  ASSERT_FALSE(a.faces.empty());
  EXPECT_EQ(a.vertices.size(), b.vertices.size());
  EXPECT_EQ(a.faces.size(), b.faces.size());
  EXPECT_EQ(a.segments.size(), b.segments.size());

  // The sails turn and the balloon drifts, so some vertices move; the house
  // and trees do not, so most stay put.
  std::size_t moved = 0;
  for (std::size_t i = 0; i < a.vertices.size(); i++) {
    if (cv::norm(a.vertices[i] - b.vertices[i]) > 1e-9) moved++;
  }
  EXPECT_GT(moved, 0u);
  EXPECT_LT(moved, a.vertices.size());
}

TEST(Scene, StandsOnTheBoard) {
  const ds::Mesh m = ds::buildScene(1.0);
  for (const cv::Vec3d& v : m.vertices) {
    EXPECT_GE(v[2], -1e-9);  // nothing below the board
    EXPECT_GT(v[0], -2.0);   // nothing far off its edges
    EXPECT_LT(v[0], 10.0);
  }
}

TEST(Scene, PiecesAreCentredForAMarker) {
  for (int piece = 0; piece < 4; piece++) {
    SCOPED_TRACE(piece);
    const ds::Mesh m = ds::buildPiece(piece, 0.0);
    ASSERT_FALSE(m.faces.empty());
    cv::Vec3d lo(1e9, 1e9, 1e9), hi(-1e9, -1e9, -1e9);
    for (const cv::Vec3d& v : m.vertices) {
      for (int k = 0; k < 3; k++) {
        lo[k] = std::min(lo[k], v[k]);
        hi[k] = std::max(hi[k], v[k]);
      }
    }
    // On or above its marker, and centred on it to within a marker side.
    EXPECT_GE(lo[2], -1e-9);
    EXPECT_LT(std::abs((lo[0] + hi[0]) / 2), 0.5);
    EXPECT_LT(std::abs((lo[1] + hi[1]) / 2), 0.5);
  }
  EXPECT_EQ(ds::buildPiece(5, 0.0).faces.size(), ds::buildPiece(1, 0.0).faces.size());
}

TEST(Scene, DrawsSolidWithShadowsAndAsLines) {
  const ds::CameraCalibration cam = synthetic::testCamera();
  const cv::Mat blank(480, 640, CV_8UC3, cv::Scalar(200, 200, 200));
  const ds::Mesh mesh = ds::buildScene(1.0);

  cv::Mat solid = blank.clone();
  EXPECT_NO_THROW(ds::drawMesh(solid, mesh, deskView(), cam, ds::RenderStyle::Solid));
  const int filled = changedPixels(solid, blank);
  EXPECT_GT(filled, 640 * 480 / 20);

  // Shadows darken the board without colouring it: somewhere the pixel stays
  // grey but gets darker.
  int shadowed = 0;
  for (int y = 0; y < solid.rows; y++) {
    for (int x = 0; x < solid.cols; x++) {
      const cv::Vec3b p = solid.at<cv::Vec3b>(y, x);
      if (p[0] == p[1] && p[1] == p[2] && p[0] < 200 && p[0] > 100) shadowed++;
    }
  }
  EXPECT_GT(shadowed, 500);

  cv::Mat lines = blank.clone();
  EXPECT_NO_THROW(ds::drawMesh(lines, mesh, deskView(), cam, ds::RenderStyle::Wireframe));
  const int drawn = changedPixels(lines, blank);
  EXPECT_GT(drawn, 1000);
  EXPECT_LT(drawn, filled);
}

TEST(Scene, DrawsEachPieceOnAMarker) {
  const ds::CameraCalibration cam = synthetic::testCamera();
  const cv::Mat blank(480, 640, CV_8UC3, cv::Scalar(200, 200, 200));
  for (int piece = 0; piece < 4; piece++) {
    cv::Mat img = blank.clone();
    ds::drawMesh(img, ds::buildPiece(piece, 0.5), synthetic::lookAt({0, 0, 0}, 4, 40, 0, 0), cam);
    EXPECT_GT(changedPixels(img, blank), 500) << "piece " << piece;
  }
}

TEST(Scene, NothingFromBehindTheCamera) {
  const ds::CameraCalibration cam = synthetic::testCamera();
  ds::Pose behind = deskView();
  behind.tvec = -behind.tvec;
  const cv::Mat blank(480, 640, CV_8UC3, cv::Scalar(200, 200, 200));
  cv::Mat img = blank.clone();
  EXPECT_NO_THROW(ds::drawMesh(img, ds::buildScene(0.0), behind, cam));
  EXPECT_EQ(changedPixels(img, blank), 0);
}

TEST(Scene, DrawsTheSameWithItsDepth) {
  const ds::CameraCalibration cam = synthetic::testCamera();
  const cv::Mat blank(480, 640, CV_8UC3, cv::Scalar(200, 200, 200));
  for (const ds::RenderStyle style : {ds::RenderStyle::Solid, ds::RenderStyle::Wireframe}) {
    cv::Mat plain = blank.clone(), withDepth = blank.clone(), depth;
    ds::drawMesh(plain, ds::buildScene(1.0), deskView(), cam, style);
    ds::drawMesh(withDepth, ds::buildScene(1.0), deskView(), cam, style, &depth);
    EXPECT_EQ(changedPixels(plain, withDepth), 0);
    ASSERT_EQ(depth.type(), CV_32FC1);
    EXPECT_GT(cv::countNonZero(depth), 1000);
  }
}

TEST(Scene, WritesTheDepthOfWhatItDraws) {
  // A flat square floating 2 units above the board, seen from above.
  const ds::CameraCalibration cam = synthetic::testCamera(false);
  const ds::Pose pose = synthetic::lookAt({0, 0, 0}, 12, 30, 10);
  ds::Mesh square;
  square.face({{-1, -1, 2}, {1, -1, 2}, {1, 1, 2}, {-1, 1, 2}}, cv::Scalar(0, 0, 255));

  cv::Mat img(480, 640, CV_8UC3, cv::Scalar(200, 200, 200)), depth;
  ds::drawMesh(img, square, pose, cam, ds::RenderStyle::Solid, &depth);

  // Where its points land, the layer holds their 1/Z.
  cv::Matx33d r;
  cv::Rodrigues(pose.rvec, r);
  const std::vector<cv::Point3f> on{{0, 0, 2}, {0.6f, -0.5f, 2}, {-0.7f, 0.4f, 2}};
  const std::vector<cv::Point2f> px = ds::projectPoints(on, pose, cam);
  for (std::size_t i = 0; i < on.size(); i++) {
    const cv::Vec3d c = r * cv::Vec3d(on[i].x, on[i].y, on[i].z) + pose.tvec;
    EXPECT_NEAR(depth.at<float>(cvRound(px[i].y), cvRound(px[i].x)), 1.0 / c[2], 2e-3 / c[2]);
  }
  // Nothing elsewhere.
  EXPECT_EQ(depth.at<float>(5, 5), 0.0f);
  EXPECT_EQ(depth.at<float>(470, 630), 0.0f);

  // An empty layer of the wrong kind is refused, a filled one is drawn over.
  cv::Mat wrong(480, 640, CV_8UC1, cv::Scalar(0));
  EXPECT_THROW(ds::drawMesh(img, square, pose, cam, ds::RenderStyle::Solid, &wrong),
               std::invalid_argument);
  cv::Mat earlier(480, 640, CV_32FC1, cv::Scalar(0.5));
  ds::drawMesh(img, square, pose, cam, ds::RenderStyle::Solid, &earlier);
  EXPECT_EQ(earlier.at<float>(5, 5), 0.5f);
  EXPECT_LT(earlier.at<float>(cvRound(px[0].y), cvRound(px[0].x)), 0.5f);
}

TEST(Scene, NeedsAColourImage) {
  cv::Mat grey(480, 640, CV_8UC1, cv::Scalar(0));
  EXPECT_THROW(ds::drawMesh(grey, ds::buildScene(0.0), deskView(), synthetic::testCamera()),
               std::invalid_argument);
}
