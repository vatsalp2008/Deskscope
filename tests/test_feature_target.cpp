// The picture target: a homography recovered from a warped picture, the
// picture's pose from a rendered view and then by tracking, and laying a
// picture out on a canvas.

#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "deskscope/feature_target.h"
#include "synthetic_camera.h"

namespace ds = deskscope;

namespace {

// Where a homography sends a point.
cv::Point2d apply(const cv::Matx33d& h, cv::Point2d p) {
  const cv::Vec3d q = h * cv::Vec3d(p.x, p.y, 1.0);
  return {q[0] / q[2], q[1] / q[2]};
}

// The largest distance between where two homographies send the corners and
// the centre of a picture.
double homographyGap(const cv::Matx33d& a, const cv::Matx33d& b, cv::Size size) {
  const double w = size.width - 1.0, h = size.height - 1.0;
  double worst = 0.0;
  for (const cv::Point2d p : {cv::Point2d(0, 0), cv::Point2d(w, 0), cv::Point2d(w, h),
                              cv::Point2d(0, h), cv::Point2d(w / 2, h / 2)}) {
    worst = std::max(worst, cv::norm(apply(a, p) - apply(b, p)));
  }
  return worst;
}

// A perspective view of a picture: turned, shrunk a little and tilted.
const cv::Matx33d kWarp(0.82, -0.18, 120.0, 0.14, 0.78, 70.0, 0.0002, -0.0001, 1.0);

class HomographyTest : public ::testing::TestWithParam<ds::FeatureType> {};

}  // namespace

TEST_P(HomographyTest, RecoveredFromAWarpedPicture) {
  const cv::Mat picture = synthetic::texturedImage({640, 480}, 11);
  cv::Mat view;
  cv::warpPerspective(picture, view, cv::Mat(kWarp), {800, 600}, cv::INTER_LINEAR,
                      cv::BORDER_CONSTANT, cv::Scalar(40, 40, 40));

  const auto h = ds::matchHomography(picture, view, GetParam());
  ASSERT_TRUE(h.has_value());
  // SIFT locates its keypoints to sub-pixel accuracy; ORB's come from a
  // coarser pyramid and land within a pixel or two, which the corners of the
  // picture, extrapolated from them, magnify.
  const double tolerance = GetParam() == ds::FeatureType::Sift ? 1.0 : 3.0;
  EXPECT_LT(homographyGap(*h, kWarp, picture.size()), tolerance);
}

TEST_P(HomographyTest, NothingFromAnUnrelatedImage) {
  const cv::Mat picture = synthetic::texturedImage({640, 480}, 11);
  const cv::Mat other = synthetic::texturedImage({640, 480}, 12);
  EXPECT_FALSE(ds::matchHomography(picture, other, GetParam()).has_value());
}

INSTANTIATE_TEST_SUITE_P(BothDetectors, HomographyTest,
                         ::testing::Values(ds::FeatureType::Sift, ds::FeatureType::Orb),
                         [](const ::testing::TestParamInfo<ds::FeatureType>& detector) {
                           return detector.param == ds::FeatureType::Sift ? "Sift" : "Orb";
                         });

TEST(FeatureTarget, FindsThePictureThenTracksIt) {
  const ds::CameraCalibration cam = synthetic::testCamera();
  const cv::Mat picture = synthetic::texturedImage({800, 600}, 21);
  const ds::PlaneRect area{0.0, 0.0, 8.0, -6.0};
  const synthetic::PlaneTexture texture = synthetic::textureOnArea(picture, area);
  ds::FeatureTarget target(picture, area);
  EXPECT_GT(target.referenceFeatures(), 100);

  // The first frame is found by matching features.
  const ds::Pose first = synthetic::lookAt({4.0, -3.0, 0.0}, 11, 20, -10, 5);
  const auto pose = target.locate(synthetic::render(texture, cam, first), cam);
  ASSERT_TRUE(pose.has_value());
  EXPECT_FALSE(target.lastStats().tracked);
  EXPECT_GE(target.lastStats().inliers, 15);
  EXPECT_LT(synthetic::rotationAngleDeg(pose->rvec, first.rvec), 0.5);
  EXPECT_LT(cv::norm(pose->tvec - first.tvec), 0.01 * cv::norm(first.tvec));
  EXPECT_EQ(target.imagePoints().size(), target.worldPoints().size());

  // The next, a small step on, by following points.
  const ds::Pose second = synthetic::lookAt({4.0, -3.0, 0.0}, 11.2, 22, -8, 6);
  const auto next = target.locate(synthetic::render(texture, cam, second), cam);
  ASSERT_TRUE(next.has_value());
  EXPECT_TRUE(target.lastStats().tracked);
  EXPECT_LT(synthetic::rotationAngleDeg(next->rvec, second.rvec), 0.5);
  EXPECT_LT(cv::norm(next->tvec - second.tvec), 0.01 * cv::norm(second.tvec));
  EXPECT_LT(target.lastStats().error, 0.5);
}

TEST(FeatureTarget, LostWhenThePictureIsNotThere) {
  const ds::CameraCalibration cam = synthetic::testCamera();
  const cv::Mat picture = synthetic::texturedImage({800, 600}, 21);
  ds::FeatureTarget target(picture, ds::PlaneRect{0.0, 0.0, 8.0, -6.0});
  const cv::Mat elsewhere = synthetic::texturedImage({640, 480}, 99);
  EXPECT_FALSE(target.locate(elsewhere, cam).has_value());
}

TEST(FeatureTarget, RejectsAPictureWithNothingToFind) {
  const cv::Mat blank(300, 400, CV_8UC3, cv::Scalar(200, 200, 200));
  EXPECT_THROW(ds::FeatureTarget(blank, ds::PlaneRect{0, 0, 4, -3}), std::invalid_argument);
  const cv::Mat picture = synthetic::texturedImage({400, 300}, 1);
  EXPECT_THROW(ds::FeatureTarget(picture, ds::PlaneRect{0, 0, 0, -3}), std::invalid_argument);
}

TEST(CoverCanvas, FillsTheCanvasCroppingEvenly) {
  // A wide picture with a dark stripe down its middle: covering a square
  // canvas crops the sides equally, so the stripe stays in the middle.
  cv::Mat picture(100, 300, CV_8UC3, cv::Scalar(255, 255, 255));
  picture.colRange(140, 160).setTo(cv::Scalar(0, 0, 0));
  const cv::Mat out = ds::coverCanvas(picture, {200, 200});
  ASSERT_EQ(out.size(), cv::Size(200, 200));
  EXPECT_LT(out.at<cv::Vec3b>(100, 100)[0], 30);
  EXPECT_GT(out.at<cv::Vec3b>(100, 20)[0], 225);
  EXPECT_GT(out.at<cv::Vec3b>(100, 180)[0], 225);
  EXPECT_THROW(ds::coverCanvas(picture, {0, 10}), std::invalid_argument);
}
