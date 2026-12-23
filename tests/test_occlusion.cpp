// Occlusion on synthetic depth: a tilted plane seen through a known camera,
// as the depth network would report it (an unknown scale and shift of the
// true inverse depth), with discs moved nearer to or farther from the camera.
// The plane fit must ignore the discs, the mask must find the nearer ones and
// leave the plane alone, and the scene's own depth must decide what a disc
// between it and the plane hides.

#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "deskscope/geometry.h"
#include "deskscope/occlusion.h"
#include "synthetic_camera.h"

namespace ds = deskscope;

namespace {

// The scale and shift the made-up network applies to true inverse depth.
constexpr double kScale = 150.0, kShift = -3.0;

// A board seen at an angle, and the depth map a network would return for it.
struct Scene {
  ds::CameraCalibration camera = synthetic::testCamera(false);
  ds::Pose pose;
  cv::Mat trueInverse;  // 1/Z of the plane at every pixel
  cv::Mat target;       // the board's outline, filled
  cv::Mat depth;        // kScale / Z + kShift

  explicit Scene(double tiltX = 30.0, double tiltY = 15.0)
      : pose(synthetic::lookAt({4.0, -2.5, 0.0}, 20.0, tiltX, tiltY)) {
    const cv::Size size = camera.imageSize;
    trueInverse = ds::planeInverseDepth(size, pose, camera);
    depth = trueInverse * kScale + kShift;
    target = cv::Mat::zeros(size, CV_8U);
    std::vector<cv::Point> outline;
    for (const cv::Point2f& p : ds::projectPoints(ds::boardOutline({}), pose, camera)) {
      outline.emplace_back(cvRound(p.x), cvRound(p.y));
    }
    cv::fillConvexPoly(target, outline, cv::Scalar(255));
  }

  // Moves a disc of the view `nearer` world units toward the camera
  // (negative: away from it) and returns the disc's mask.
  cv::Mat moveDisc(cv::Point centre, int radius, double nearer) {
    cv::Mat disc = cv::Mat::zeros(depth.size(), CV_8U);
    cv::circle(disc, centre, radius, cv::Scalar(255), cv::FILLED);
    for (int y = 0; y < depth.rows; y++) {
      for (int x = 0; x < depth.cols; x++) {
        if (!disc.at<uchar>(y, x)) continue;
        const double z = 1.0 / trueInverse.at<float>(y, x) - nearer;
        depth.at<float>(y, x) = static_cast<float>(kScale / z + kShift);
      }
    }
    return disc;
  }

  // The board's centre in the image.
  cv::Point centre() const {
    const cv::Moments m = cv::moments(target, true);
    return {cvRound(m.m10 / m.m00), cvRound(m.m01 / m.m00)};
  }
};

int count(const cv::Mat& mask) { return cv::countNonZero(mask); }

int overlap(const cv::Mat& a, const cv::Mat& b) {
  cv::Mat both;
  cv::bitwise_and(a, b, both);
  return cv::countNonZero(both);
}

cv::Mat inverted(const cv::Mat& m) {
  cv::Mat out;
  cv::bitwise_not(m, out);
  return out;
}

// The mask's interior, away from its edge, where a cleaned mask must agree
// exactly.
cv::Mat inner(const cv::Mat& m, int by = 4) {
  cv::Mat out;
  cv::erode(m, out, cv::getStructuringElement(cv::MORPH_ELLIPSE, {2 * by + 1, 2 * by + 1}));
  return out;
}

}  // namespace

// ---------------------------------------------------------------------------
// The plane's true inverse depth
// ---------------------------------------------------------------------------

TEST(PlaneInverseDepth, MatchesTheDepthOfProjectedPoints) {
  const Scene s;
  cv::Matx33d r;
  cv::Rodrigues(s.pose.rvec, r);
  const std::vector<cv::Point3f> world{{0, 0, 0}, {8, -5, 0}, {3.5, -2, 0}, {-1, 1, 0}};
  const std::vector<cv::Point2f> px = ds::projectPoints(world, s.pose, s.camera);
  for (std::size_t i = 0; i < world.size(); i++) {
    const cv::Vec3d cam = r * cv::Vec3d(world[i].x, world[i].y, world[i].z) + s.pose.tvec;
    const cv::Point p(cvRound(px[i].x), cvRound(px[i].y));
    ASSERT_TRUE(cv::Rect({}, s.camera.imageSize).contains(p));
    // The map is sampled at whole pixels; half a pixel moves 1/Z by about
    // a thousandth here.
    EXPECT_NEAR(s.trueInverse.at<float>(p), 1.0 / cam[2], 2e-3 / cam[2]) << i;
  }
}

TEST(PlaneInverseDepth, IsZeroWhereTheRayMissesThePlane) {
  // Seen almost edge on, the far part of the image looks past the plane's
  // horizon.
  const ds::CameraCalibration cam = synthetic::testCamera(false);
  const cv::Mat w =
      ds::planeInverseDepth(cam.imageSize, synthetic::lookAt({0, 0, 0}, 10, 80), cam);
  double lo = 0.0, hi = 0.0;
  cv::minMaxLoc(w, &lo, &hi);
  EXPECT_EQ(lo, 0.0);
  EXPECT_GT(hi, 0.0);
}

// ---------------------------------------------------------------------------
// Fitting the plane
// ---------------------------------------------------------------------------

TEST(FitPlaneDepth, RecoversATiltedPlaneAndItsScaleUnderANearerDisc) {
  Scene s;
  const cv::Point c = s.centre();
  const cv::Mat disc = s.moveDisc(c + cv::Point(-30, 20), 60, 6.0);
  const double covered = static_cast<double>(overlap(disc, s.target)) / count(s.target);
  ASSERT_GT(covered, 0.15);  // a real test: a good part of the target is covered

  const ds::PlaneDepth plane = ds::fitPlaneDepth(s.depth, s.target, s.trueInverse);
  ASSERT_GT(plane.samples, 1000);
  for (const cv::Point& p : {cv::Point(5, 5), cv::Point(630, 470), c}) {
    const double expected = kScale * s.trueInverse.at<float>(p) + kShift;
    EXPECT_NEAR(plane.at(p.x, p.y), expected, 1e-3) << p;
  }
  EXPECT_NEAR(plane.inlierShare, 1.0 - covered, 0.02);
  EXPECT_LT(plane.spread, 1e-3);
  EXPECT_GT(plane.span, 0.05);
  EXPECT_NEAR(plane.scale, kScale, 0.01 * kScale);
}

TEST(FitPlaneDepth, LeavesTheScaleUnmeasuredWhenTheTargetFacesTheCamera) {
  // Square on, the plane is at one depth: its fit is a constant, which any
  // scale and shift could have produced.
  const Scene s(0.0, 0.0);
  const ds::PlaneDepth plane = ds::fitPlaneDepth(s.depth, s.target, s.trueInverse);
  ASSERT_GT(plane.samples, 0);
  EXPECT_LT(plane.span, 0.05);
  EXPECT_EQ(plane.scale, 0.0);
  EXPECT_NEAR(plane.at(320, 240), kScale / 20.0 + kShift, 1e-3);
}

TEST(FitPlaneDepth, WithoutTheTrueDepthHasNoScale) {
  const Scene s;
  const ds::PlaneDepth plane = ds::fitPlaneDepth(s.depth, s.target);
  EXPECT_GT(plane.samples, 0);
  EXPECT_EQ(plane.scale, 0.0);
  EXPECT_EQ(plane.span, 0.0);
}

TEST(FitPlaneDepth, FindsNoPlaneWithoutTarget) {
  const Scene s;
  const ds::PlaneDepth plane =
      ds::fitPlaneDepth(s.depth, cv::Mat::zeros(s.depth.size(), CV_8U), s.trueInverse);
  EXPECT_EQ(plane.samples, 0);
  EXPECT_EQ(count(ds::occlusionMask(s.depth, plane)), 0);
}

TEST(FitPlaneDepth, IsTheSameEveryTime) {
  Scene s;
  s.moveDisc(s.centre(), 50, 5.0);
  cv::RNG noise(7);
  cv::Mat n(s.depth.size(), CV_32F);
  noise.fill(n, cv::RNG::NORMAL, 0.0, 0.02);
  s.depth += n;
  const ds::PlaneDepth a = ds::fitPlaneDepth(s.depth, s.target, s.trueInverse);
  const ds::PlaneDepth b = ds::fitPlaneDepth(s.depth, s.target, s.trueInverse);
  EXPECT_EQ(a.coefficients, b.coefficients);
  EXPECT_EQ(a.scale, b.scale);
}

TEST(FitPlaneDepth, RejectsBadInput) {
  const Scene s;
  cv::Mat bytes;
  s.depth.convertTo(bytes, CV_8U);
  EXPECT_THROW(ds::fitPlaneDepth(bytes, s.target), std::invalid_argument);
  EXPECT_THROW(ds::fitPlaneDepth(s.depth, cv::Mat()), std::invalid_argument);
  EXPECT_THROW(ds::fitPlaneDepth(s.depth, s.target(cv::Rect(0, 0, 100, 100))),
               std::invalid_argument);
  EXPECT_THROW(ds::fitPlaneDepth(s.depth, s.target, bytes), std::invalid_argument);
  ds::OcclusionSettings bad;
  bad.sampleStep = 0;
  EXPECT_THROW(ds::fitPlaneDepth(s.depth, s.target, {}, bad), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// The mask
// ---------------------------------------------------------------------------

TEST(OcclusionMask, MasksANearerDiscAndNotThePlane) {
  Scene s;
  const cv::Mat disc = s.moveDisc(s.centre() + cv::Point(40, -10), 45, 4.0);
  const ds::PlaneDepth plane = ds::fitPlaneDepth(s.depth, s.target, s.trueInverse);
  const cv::Mat mask = ds::occlusionMask(s.depth, plane);

  const cv::Mat elsewhere = inner(inverted(disc));
  EXPECT_EQ(overlap(mask, inner(disc)), count(inner(disc)));
  EXPECT_EQ(overlap(mask, elsewhere), 0);
}

TEST(OcclusionMask, IgnoresWhatIsBehindThePlane) {
  Scene s;
  s.moveDisc(s.centre(), 45, -4.0);
  const ds::PlaneDepth plane = ds::fitPlaneDepth(s.depth, s.target, s.trueInverse);
  EXPECT_EQ(count(ds::occlusionMask(s.depth, plane)), 0);
}

TEST(OcclusionMask, IgnoresTheNoiseOfThePlane) {
  Scene s;
  const cv::Mat disc = s.moveDisc(s.centre(), 45, 4.0);
  cv::RNG rng(1);
  cv::Mat noise(s.depth.size(), CV_32F);
  rng.fill(noise, cv::RNG::NORMAL, 0.0, 0.02);
  s.depth += noise;

  const ds::PlaneDepth plane = ds::fitPlaneDepth(s.depth, s.target, s.trueInverse);
  EXPECT_NEAR(plane.spread, 0.02, 0.006);
  EXPECT_NEAR(plane.scale, kScale, 0.05 * kScale);
  const cv::Mat mask = ds::occlusionMask(s.depth, plane);
  EXPECT_GT(overlap(mask, inner(disc)), 0.99 * count(inner(disc)));
  EXPECT_LT(overlap(mask, inner(inverted(disc))), 0.001 * mask.total());
}

TEST(OcclusionMask, HidesTheSceneOnlyBehindWhatIsNearerThanIt) {
  Scene s;
  const cv::Point c = s.centre();

  // A virtual block standing 3 units out of the board, over a rectangle of
  // the image.
  const cv::Rect block(c.x - 70, c.y - 50, 140, 100);
  cv::Mat sceneInverse = cv::Mat::zeros(s.depth.size(), CV_32F);
  for (int y = block.y; y < block.br().y; y++) {
    for (int x = block.x; x < block.br().x; x++) {
      sceneInverse.at<float>(y, x) = 1.0f / (1.0f / s.trueInverse.at<float>(y, x) - 3.0f);
    }
  }
  const cv::Mat lift = ds::sceneLift(sceneInverse, s.pose, s.camera);
  cv::Mat inBlock = cv::Mat::zeros(s.depth.size(), CV_8U);
  inBlock(block).setTo(255);

  // One disc between the board and the block, one in front of the block,
  // each half over it.
  const cv::Mat between = s.moveDisc({block.x, c.y}, 40, 1.5);
  const cv::Mat front = s.moveDisc({block.br().x, c.y}, 40, 6.0);
  const ds::PlaneDepth plane = ds::fitPlaneDepth(s.depth, s.target, s.trueInverse);
  ASSERT_GT(plane.scale, 0.0);

  const cv::Mat lifted = ds::occlusionMask(s.depth, plane, lift, plane.scale);
  cv::Mat betweenOver, betweenBeside;
  cv::bitwise_and(inner(between), inner(inBlock), betweenOver);
  cv::bitwise_and(inner(between), inner(inverted(inBlock)), betweenBeside);
  EXPECT_EQ(overlap(lifted, betweenOver), 0);  // behind the block: it shows
  EXPECT_EQ(overlap(lifted, betweenBeside), count(betweenBeside));  // still before the board
  EXPECT_EQ(overlap(lifted, inner(front)), count(inner(front)));     // in front of both

  // Without the block's depth, anything in front of the board hides it.
  const cv::Mat flat = ds::occlusionMask(s.depth, plane);
  EXPECT_EQ(overlap(flat, betweenOver), count(betweenOver));
  const cv::Mat noScale = ds::occlusionMask(s.depth, plane, lift, 0.0);
  EXPECT_EQ(overlap(noScale, betweenOver), count(betweenOver));
}

TEST(OcclusionMask, RejectsBadInput) {
  const Scene s;
  const ds::PlaneDepth plane = ds::fitPlaneDepth(s.depth, s.target);
  EXPECT_THROW(ds::occlusionMask(s.depth, plane, s.target), std::invalid_argument);
  EXPECT_THROW(ds::occlusionMask(s.depth, plane, {}, -1.0), std::invalid_argument);
  EXPECT_THROW(ds::occlusionMask(cv::Mat(), plane), std::invalid_argument);
}

TEST(SceneLift, IsZeroWhereNothingIsDrawn) {
  const Scene s;
  const cv::Mat lift =
      ds::sceneLift(cv::Mat::zeros(s.depth.size(), CV_32F), s.pose, s.camera);
  EXPECT_EQ(count(lift), 0);
  EXPECT_THROW(ds::sceneLift(s.target, s.pose, s.camera), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// Compositing
// ---------------------------------------------------------------------------

TEST(CompositeOccluded, ShowsTheFrameWhereHidden) {
  const cv::Mat frame(120, 160, CV_8UC3, cv::Scalar(90, 90, 90));
  cv::Mat layer = frame.clone();
  cv::rectangle(layer, cv::Rect(40, 30, 80, 60), cv::Scalar(0, 0, 255), cv::FILLED);
  cv::Mat hidden = cv::Mat::zeros(frame.size(), CV_8U);
  hidden(cv::Rect(0, 0, 80, 120)).setTo(255);

  const cv::Mat hard = ds::compositeOccluded(frame, layer, hidden, 0.0);
  EXPECT_EQ(hard.at<cv::Vec3b>(60, 50), cv::Vec3b(90, 90, 90));  // hidden
  EXPECT_EQ(hard.at<cv::Vec3b>(60, 100), cv::Vec3b(0, 0, 255));  // shown

  // Feathered: the same away from the mask's edge, a blend on it.
  const cv::Mat soft = ds::compositeOccluded(frame, layer, hidden, 2.0);
  EXPECT_EQ(soft.at<cv::Vec3b>(60, 50), cv::Vec3b(90, 90, 90));
  EXPECT_EQ(soft.at<cv::Vec3b>(60, 110), cv::Vec3b(0, 0, 255));
  const cv::Vec3b edge = soft.at<cv::Vec3b>(60, 80);
  EXPECT_GT(edge[2], 90);
  EXPECT_LT(edge[2], 255);
  // Nothing outside the layer's coverage changes.
  EXPECT_EQ(soft.at<cv::Vec3b>(10, 100), cv::Vec3b(90, 90, 90));
}

TEST(CompositeOccluded, RejectsMismatchedImages) {
  const cv::Mat frame(120, 160, CV_8UC3, cv::Scalar(90, 90, 90));
  const cv::Mat hidden = cv::Mat::zeros(frame.size(), CV_8U);
  EXPECT_THROW(ds::compositeOccluded(frame, frame(cv::Rect(0, 0, 80, 60)), hidden),
               std::invalid_argument);
  EXPECT_THROW(ds::compositeOccluded(frame, frame, cv::Mat::zeros(frame.size(), CV_8UC3)),
               std::invalid_argument);
  EXPECT_THROW(ds::compositeOccluded(frame, frame, hidden, -1.0), std::invalid_argument);
}
