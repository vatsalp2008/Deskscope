#include <gtest/gtest.h>

#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "deskscope/depth.h"
#include "deskscope/version.h"

namespace {

using deskscope::DepthEstimator;
using deskscope::depthInputSize;
using deskscope::normaliseDepth;

const std::string kModel = std::string(DESKSCOPE_MODELS_DIR) + "/depth_anything_v2_small_fp16.onnx";

// Skips the calling test unless the build has ONNX Runtime and the depth
// model has been downloaded.
#define REQUIRE_DEPTH_MODEL()                                                                \
  do {                                                                                       \
    if (!DepthEstimator::available()) GTEST_SKIP() << "built without ONNX Runtime";         \
    if (!std::filesystem::exists(kModel)) GTEST_SKIP() << "run models/download_models.sh"; \
  } while (0)

// A checkerboard floor seen in perspective under a plain sky, 320x240: the
// strongest single cue a monocular network reads, so the bottom of the image
// must come out nearer than the horizon.
cv::Mat floorScene() {
  const int w = 320, h = 240;
  cv::Mat board(400, 400, CV_8UC3);
  for (int i = 0; i < 10; i++) {
    for (int j = 0; j < 10; j++) {
      board(cv::Rect(j * 40, i * 40, 40, 40)) =
          (i + j) % 2 == 0 ? cv::Scalar::all(200) : cv::Scalar::all(60);
    }
  }
  const float horizon = h * 0.4f;
  const cv::Point2f from[4] = {{0, 0}, {400, 0}, {400, 400}, {0, 400}};
  const cv::Point2f to[4] = {
      {w * 0.4f, horizon}, {w * 0.6f, horizon}, {w * 1.6f, float(h)}, {w * -0.6f, float(h)}};
  const cv::Mat warp = cv::getPerspectiveTransform(from, to);
  cv::Mat ground, mask;
  cv::warpPerspective(board, ground, warp, {w, h});
  cv::warpPerspective(cv::Mat(400, 400, CV_8UC1, cv::Scalar(255)), mask, warp, {w, h});
  cv::Mat scene(h, w, CV_8UC3, cv::Scalar(230, 200, 160));
  ground.copyTo(scene, mask);
  return scene;
}

// The floor with an orange box standing on it near the camera.
cv::Mat boxScene() {
  cv::Mat scene = floorScene();
  cv::rectangle(scene, {120, 140}, {200, 235}, cv::Scalar(40, 90, 180), cv::FILLED);
  cv::rectangle(scene, {120, 125}, {200, 140}, cv::Scalar(80, 140, 230), cv::FILLED);
  return scene;
}

double meanIn(const cv::Mat& depth, cv::Rect r) { return cv::mean(depth(r))[0]; }

}  // namespace

// ---------------------------------------------------------------------------
// Input size and normalisation: no network needed
// ---------------------------------------------------------------------------

TEST(DepthInputSize, KeepsTheAspectRatioInWholePatches) {
  EXPECT_EQ(depthInputSize({1280, 720}), cv::Size(518, 294));
  EXPECT_EQ(depthInputSize({640, 480}), cv::Size(518, 392));
  EXPECT_EQ(depthInputSize({720, 1280}), cv::Size(294, 518));
  EXPECT_EQ(depthInputSize({500, 500}), cv::Size(518, 518));
  EXPECT_EQ(depthInputSize({1280, 720}, 280), cv::Size(280, 154));
}

TEST(DepthInputSize, IsAlwaysAtLeastOnePatch) {
  EXPECT_EQ(depthInputSize({4000, 10}), cv::Size(518, 14));
  EXPECT_EQ(depthInputSize({640, 480}, 3), cv::Size(14, 14));
}

TEST(DepthInputSize, RejectsSizesThatAreNotPositive) {
  EXPECT_THROW(depthInputSize({0, 480}), std::invalid_argument);
  EXPECT_THROW(depthInputSize({640, 480}, 0), std::invalid_argument);
}

TEST(NormaliseDepth, MapsNearestToWhiteAndFarthestToBlack) {
  cv::Mat d(2, 3, CV_32F);
  d.at<float>(0, 0) = 0.5f;  // farthest
  d.at<float>(0, 1) = 1.0f;
  d.at<float>(0, 2) = 1.5f;
  d.at<float>(1, 0) = 2.0f;
  d.at<float>(1, 1) = 2.5f;  // nearest
  d.at<float>(1, 2) = 1.5f;
  const cv::Mat n = normaliseDepth(d);
  ASSERT_EQ(n.type(), CV_8UC1);
  EXPECT_EQ(n.at<uchar>(0, 0), 0);
  EXPECT_EQ(n.at<uchar>(1, 1), 255);
  EXPECT_EQ(n.at<uchar>(0, 2), 128);  // halfway, rounded
}

TEST(NormaliseDepth, FlatMapIsBlack) {
  const cv::Mat n = normaliseDepth(cv::Mat(4, 4, CV_32F, cv::Scalar(3.0f)));
  EXPECT_EQ(cv::countNonZero(n), 0);
}

TEST(NormaliseDepth, RejectsAnythingButOneChannelFloat) {
  EXPECT_THROW(normaliseDepth(cv::Mat()), std::invalid_argument);
  EXPECT_THROW(normaliseDepth(cv::Mat(4, 4, CV_8UC1)), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// The estimator
// ---------------------------------------------------------------------------

TEST(DepthEstimator, IsAvailableExactlyWhenBuiltWithOnnxRuntime) {
  EXPECT_EQ(DepthEstimator::available(), deskscope::hasOnnxRuntime());
}

TEST(DepthEstimator, ConstructingWithoutOnnxRuntimeThrows) {
  if (DepthEstimator::available()) GTEST_SKIP() << "built with ONNX Runtime";
  EXPECT_THROW(DepthEstimator{kModel}, std::runtime_error);
}

TEST(DepthEstimator, RejectsAnInputSizeOutsideWholePatches) {
  if (!DepthEstimator::available()) GTEST_SKIP() << "built without ONNX Runtime";
  EXPECT_THROW(DepthEstimator(kModel, cv::Size(500, 294)), std::invalid_argument);
  EXPECT_THROW(DepthEstimator(kModel, cv::Size(0, 0)), std::invalid_argument);
}

TEST(DepthEstimator, MissingFileThrows) {
  if (!DepthEstimator::available()) GTEST_SKIP() << "built without ONNX Runtime";
  EXPECT_THROW(DepthEstimator(std::string(DESKSCOPE_MODELS_DIR) + "/missing.onnx"),
               std::runtime_error);
}

TEST(DepthEstimator, ReturnsOneFloatPerFramePixel) {
  REQUIRE_DEPTH_MODEL();
  // a small input keeps the test quick; the output still comes back at the
  // frame's size, which is not a whole number of patches
  const DepthEstimator depth(kModel, cv::Size(140, 112));
  EXPECT_EQ(depth.inputSize(), cv::Size(140, 112));
  EXPECT_EQ(depth.provider(), deskscope::ExecutionProvider::Cpu);
  const cv::Mat d = depth.estimate(floorScene());
  EXPECT_EQ(d.size(), cv::Size(320, 240));
  EXPECT_EQ(d.type(), CV_32FC1);

  cv::Mat grey;
  cv::cvtColor(floorScene(), grey, cv::COLOR_BGR2GRAY);
  EXPECT_EQ(depth.estimate(grey).size(), cv::Size(320, 240));
  EXPECT_THROW(depth.estimate(cv::Mat()), std::invalid_argument);
}

TEST(DepthEstimator, FloorNearTheCameraReadsNearerThanTheHorizon) {
  REQUIRE_DEPTH_MODEL();
  const DepthEstimator depth(kModel, depthInputSize({320, 240}));
  const cv::Mat d = depth.estimate(floorScene());
  // inverse depth: larger is nearer
  EXPECT_GT(meanIn(d, {0, 160, 320, 80}), 2.0 * meanIn(d, {0, 0, 320, 80}) + 0.5);
}

TEST(DepthEstimator, BoxStandingNearTheCameraReadsNearerThanTheFloorBehindAndBeside) {
  REQUIRE_DEPTH_MODEL();
  const DepthEstimator depth(kModel, depthInputSize({320, 240}));
  const cv::Mat d = depth.estimate(boxScene());
  const double box = meanIn(d, {130, 150, 60, 75});
  EXPECT_GT(box, meanIn(d, {140, 100, 40, 20}));  // the floor far behind it
  EXPECT_GT(box, meanIn(d, {20, 150, 70, 75}));   // the floor beside it, at the same height
  // and the 8-bit view agrees
  const cv::Mat n = normaliseDepth(d);
  EXPECT_GT(meanIn(n, {130, 150, 60, 75}), meanIn(n, {140, 100, 40, 20}));
}
