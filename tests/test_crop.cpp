// Upright crops on synthetic shapes: a turned rectangle comes out level and
// centred, an asymmetric shape comes out the same way round at any angle,
// the padding is the colour of the desk, and the same input always gives the
// same pixels.

#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "deskscope/crop.h"
#include "deskscope/pipeline.h"
#include "synthetic.h"

namespace ds = deskscope;

namespace {

const cv::Scalar kInk(30, 30, 30);

cv::Mat paper() { return cv::Mat(480, 640, CV_8UC3, synthetic::kPaper); }

// The features of the one object in a frame, measured by the pipeline as
// the recognisers get them.
ds::RegionFeatures featuresOf(const cv::Mat& frame) {
  const ds::FrameResult r = ds::ObjectPipeline().measure(frame);
  const ds::Detection* d = r.primaryDetection();
  if (d == nullptr) throw std::runtime_error("no object in the test frame");
  return d->features;
}

// Dark pixels of a crop, as a mask.
cv::Mat inkOf(const cv::Mat& crop) {
  cv::Mat grey;
  cv::cvtColor(crop, grey, cv::COLOR_BGR2GRAY);
  return grey < 128;
}

cv::Mat lFrame(double angle, cv::Point2d centre = {320, 240}) {
  cv::Mat img = paper();
  cv::fillPoly(img, std::vector<std::vector<cv::Point>>{synthetic::lShape(centre, angle, 1.3)}, kInk);
  return img;
}

double meanAbsDifference(const cv::Mat& a, const cv::Mat& b) {
  cv::Mat diff;
  cv::absdiff(a, b, diff);
  const cv::Scalar m = cv::mean(diff);
  return (m[0] + m[1] + m[2]) / 3.0;
}

}  // namespace

TEST(UprightCrop, LevelsAndCentresATurnedRectangle) {
  // 200 x 60, so with a 10% margin of the longer side the crop spans
  // 240 x 240 of the frame and the bar should fill 200/240 of its width and
  // 60/240 of its height
  const ds::CropSettings settings;  // 224, 10%
  const double scale = settings.size / 240.0;
  for (const double angle : {0.0, 30.0, 75.0, 120.0, -50.0, 178.0}) {
    cv::Mat frame = paper();
    cv::fillPoly(frame, std::vector<std::vector<cv::Point>>{synthetic::rotatedRect({330, 230}, 100, 30, angle)},
                 kInk);
    const cv::Mat crop = ds::uprightCrop(frame, featuresOf(frame), settings);
    ASSERT_EQ(crop.size(), cv::Size(settings.size, settings.size));
    ASSERT_EQ(crop.type(), CV_8UC3);

    const cv::Mat ink = inkOf(crop);
    const cv::Rect box = cv::boundingRect(ink);
    EXPECT_NEAR(box.width, 200 * scale, 4) << angle << " deg";
    EXPECT_NEAR(box.height, 60 * scale, 4) << angle << " deg";
    EXPECT_NEAR(box.x + box.width / 2.0, settings.size / 2.0, 2) << angle << " deg";
    EXPECT_NEAR(box.y + box.height / 2.0, settings.size / 2.0, 2) << angle << " deg";
    // level: a bar left tilted would fill much less of its upright box
    EXPECT_GT(cv::countNonZero(ink), 0.93 * box.area()) << angle << " deg";
  }
}

TEST(UprightCrop, TurnsAnAsymmetricShapeTheSameWayRoundAtAnyAngle) {
  const cv::Mat reference = ds::uprightCrop(lFrame(0), featuresOf(lFrame(0)));
  for (const double angle : {35.0, 90.0, 180.0, 250.0}) {
    const cv::Mat frame = lFrame(angle, {300, 250});
    const cv::Mat crop = ds::uprightCrop(frame, featuresOf(frame));
    EXPECT_LT(meanAbsDifference(crop, reference), 8.0) << angle << " deg";
  }
  // the check has teeth: the same crop turned half way round differs a lot
  cv::Mat turned;
  cv::rotate(reference, turned, cv::ROTATE_180);
  EXPECT_GT(meanAbsDifference(turned, reference), 25.0);
}

TEST(UprightCrop, IsTheSameEveryTime) {
  const cv::Mat frame = lFrame(37);
  const ds::RegionFeatures f = featuresOf(frame);
  const cv::Mat a = ds::uprightCrop(frame, f);
  const cv::Mat b = ds::uprightCrop(frame, f);
  EXPECT_EQ(cv::norm(a, b, cv::NORM_INF), 0.0);
}

TEST(UprightCrop, PadsAThinObjectWithTheDeskRatherThanBlack) {
  // a pen-like bar: the square is mostly padding above and below it
  cv::Mat frame = paper();
  cv::fillPoly(frame, std::vector<std::vector<cv::Point>>{synthetic::rotatedRect({320, 240}, 150, 8, 20)}, kInk);
  const cv::Mat crop = ds::uprightCrop(frame, featuresOf(frame));
  const cv::Scalar top = cv::mean(crop.row(0)), bottom = cv::mean(crop.row(crop.rows - 1));
  for (int c = 0; c < 3; c++) {
    EXPECT_NEAR(top[c], synthetic::kPaper[c], 2.0);
    EXPECT_NEAR(bottom[c], synthetic::kPaper[c], 2.0);
  }
}

TEST(UprightCrop, ReachesPastTheFrameEdgeWithoutBlack) {
  // the margin of an object near the corner lies outside the frame
  cv::Mat frame = paper();
  cv::fillPoly(frame, std::vector<std::vector<cv::Point>>{synthetic::rotatedRect({60, 50}, 45, 20, 10)}, kInk);
  const cv::Mat crop = ds::uprightCrop(frame, featuresOf(frame));
  ASSERT_EQ(crop.size(), cv::Size(224, 224));
  const cv::Scalar corner = cv::mean(crop(cv::Rect(0, 0, 8, 8)));
  EXPECT_GT(corner[0], 200.0);
}

TEST(UprightCrop, HonoursSizeMarginAndGrey) {
  const cv::Mat frame = lFrame(10);
  const ds::RegionFeatures f = featuresOf(frame);

  ds::CropSettings small;
  small.size = 64;
  EXPECT_EQ(ds::uprightCrop(frame, f, small).size(), cv::Size(64, 64));

  cv::Mat grey;
  cv::cvtColor(frame, grey, cv::COLOR_BGR2GRAY);
  EXPECT_EQ(ds::uprightCrop(grey, f).type(), CV_8UC1);

  // no margin: the object reaches the edges along its axis
  ds::CropSettings tight;
  tight.margin = 0.0;
  const cv::Rect box = cv::boundingRect(inkOf(ds::uprightCrop(frame, f, tight)));
  EXPECT_LE(box.x, 2);
  EXPECT_GE(box.x + box.width, 222);
}

TEST(UprightCrop, RejectsBadInput) {
  const cv::Mat frame = lFrame(0);
  const ds::RegionFeatures f = featuresOf(frame);
  ds::CropSettings s;
  EXPECT_THROW(ds::uprightCrop(cv::Mat(), f), std::invalid_argument);
  EXPECT_THROW(ds::uprightCrop(cv::Mat(48, 64, CV_16UC3), f), std::invalid_argument);
  s.size = 0;
  EXPECT_THROW(ds::uprightCrop(frame, f, s), std::invalid_argument);
  s = {};
  s.margin = -0.1;
  EXPECT_THROW(ds::uprightCrop(frame, f, s), std::invalid_argument);
  // a box with no extent: never measured
  EXPECT_THROW(ds::uprightCrop(frame, ds::RegionFeatures{}), std::invalid_argument);
}
