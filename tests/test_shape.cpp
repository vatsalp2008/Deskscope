// Shape features: moments against OpenCV, the oriented box, and invariance
// to position, orientation and size.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "deskscope/segment.h"
#include "deskscope/shape.h"
#include "synthetic.h"

namespace ds = deskscope;

namespace {

// The features of the largest region of a 0/255 mask.
ds::RegionFeatures featuresOfMask(const cv::Mat& mask) {
  const ds::RegionMap r = ds::labelRegions(mask);
  const auto largest = std::max_element(
      r.stats.begin(), r.stats.end(),
      [](const ds::RegionStats& a, const ds::RegionStats& b) { return a.area < b.area; });
  return ds::computeRegionFeatures(r.labels, largest->id);
}

// Draws a dark polygon on paper and runs the whole pipeline on it, as a
// camera frame would go: threshold, clean, label, choose, measure.
std::vector<float> pipelineFeatures(const std::vector<cv::Point>& polygon) {
  cv::Mat img(480, 640, CV_8UC3, synthetic::kPaper);
  cv::fillPoly(img, std::vector<std::vector<cv::Point>>{polygon}, cv::Scalar(30, 30, 30));
  const ds::RegionMap r = ds::labelRegions(ds::cleanBinary(ds::thresholdFrame(img).binary), 200);
  const auto idx = ds::selectPrimaryRegion(r.stats, img.size());
  if (!idx) return {};
  return ds::shapeFeatureVector(ds::computeRegionFeatures(r.labels, r.stats[*idx].id));
}

void expectSameInvariants(const ds::RegionFeatures& a, const ds::RegionFeatures& b, double tol) {
  EXPECT_NEAR(a.percentFilled, b.percentFilled, tol);
  EXPECT_NEAR(a.aspectRatio, b.aspectRatio, tol);
  EXPECT_NEAR(a.hu1, b.hu1, tol);
  EXPECT_NEAR(a.hu2, b.hu2, tol);
}

}  // namespace

TEST(CentralMoments, MatchCvMoments) {
  const ds::RegionMap r = ds::labelRegions(synthetic::shapesMask());
  ASSERT_EQ(r.stats.size(), 4u);

  for (const ds::RegionStats& s : r.stats) {
    SCOPED_TRACE(s.id);
    const ds::CentralMoments m = ds::computeCentralMoments(r.labels, s.id);
    const cv::Mat mask = r.labels == s.id;
    const cv::Moments ref = cv::moments(mask, true);

    EXPECT_EQ(m.m00, ref.m00);
    EXPECT_NEAR(m.centroid.x, ref.m10 / ref.m00, 1e-9);
    EXPECT_NEAR(m.centroid.y, ref.m01 / ref.m00, 1e-9);

    // Relative to the region's overall second moment: OpenCV derives the
    // central moments from raw ones, losing a few digits to cancellation,
    // so a near-zero mu11 is compared on the scale of mu20 + mu02.
    const double scale = ref.mu20 + ref.mu02;
    EXPECT_NEAR(m.mu20, ref.mu20, 1e-9 * scale);
    EXPECT_NEAR(m.mu11, ref.mu11, 1e-9 * scale);
    EXPECT_NEAR(m.mu02, ref.mu02, 1e-9 * scale);
  }
}

TEST(CentralMoments, RejectBadInput) {
  const cv::Mat labels(10, 10, CV_32SC1, cv::Scalar(1));
  EXPECT_THROW(ds::computeCentralMoments(labels, 2), std::invalid_argument);  // no pixels
  EXPECT_THROW(ds::computeCentralMoments(labels, 0), std::invalid_argument);
  EXPECT_THROW(ds::computeCentralMoments(cv::Mat(10, 10, CV_8UC1, cv::Scalar(1)), 1),
               std::invalid_argument);
}

TEST(RegionFeatures, AFilledRectangleFillsItsBoxAtAnySize) {
  for (const cv::Size& size : {cv::Size(10, 5), cv::Size(40, 20), cv::Size(160, 80)}) {
    cv::Mat mask(200, 200, CV_8UC1, cv::Scalar(0));
    mask(cv::Rect(cv::Point(20, 30), size)).setTo(255);
    const ds::RegionFeatures f = featuresOfMask(mask);
    EXPECT_NEAR(f.percentFilled, 1.0, 1e-12) << size;
    EXPECT_NEAR(f.aspectRatio, 0.5, 1e-12) << size;
    EXPECT_NEAR(f.lengthAlong, size.width, 1e-9);
    EXPECT_NEAR(f.lengthAcross, size.height, 1e-9);
    EXPECT_NEAR(f.theta, 0.0, 1e-12);  // wide, so the axis is horizontal
  }
}

TEST(RegionFeatures, TheAxisRecoversAKnownAngle) {
  // the scene's ellipse is drawn at 20 degrees about (400, 130)
  const ds::RegionMap r = ds::labelRegions(synthetic::shapesMask());
  const auto it = std::min_element(r.stats.begin(), r.stats.end(),
                                   [](const ds::RegionStats& a, const ds::RegionStats& b) {
                                     return std::hypot(a.centroid.x - 400, a.centroid.y - 130) <
                                            std::hypot(b.centroid.x - 400, b.centroid.y - 130);
                                   });
  const ds::RegionFeatures f = ds::computeRegionFeatures(r.labels, it->id);
  // within half a degree: the ellipse is rasterised, so its pixels are not
  // exactly symmetric about the drawn axis
  EXPECT_NEAR(f.theta * 180.0 / CV_PI, 20.0, 0.5);
}

TEST(RegionFeatures, TheBoxEnclosesEveryPixelTightly) {
  const ds::RegionMap r = ds::labelRegions(synthetic::shapesMask());
  for (const ds::RegionStats& s : r.stats) {
    SCOPED_TRACE(s.id);
    const ds::RegionFeatures f = ds::computeRegionFeatures(r.labels, s.id);
    const double ct = std::cos(f.theta), st = std::sin(f.theta);

    double loA = 1e18, hiA = -1e18, loB = 1e18, hiB = -1e18;
    for (int y = 0; y < r.labels.rows; y++) {
      for (int x = 0; x < r.labels.cols; x++) {
        if (r.labels.at<int>(y, x) != s.id) continue;
        const double dx = x - f.centroid.x, dy = y - f.centroid.y;
        loA = std::min(loA, dx * ct + dy * st);
        hiA = std::max(hiA, dx * ct + dy * st);
        loB = std::min(loB, -dx * st + dy * ct);
        hiB = std::max(hiB, -dx * st + dy * ct);
      }
    }
    // the extreme pixel centres sit exactly half a pixel inside the box
    EXPECT_NEAR(f.minAlong, loA - 0.5, 1e-9);
    EXPECT_NEAR(f.maxAlong, hiA + 0.5, 1e-9);
    EXPECT_NEAR(f.minAcross, loB - 0.5, 1e-9);
    EXPECT_NEAR(f.maxAcross, hiB + 0.5, 1e-9);
    EXPECT_NEAR(f.lengthAlong, f.maxAlong - f.minAlong, 1e-9);
    EXPECT_NEAR(f.lengthAcross, f.maxAcross - f.minAcross, 1e-9);

    // the corners lie on those extents; they are stored as float, so allow
    // for float precision at coordinates in the hundreds
    for (const cv::Point2f& c : f.corners) {
      const double a = (c.x - f.centroid.x) * ct + (c.y - f.centroid.y) * st;
      const double b = -(c.x - f.centroid.x) * st + (c.y - f.centroid.y) * ct;
      EXPECT_TRUE(std::fabs(a - f.minAlong) < 1e-3 || std::fabs(a - f.maxAlong) < 1e-3);
      EXPECT_TRUE(std::fabs(b - f.minAcross) < 1e-3 || std::fabs(b - f.maxAcross) < 1e-3);
    }
  }
}

TEST(RegionFeatures, AreExactlyInvariantToTranslationAndQuarterTurns) {
  cv::Mat mask(300, 300, CV_8UC1, cv::Scalar(0));
  cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{synthetic::lShape({100, 110}, 17, 1.0)},
               cv::Scalar(255));
  const ds::RegionFeatures reference = featuresOfMask(mask);

  // the same pixels moved by whole pixels
  const cv::Matx23d shift(1, 0, 83, 0, 1, 61);
  cv::Mat moved;
  cv::warpAffine(mask, moved, shift, mask.size(), cv::INTER_NEAREST);
  expectSameInvariants(featuresOfMask(moved), reference, 1e-9);

  // the same pixels turned through right angles
  for (const int code : {cv::ROTATE_90_CLOCKWISE, cv::ROTATE_180, cv::ROTATE_90_COUNTERCLOCKWISE}) {
    cv::Mat turned;
    cv::rotate(mask, turned, code);
    expectSameInvariants(featuresOfMask(turned), reference, 1e-9);
  }
}

TEST(RegionFeatures, AreNearlyInvariantToPoseThroughTheWholePipeline) {
  struct Pose {
    double angle, scale;
    cv::Point2d centre;
  };
  const std::vector<Pose> poses = {
      {0, 1.0, {320, 240}},   {0, 1.0, {180, 150}},  {0, 1.0, {460, 320}},
      {30, 1.0, {320, 240}},  {75, 1.0, {320, 240}}, {135, 1.0, {320, 240}},
      {200, 1.0, {320, 240}}, {0, 0.7, {320, 240}},  {0, 1.4, {320, 240}},
      {45, 1.3, {220, 260}},
  };

  std::vector<std::vector<float>> all;
  for (const Pose& p : poses) {
    all.push_back(pipelineFeatures(synthetic::lShape(p.centre, p.angle, p.scale)));
    ASSERT_EQ(all.back().size(), 4u) << "pose at " << p.angle << " deg did not segment";
  }

  // Tolerance 0.03 on every feature across all poses: a rotated or rescaled
  // shape lands on a different set of pixels, so the features drift with the
  // rasterisation, but by much less than this (about 0.02 at worst here).
  const double kTolerance = 0.03;
  const std::vector<std::string>& names = ds::shapeFeatureNames();
  std::vector<double> mean(names.size(), 0.0);
  for (std::size_t k = 0; k < names.size(); k++) {
    double lo = 1e18, hi = -1e18;
    for (const auto& v : all) {
      lo = std::min(lo, static_cast<double>(v[k]));
      hi = std::max(hi, static_cast<double>(v[k]));
      mean[k] += v[k] / static_cast<double>(all.size());
    }
    EXPECT_LE(hi - lo, kTolerance) << names[k];
  }

  // and the features are not simply constant: a 4:1 bar is far away
  const std::vector<float> bar = pipelineFeatures(synthetic::rotatedRect({320, 240}, 100, 25, 30));
  ASSERT_EQ(bar.size(), 4u);
  double farthest = 0.0;
  for (std::size_t k = 0; k < names.size(); k++) farthest = std::max(farthest, std::fabs(bar[k] - mean[k]));
  EXPECT_GT(farthest, 10 * kTolerance);
}

TEST(ShapeFeatureVector, HoldsTheInvariantsInTheirDocumentedOrder) {
  ds::RegionFeatures f;
  f.percentFilled = 0.5;
  f.aspectRatio = 0.25;
  f.hu1 = -0.75;
  f.hu2 = -2.0;
  f.theta = 1.0;  // not a feature
  EXPECT_EQ(ds::shapeFeatureVector(f), (std::vector<float>{0.5f, 0.25f, -0.75f, -2.0f}));
  EXPECT_EQ(ds::shapeFeatureNames().size(), 4u);
}

TEST(DrawRegionFeatures, DrawsOnTheImage) {
  const ds::RegionMap r = ds::labelRegions(synthetic::shapesMask());
  const ds::RegionFeatures f = ds::computeRegionFeatures(r.labels, r.stats[0].id);
  cv::Mat img(480, 640, CV_8UC3, cv::Scalar::all(0));
  ds::drawRegionFeatures(img, f, cv::Scalar(0, 255, 0));
  cv::Mat green;
  cv::extractChannel(img, green, 1);
  EXPECT_GT(cv::countNonZero(green), 100);
  EXPECT_EQ(img.at<cv::Vec3b>(static_cast<int>(f.centroid.y), static_cast<int>(f.centroid.x)),
            cv::Vec3b(0, 255, 0));

  cv::Mat empty;
  EXPECT_THROW(ds::drawRegionFeatures(empty, f, cv::Scalar(0, 255, 0)), std::invalid_argument);
}
