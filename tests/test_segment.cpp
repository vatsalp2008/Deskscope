// Segmentation: thresholding, morphology and labelling against OpenCV, and
// the properties the pipeline relies on.

#include <gtest/gtest.h>

#include <map>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

#include "deskscope/segment.h"
#include "synthetic.h"

namespace ds = deskscope;

namespace {

int countDiffering(const cv::Mat& a, const cv::Mat& b) { return cv::countNonZero(a != b); }

int cvShape(ds::StructuringElement e) {
  return e == ds::StructuringElement::Cross4 ? cv::MORPH_CROSS : cv::MORPH_RECT;
}

// Checks labelRegions against cv::connectedComponentsWithStats up to label
// renumbering: the same partition of the pixels, and per region the same
// area, centroid and box.
void expectSameRegionsAsOpenCv(const cv::Mat& binary) {
  const ds::RegionMap mine = ds::labelRegions(binary, 0);

  cv::Mat theirLabels, theirStats, theirCentroids;
  const int theirCount =
      cv::connectedComponentsWithStats(binary, theirLabels, theirStats, theirCentroids, 8, CV_32S) -
      1;
  ASSERT_EQ(static_cast<int>(mine.stats.size()), theirCount);

  // a bijection between the two numberings, consistent at every pixel
  std::map<int, int> toTheirs, toMine;
  for (int y = 0; y < binary.rows; y++) {
    for (int x = 0; x < binary.cols; x++) {
      const int a = mine.labels.at<int>(y, x);
      const int b = theirLabels.at<int>(y, x);
      ASSERT_EQ(a == 0, b == 0) << "background differs at (" << x << ", " << y << ")";
      if (a == 0) continue;
      const auto itA = toTheirs.emplace(a, b).first;
      const auto itB = toMine.emplace(b, a).first;
      ASSERT_EQ(itA->second, b) << "region " << a << " spans two OpenCV regions";
      ASSERT_EQ(itB->second, a) << "OpenCV region " << b << " spans two regions";
    }
  }

  for (const ds::RegionStats& s : mine.stats) {
    const int t = toTheirs.at(s.id);
    EXPECT_EQ(s.area, theirStats.at<int>(t, cv::CC_STAT_AREA));
    EXPECT_EQ(s.box, cv::Rect(theirStats.at<int>(t, cv::CC_STAT_LEFT),
                              theirStats.at<int>(t, cv::CC_STAT_TOP),
                              theirStats.at<int>(t, cv::CC_STAT_WIDTH),
                              theirStats.at<int>(t, cv::CC_STAT_HEIGHT)));
    // centroids are sums of integer coordinates divided by the area, so they
    // agree to rounding
    EXPECT_NEAR(s.centroid.x, theirCentroids.at<double>(t, 0), 1e-9);
    EXPECT_NEAR(s.centroid.y, theirCentroids.at<double>(t, 1), 1e-9);
  }
}

}  // namespace

// ---- thresholding ----

TEST(SaturationWeightedGrey, AtAlphaZeroMatchesCvtColorWithinOneLevel) {
  const cv::Mat bgr = synthetic::noise({64, 48}, CV_8UC3, 21);
  cv::Mat ref;
  cv::cvtColor(bgr, ref, cv::COLOR_BGR2GRAY);
  const cv::Mat mine = ds::saturationWeightedGrey(bgr, 0.0f);
  ASSERT_EQ(mine.type(), CV_8UC1);
  // Tolerance one level: same weights, but OpenCV uses fixed-point
  // coefficients and this uses float.
  cv::Mat diff;
  cv::absdiff(mine, ref, diff);
  double mx = 0;
  cv::minMaxLoc(diff, nullptr, &mx);
  EXPECT_LE(mx, 1.0);
}

TEST(SaturationWeightedGrey, DarkensSaturatedPixelsOnly) {
  cv::Mat bgr(2, 2, CV_8UC3, cv::Scalar(200, 200, 200));  // neutral
  bgr.at<cv::Vec3b>(0, 0) = cv::Vec3b(0, 220, 220);       // strongly saturated yellow
  const cv::Mat out = ds::saturationWeightedGrey(bgr, 1.0f);
  EXPECT_EQ(out.at<uchar>(1, 1), 200);  // no saturation, nothing to scale
  EXPECT_EQ(out.at<uchar>(0, 0), 0);    // fully saturated at alpha 1 goes to black
}

TEST(IsodataThreshold, LandsBetweenTwoIntensityClusters) {
  // left half around 60, right half around 190, both with spread 8
  cv::Mat grey(200, 200, CV_8UC1);
  cv::RNG rng(42);
  rng.fill(grey.colRange(0, 100), cv::RNG::NORMAL, 60, 8);
  rng.fill(grey.colRange(100, 200), cv::RNG::NORMAL, 190, 8);

  const int t = ds::isodataThreshold(grey, 4);
  // four spreads clear of each cluster centre, and near the midpoint
  EXPECT_GT(t, 60 + 4 * 8);
  EXPECT_LT(t, 190 - 4 * 8);
  EXPECT_NEAR(t, 125, 5);
}

TEST(IsodataThreshold, AUniformImageReturnsItsValue) {
  EXPECT_EQ(ds::isodataThreshold(cv::Mat(10, 10, CV_8UC1, cv::Scalar(77))), 77);
}

TEST(ApplyThreshold, MatchesCvThresholdBinaryInverted) {
  const cv::Mat grey = synthetic::noise({80, 60}, CV_8UC1, 22);
  for (const int t : {0, 1, 77, 128, 254, 255}) {
    cv::Mat ref;
    cv::threshold(grey, ref, t, 255, cv::THRESH_BINARY_INV);
    EXPECT_EQ(countDiffering(ds::applyThreshold(grey, t), ref), 0) << "threshold " << t;
  }
}

TEST(ThresholdFrame, SeparatesDarkShapesFromPaper) {
  const cv::Mat scene = synthetic::shapesScene();
  const ds::ThresholdResult r = ds::thresholdFrame(scene);
  ASSERT_EQ(r.binary.type(), CV_8UC1);
  EXPECT_GT(r.threshold, 40);
  EXPECT_LT(r.threshold, 230);
  EXPECT_EQ(r.binary.at<uchar>(130, 400), 255);  // inside the ellipse
  EXPECT_EQ(r.binary.at<uchar>(10, 10), 0);      // paper
  EXPECT_EQ(r.binary.at<uchar>(340, 430), 0);    // the ring's hole
}

TEST(Threshold, RejectsWrongTypes) {
  EXPECT_THROW(ds::saturationWeightedGrey(cv::Mat(4, 4, CV_8UC1, cv::Scalar(0)), 0.5f),
               std::invalid_argument);
  EXPECT_THROW(ds::isodataThreshold(cv::Mat(4, 4, CV_8UC3, cv::Scalar::all(0))),
               std::invalid_argument);
  EXPECT_THROW(ds::applyThreshold(cv::Mat(), 10), std::invalid_argument);
  EXPECT_THROW(ds::thresholdFrame(cv::Mat(4, 4, CV_8UC1, cv::Scalar(0))), std::invalid_argument);
}

// ---- morphology ----

TEST(Morphology, ErodeAndDilateMatchOpenCvWithReplicatedBorders) {
  const cv::Mat bin = synthetic::binaryNoise({70, 50}, 0.4, 31);
  for (const auto e : {ds::StructuringElement::Cross4, ds::StructuringElement::Square8}) {
    const cv::Mat k = cv::getStructuringElement(cvShape(e), cv::Size(3, 3));
    for (int it = 1; it <= 3; it++) {
      cv::Mat ref;
      cv::dilate(bin, ref, k, cv::Point(-1, -1), it, cv::BORDER_REPLICATE);
      EXPECT_EQ(countDiffering(ds::dilateBinary(bin, e, it), ref), 0) << "dilate x" << it;
      cv::erode(bin, ref, k, cv::Point(-1, -1), it, cv::BORDER_REPLICATE);
      EXPECT_EQ(countDiffering(ds::erodeBinary(bin, e, it), ref), 0) << "erode x" << it;
    }
  }
}

TEST(Morphology, CloseAndOpenMatchMorphologyEx) {
  const cv::Mat bin = synthetic::binaryNoise({70, 50}, 0.5, 32);
  for (const auto e : {ds::StructuringElement::Cross4, ds::StructuringElement::Square8}) {
    const cv::Mat k = cv::getStructuringElement(cvShape(e), cv::Size(3, 3));
    cv::Mat ref;
    cv::morphologyEx(bin, ref, cv::MORPH_CLOSE, k, cv::Point(-1, -1), 2, cv::BORDER_REPLICATE);
    EXPECT_EQ(countDiffering(ds::closeBinary(bin, e, 2), ref), 0);
    cv::morphologyEx(bin, ref, cv::MORPH_OPEN, k, cv::Point(-1, -1), 2, cv::BORDER_REPLICATE);
    EXPECT_EQ(countDiffering(ds::openBinary(bin, e, 2), ref), 0);
  }
}

TEST(CleanBinary, FillsPinholesClearsSpeckleAndKeepsARingsHole) {
  cv::Mat bin = synthetic::shapesMask();
  bin.at<uchar>(130, 400) = 0;    // pinhole in the ellipse
  bin.at<uchar>(20, 300) = 255;   // speck on the paper
  const cv::Mat cleaned = ds::cleanBinary(bin);

  EXPECT_EQ(cleaned.at<uchar>(130, 400), 255);
  EXPECT_EQ(cleaned.at<uchar>(20, 300), 0);
  EXPECT_EQ(cleaned.at<uchar>(340, 430), 0);  // the hole survives

  // the hole is background enclosed by the ring: exactly one inverse region
  // that does not touch the border
  cv::Mat inverse;
  cv::bitwise_not(cleaned, inverse);
  int enclosed = 0;
  for (const auto& s : ds::labelRegions(inverse, 100).stats) enclosed += s.touchesBorder ? 0 : 1;
  EXPECT_EQ(enclosed, 1);
}

TEST(Morphology, RejectsWrongTypes) {
  const cv::Mat colour(4, 4, CV_8UC3, cv::Scalar::all(0));
  EXPECT_THROW(ds::dilateBinary(colour, ds::StructuringElement::Cross4), std::invalid_argument);
  EXPECT_THROW(ds::erodeBinary(cv::Mat(), ds::StructuringElement::Cross4), std::invalid_argument);
  EXPECT_THROW(ds::cleanBinary(colour), std::invalid_argument);
}

// ---- labelling ----

TEST(LabelRegions, MatchesConnectedComponentsWithStatsOnShapes) {
  expectSameRegionsAsOpenCv(synthetic::shapesMask());
}

TEST(LabelRegions, MatchesConnectedComponentsWithStatsOnNoise) {
  // hundreds of irregular regions, many merging late in the sweep
  for (const double p : {0.3, 0.5, 0.7}) {
    SCOPED_TRACE(p);
    expectSameRegionsAsOpenCv(synthetic::binaryNoise({97, 61}, p, 33));
  }
}

TEST(LabelRegions, JoinsAUAndDiagonalNeighbours) {
  cv::Mat bin(20, 20, CV_8UC1, cv::Scalar(0));
  bin(cv::Rect(2, 2, 2, 12)).setTo(255);   // left arm
  bin(cv::Rect(10, 2, 2, 12)).setTo(255);  // right arm
  bin(cv::Rect(2, 12, 10, 2)).setTo(255);  // the bottom that joins them
  bin.at<uchar>(16, 16) = 255;             // a diagonal pair
  bin.at<uchar>(17, 17) = 255;

  const ds::RegionMap r = ds::labelRegions(bin);
  ASSERT_EQ(r.stats.size(), 2u);
  EXPECT_EQ(r.stats[0].area, 2 * 12 + 2 * 12 + 6 * 2);
  EXPECT_EQ(r.stats[1].area, 2);
}

TEST(LabelRegions, MinAreaDropsSmallRegionsAndRenumbers) {
  cv::Mat bin(30, 30, CV_8UC1, cv::Scalar(0));
  bin(cv::Rect(1, 1, 2, 2)).setTo(255);      // area 4, first in raster order
  bin(cv::Rect(10, 10, 10, 10)).setTo(255);  // area 100
  bin.at<uchar>(28, 5) = 255;                // area 1

  const ds::RegionMap r = ds::labelRegions(bin, 5);
  ASSERT_EQ(r.stats.size(), 1u);
  EXPECT_EQ(r.stats[0].id, 1);
  EXPECT_EQ(r.stats[0].area, 100);
  EXPECT_EQ(r.labels.at<int>(1, 1), 0);
  EXPECT_EQ(r.labels.at<int>(15, 15), 1);
  EXPECT_EQ(cv::countNonZero(r.labels), 100);
}

TEST(LabelRegions, FlagsRegionsTouchingTheBorder) {
  cv::Mat bin(20, 20, CV_8UC1, cv::Scalar(0));
  bin(cv::Rect(5, 5, 4, 4)).setTo(255);
  bin(cv::Rect(15, 10, 5, 3)).setTo(255);  // reaches the last column
  const ds::RegionMap r = ds::labelRegions(bin);
  ASSERT_EQ(r.stats.size(), 2u);
  EXPECT_FALSE(r.stats[0].touchesBorder);
  EXPECT_TRUE(r.stats[1].touchesBorder);
}

TEST(LabelRegions, RejectsWrongTypes) {
  EXPECT_THROW(ds::labelRegions(cv::Mat(4, 4, CV_32SC1, cv::Scalar(0))), std::invalid_argument);
}

// ---- choosing the object ----

namespace {

ds::RegionStats region(int area, double cx, double cy, bool border = false) {
  ds::RegionStats s;
  s.area = area;
  s.centroid = {cx, cy};
  s.touchesBorder = border;
  return s;
}

}  // namespace

TEST(SelectPrimaryRegion, PrefersTheLargestRegionAwayFromTheBorder) {
  const cv::Size frame(640, 480);
  // a big region cut off by the edge, a large off-centre object, and a small
  // central marking on it
  const std::vector<ds::RegionStats> stats = {region(50000, 600, 240, true),
                                              region(9000, 150, 120), region(800, 320, 240)};
  EXPECT_EQ(ds::selectPrimaryRegion(stats, frame), std::optional<std::size_t>(1));
}

TEST(SelectPrimaryRegion, BreaksNearTiesByCentrality) {
  const cv::Size frame(640, 480);
  const std::vector<ds::RegionStats> stats = {region(9000, 100, 100), region(8000, 330, 250)};
  EXPECT_EQ(ds::selectPrimaryRegion(stats, frame), std::optional<std::size_t>(1));
}

TEST(SelectPrimaryRegion, FallsBackToTheLargestWhenEveryRegionTouchesTheBorder) {
  const std::vector<ds::RegionStats> stats = {region(100, 0, 0, true), region(300, 10, 10, true)};
  EXPECT_EQ(ds::selectPrimaryRegion(stats, {100, 100}), std::optional<std::size_t>(1));
  EXPECT_FALSE(ds::selectPrimaryRegion({}, {100, 100}).has_value());
}

// ---- display ----

TEST(RegionPalette, KeepsARegionsColourWhenItsLabelChanges) {
  // two squares, labelled 1 (top left) and 2 (bottom right)
  cv::Mat bin(200, 200, CV_8UC1, cv::Scalar(0));
  bin(cv::Rect(5, 5, 10, 10)).setTo(255);
  bin(cv::Rect(150, 150, 10, 10)).setTo(255);

  ds::RegionPalette palette;
  const ds::RegionMap a = ds::labelRegions(bin);
  const cv::Mat first = palette.colourise(a.labels, a.stats);
  ASSERT_EQ(first.type(), CV_8UC3);
  EXPECT_EQ(first.at<cv::Vec3b>(100, 100), cv::Vec3b(0, 0, 0));  // background black
  const cv::Vec3b colourA = first.at<cv::Vec3b>(10, 10);
  const cv::Vec3b colourB = first.at<cv::Vec3b>(155, 155);
  EXPECT_NE(colourA, colourB);

  // next frame: the top-left square has gone, the other has moved 2 px and is
  // now label 1, and a new region has appeared far from both
  cv::Mat moved(200, 200, CV_8UC1, cv::Scalar(0));
  moved(cv::Rect(152, 150, 10, 10)).setTo(255);
  moved(cv::Rect(5, 185, 10, 10)).setTo(255);
  const ds::RegionMap b = ds::labelRegions(moved);
  ASSERT_EQ(b.labels.at<int>(155, 157), 1);
  const cv::Mat second = palette.colourise(b.labels, b.stats);

  EXPECT_EQ(second.at<cv::Vec3b>(155, 157), colourB);  // same region, same colour
  const cv::Vec3b fresh = second.at<cv::Vec3b>(190, 10);
  EXPECT_NE(fresh, colourA);                           // a new region, a new colour
  EXPECT_NE(fresh, colourB);

  palette.reset();
  EXPECT_EQ(palette.colourise(a.labels, a.stats).at<cv::Vec3b>(10, 10), colourA);
}
