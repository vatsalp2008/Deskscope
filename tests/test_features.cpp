// Whole-image features: sizes, normalisation, and answers on images whose
// content is known.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

#include "deskscope/features.h"
#include "synthetic.h"

namespace ds = deskscope;

namespace {

double sum(const std::vector<float>& v, std::size_t begin = 0, std::size_t count = 0) {
  if (count == 0) count = v.size() - begin;
  return std::accumulate(v.begin() + static_cast<std::ptrdiff_t>(begin),
                         v.begin() + static_cast<std::ptrdiff_t>(begin + count), 0.0);
}

bool allFinite(const std::vector<float>& v) {
  for (const float x : v) {
    if (!std::isfinite(x)) return false;
  }
  return true;
}

cv::Mat noiseImage(std::uint64_t seed) { return synthetic::noise({64, 48}, CV_8UC3, seed); }

}  // namespace

TEST(CentrePatch7x7, ReadsTheCentralPixelsRowByRow) {
  cv::Mat img(20, 30, CV_8UC3);
  for (int y = 0; y < img.rows; y++) {
    for (int x = 0; x < img.cols; x++) img.at<cv::Vec3b>(y, x) = cv::Vec3b(uchar(x), uchar(y), 7);
  }
  const std::vector<float> f = ds::centrePatch7x7(img);
  ASSERT_EQ(f.size(), 147u);
  // the window starts at row (20 - 7) / 2 = 6, column (30 - 7) / 2 = 11
  EXPECT_EQ(f[0], 11.0f);
  EXPECT_EQ(f[1], 6.0f);
  EXPECT_EQ(f[2], 7.0f);
  EXPECT_EQ(f[144], 17.0f);  // last pixel: column 17
  EXPECT_EQ(f[145], 12.0f);  // row 12
  EXPECT_THROW(ds::centrePatch7x7(cv::Mat(6, 30, CV_8UC3, cv::Scalar::all(0))),
               std::invalid_argument);
}

TEST(RgChromaticityHistogram, NormalisesAndIgnoresBrightness) {
  const std::vector<float> h = ds::rgChromaticityHistogram(noiseImage(1));
  ASSERT_EQ(h.size(), static_cast<std::size_t>(ds::kRgBins * ds::kRgBins));
  EXPECT_NEAR(sum(h), 1.0, 1e-6);

  // doubling every value keeps every ratio, so the histogram is equal
  cv::Mat dim;
  cv::bitwise_and(noiseImage(2), cv::Scalar::all(127), dim);
  const cv::Mat bright = dim * 2;  // at most 254, so nothing saturates
  EXPECT_EQ(ds::rgChromaticityHistogram(dim), ds::rgChromaticityHistogram(bright));
}

TEST(RgChromaticityHistogram, PutsPureColoursAndBlackInTheirCorners) {
  const int n = ds::kRgBins;
  const std::vector<float> red = ds::rgChromaticityHistogram(cv::Mat(4, 4, CV_8UC3, cv::Scalar(0, 0, 200)));
  EXPECT_FLOAT_EQ(red[static_cast<std::size_t>((n - 1) * n + 0)], 1.0f);  // r = 1, g = 0
  const std::vector<float> black = ds::rgChromaticityHistogram(cv::Mat(4, 4, CV_8UC3, cv::Scalar::all(0)));
  EXPECT_FLOAT_EQ(black[0], 1.0f);
}

TEST(RgbHistogram, NormalisesAndBinsAUniformColour) {
  EXPECT_NEAR(sum(ds::rgbHistogram(noiseImage(3))), 1.0, 1e-6);

  // B 200, G 40, R 100 with 32 levels per bin: bins 6, 1 and 3
  const std::vector<float> h = ds::rgbHistogram(cv::Mat(5, 5, CV_8UC3, cv::Scalar(200, 40, 100)));
  ASSERT_EQ(h.size(), 512u);
  EXPECT_FLOAT_EQ(h[(6 * 8 + 1) * 8 + 3], 1.0f);
  EXPECT_THROW(ds::rgbHistogram(noiseImage(3), 257), std::invalid_argument);
  EXPECT_THROW(ds::rgbHistogram(noiseImage(3), 0), std::invalid_argument);
}

TEST(TopBottomHistogram, NormalisesEachHalfAndRecordsLayout) {
  const std::vector<float> h = ds::topBottomHistogram(noiseImage(4));
  ASSERT_EQ(h.size(), 1024u);
  EXPECT_NEAR(sum(h, 0, 512), 1.0, 1e-6);
  EXPECT_NEAR(sum(h, 512, 512), 1.0, 1e-6);

  cv::Mat skyOverGrass(40, 40, CV_8UC3, cv::Scalar(30, 160, 30));
  skyOverGrass.rowRange(0, 20).setTo(cv::Scalar(230, 160, 80));
  cv::Mat grassOverSky;
  cv::flip(skyOverGrass, grassOverSky, 0);
  EXPECT_EQ(ds::rgbHistogram(skyOverGrass), ds::rgbHistogram(grassOverSky));
  EXPECT_NE(ds::topBottomHistogram(skyOverGrass), ds::topBottomHistogram(grassOverSky));
}

TEST(ColourTextureHistogram, NormalisesBothPartsAndSeesNoTextureInAFlatImage) {
  for (const bool logScale : {false, true}) {
    const std::vector<float> h = ds::colourTextureHistogram(noiseImage(5), ds::kRgbBins,
                                                            ds::kTextureBins, logScale);
    ASSERT_EQ(h.size(), 512u + 16u);
    EXPECT_NEAR(sum(h, 0, 512), 1.0, 1e-6);
    EXPECT_NEAR(sum(h, 512, 16), 1.0, 1e-6);

    const std::vector<float> flat = ds::colourTextureHistogram(
        cv::Mat(20, 20, CV_8UC3, cv::Scalar(90, 90, 90)), ds::kRgbBins, ds::kTextureBins, logScale);
    EXPECT_FLOAT_EQ(flat[512], 1.0f);  // all gradient mass in the lowest bin
  }
}

TEST(ColourSignatureHistogram, CountsOnlyColourfulPixels) {
  cv::Mat img(20, 20, CV_8UC3, cv::Scalar(128, 128, 128));  // grey: skipped
  img.rowRange(0, 5).setTo(cv::Scalar(0, 200, 255));        // saturated orange
  const std::vector<float> h = ds::colourSignatureHistogram(img);
  ASSERT_EQ(h.size(), static_cast<std::size_t>(ds::kSignatureHueBins * ds::kSignatureSatBins));
  EXPECT_NEAR(sum(h), 1.0, 1e-6);
  EXPECT_FLOAT_EQ(*std::max_element(h.begin(), h.end()), 1.0f);  // one colour, one bin

  const std::vector<float> grey =
      ds::colourSignatureHistogram(cv::Mat(20, 20, CV_8UC3, cv::Scalar(128, 128, 128)));
  EXPECT_EQ(sum(grey), 0.0);
}

TEST(LawsTextureEnergy, Gives24NormalisedValues) {
  const std::vector<float> f = ds::lawsTextureEnergy(noiseImage(6));
  ASSERT_EQ(f.size(), 24u);
  EXPECT_TRUE(allFinite(f));
  EXPECT_NEAR(sum(f), 1.0, 1e-6);
}

TEST(GaborResponses, Gives108FiniteNonNegativeValues) {
  const std::vector<float> f = ds::gaborResponses(noiseImage(7));
  ASSERT_EQ(f.size(), 108u);
  EXPECT_TRUE(allFinite(f));
  EXPECT_GE(*std::min_element(f.begin(), f.end()), 0.0f);
  EXPECT_THROW(ds::gaborResponses(cv::Mat(2, 10, CV_8UC3, cv::Scalar::all(0))),
               std::invalid_argument);
}

TEST(GlcmFeatures, DescribeAUniformImageExactly) {
  const std::vector<float> f = ds::glcmFeatures(cv::Mat(20, 20, CV_8UC3, cv::Scalar::all(100)));
  ASSERT_EQ(f.size(), 80u);
  // one grey level everywhere: all co-occurrences in one cell of the matrix
  for (std::size_t i = 0; i < f.size(); i += 5) {
    EXPECT_FLOAT_EQ(f[i + 0], 1.0f);  // energy
    EXPECT_FLOAT_EQ(f[i + 1], 0.0f);  // entropy
    EXPECT_FLOAT_EQ(f[i + 2], 0.0f);  // contrast
    EXPECT_FLOAT_EQ(f[i + 3], 1.0f);  // homogeneity
    EXPECT_FLOAT_EQ(f[i + 4], 1.0f);  // maximum probability
  }
  EXPECT_TRUE(allFinite(ds::glcmFeatures(noiseImage(8))));
}

TEST(GlcmFeatures, QuantisesIntoSixteenEqualLevels) {
  // Level = value / 16, rounded down. In a 4x4 image the cells are 2x2, and
  // f[2] is the contrast of the top-left cell at the right offset: the mean
  // squared level difference between each pixel and its right neighbour.
  cv::Mat img(4, 4, CV_8UC3, cv::Scalar::all(7));
  img.col(1).setTo(cv::Scalar::all(24));
  EXPECT_FLOAT_EQ(ds::glcmFeatures(img)[2], 1.0f);  // levels 0 and 1

  img.setTo(cv::Scalar::all(240));
  img.col(1).setTo(cv::Scalar::all(255));
  EXPECT_FLOAT_EQ(ds::glcmFeatures(img)[2], 0.0f);  // both level 15

  img.setTo(cv::Scalar::all(0));
  img.col(1).setTo(cv::Scalar::all(255));
  EXPECT_FLOAT_EQ(ds::glcmFeatures(img)[2], 225.0f);  // levels 0 and 15
}

TEST(ColourSpatialVariance, SeparatesABlobFromAScatterOfTheSameColour) {
  const cv::Scalar red(0, 0, 230), grey(128, 128, 128);
  cv::Mat blob(40, 40, CV_8UC3, grey);
  blob(cv::Rect(10, 10, 10, 10)).setTo(red);  // 100 red pixels together
  cv::Mat scatter(40, 40, CV_8UC3, grey);
  for (int i = 0; i < 10; i++) {
    for (int j = 0; j < 10; j++) scatter.at<cv::Vec3b>(i * 4, j * 4) = cv::Vec3b(0, 0, 230);
  }

  const std::vector<float> a = ds::colourSpatialVariance(blob);
  const std::vector<float> b = ds::colourSpatialVariance(scatter);
  ASSERT_EQ(a.size(), 24u);
  // red is hue 0, the first bin: same coverage, very different spread
  EXPECT_FLOAT_EQ(a[0], 100.0f / 1600.0f);
  EXPECT_FLOAT_EQ(b[0], a[0]);
  EXPECT_GT(b[1], 3 * a[1]);
  EXPECT_GT(b[2], 3 * a[2]);
}

TEST(FeatureKinds, DispatchToTheirExtractorsAndRoundTripTheirNames) {
  const cv::Mat img = noiseImage(9);
  for (const ds::FeatureKind kind : ds::allFeatureKinds()) {
    const std::string name = ds::featureKindName(kind);
    SCOPED_TRACE(name);
    EXPECT_EQ(ds::featureKindFromName(name), kind);

    const std::vector<float> f = ds::computeFeature(img, kind);
    EXPECT_FALSE(f.empty());
    EXPECT_TRUE(allFinite(f));
    const std::vector<int> segments = ds::featureSegments(kind);
    if (!segments.empty()) {
      EXPECT_EQ(static_cast<std::size_t>(std::accumulate(segments.begin(), segments.end(), 0)),
                f.size());
    }
    EXPECT_THROW(ds::computeFeature(cv::Mat(10, 10, CV_8UC1, cv::Scalar(0)), kind),
                 std::invalid_argument);
  }
  EXPECT_EQ(ds::allFeatureKinds().size(), 11u);
  EXPECT_EQ(ds::computeFeature(img, ds::FeatureKind::ColourTextureLog),
            ds::colourTextureHistogram(img, ds::kRgbBins, ds::kTextureBins, true));
  EXPECT_FALSE(ds::featureKindFromName("no-such-feature").has_value());
  EXPECT_TRUE(ds::featureNeedsStandardisation(ds::FeatureKind::Glcm));
  EXPECT_FALSE(ds::featureNeedsStandardisation(ds::FeatureKind::RgbHistogram));
}
