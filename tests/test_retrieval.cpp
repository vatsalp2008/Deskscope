// Distance metrics and gallery ranking.

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "deskscope/retrieval.h"
#include "synthetic.h"

namespace ds = deskscope;

namespace {

std::vector<float> randomVector(std::size_t n, std::uint64_t seed, bool normalised = false) {
  cv::Mat m(1, static_cast<int>(n), CV_32F);
  cv::RNG rng(seed);
  rng.fill(m, cv::RNG::UNIFORM, 0.0, 1.0);
  std::vector<float> v(m.begin<float>(), m.end<float>());
  if (normalised) {
    double total = 0;
    for (const float x : v) total += x;
    for (float& x : v) x = static_cast<float>(x / total);
  }
  return v;
}

}  // namespace

TEST(Metrics, GiveZeroForIdenticalInputs) {
  const std::vector<float> h = randomVector(64, 1, true);
  EXPECT_EQ(ds::sumSquaredDifference(h, h), 0.0f);
  EXPECT_NEAR(ds::histogramIntersectionDistance(h, h), 0.0f, 1e-6);
  EXPECT_NEAR(ds::segmentedIntersectionDistance(h, h, {}), 0.0f, 1e-6);
  EXPECT_NEAR(ds::cosineDistance(h, h), 0.0f, 1e-6);
  for (const auto m : {ds::Metric::SumSquaredDifference, ds::Metric::HistogramIntersection,
                       ds::Metric::Cosine}) {
    EXPECT_NEAR(ds::metricDistance(m, h, h), 0.0f, 1e-6);
  }
}

TEST(Metrics, AreSymmetric) {
  const std::vector<float> a = randomVector(48, 2, true), b = randomVector(48, 3, true);
  EXPECT_EQ(ds::sumSquaredDifference(a, b), ds::sumSquaredDifference(b, a));
  EXPECT_EQ(ds::histogramIntersectionDistance(a, b), ds::histogramIntersectionDistance(b, a));
  EXPECT_EQ(ds::segmentedIntersectionDistance(a, b, {16, 32}),
            ds::segmentedIntersectionDistance(b, a, {16, 32}));
  EXPECT_FLOAT_EQ(ds::cosineDistance(a, b), ds::cosineDistance(b, a));
}

TEST(Metrics, GiveKnownValues) {
  EXPECT_FLOAT_EQ(ds::sumSquaredDifference({1, 2, 3}, {1, 0, 7}), 20.0f);

  // disjoint histograms share nothing; half-overlapping ones share half
  EXPECT_FLOAT_EQ(ds::histogramIntersectionDistance({1, 0, 0, 0}, {0, 0, 0, 1}), 1.0f);
  EXPECT_FLOAT_EQ(ds::histogramIntersectionDistance({0.5f, 0.5f, 0, 0}, {0, 0.5f, 0.5f, 0}), 0.5f);

  // cosine ignores length and reads only direction
  EXPECT_NEAR(ds::cosineDistance({1, 2, 3}, {2, 4, 6}), 0.0f, 1e-7);
  EXPECT_NEAR(ds::cosineDistance({1, 0}, {0, 3}), 1.0f, 1e-7);
  EXPECT_NEAR(ds::cosineDistance({1, -2}, {-1, 2}), 2.0f, 1e-7);
}

TEST(Metrics, SegmentedIntersectionAveragesItsParts) {
  const std::vector<float> a = {1, 0, 0.5f, 0.5f}, b = {0, 1, 0.5f, 0.5f};
  // first part disjoint (1), second identical (0)
  EXPECT_FLOAT_EQ(ds::segmentedIntersectionDistance(a, b, {2, 2}), 0.5f);
}

TEST(Metrics, RejectBadInput) {
  EXPECT_THROW(ds::sumSquaredDifference({1, 2}, {1, 2, 3}), std::invalid_argument);
  EXPECT_THROW(ds::histogramIntersectionDistance({}, {}), std::invalid_argument);
  EXPECT_THROW(ds::cosineDistance({0, 0}, {1, 2}), std::invalid_argument);
  EXPECT_THROW(ds::segmentedIntersectionDistance({1, 2, 3}, {1, 2, 3}, {1, 1}),
               std::invalid_argument);
  EXPECT_THROW(ds::segmentedIntersectionDistance({1, 2, 3}, {1, 2, 3}, {4, -1}),
               std::invalid_argument);
}

TEST(DistanceFor, UsesTheMetricThatBelongsWithEachFeature) {
  const std::vector<float> a = randomVector(147, 4), b = randomVector(147, 5);
  EXPECT_EQ(ds::distanceFor(ds::FeatureKind::CentrePatch, a, b), ds::sumSquaredDifference(a, b));

  const std::vector<float> h = randomVector(512, 6, true), g = randomVector(512, 7, true);
  EXPECT_EQ(ds::distanceFor(ds::FeatureKind::RgbHistogram, h, g),
            ds::histogramIntersectionDistance(h, g));

  const std::vector<float> t = randomVector(528, 8), u = randomVector(528, 9);
  EXPECT_EQ(ds::distanceFor(ds::FeatureKind::ColourTexture, t, u),
            ds::segmentedIntersectionDistance(t, u, {512, 16}));
}

TEST(StandardiseFeatureSet, GivesZeroMeanUnitSpreadAndZeroesConstantDimensions) {
  std::vector<std::vector<float>> gallery = {{1, 10, 5}, {2, 20, 5}, {3, 60, 5}, {6, 30, 5}};
  std::vector<float> query = {2, 30, 9};
  const std::vector<std::vector<float>> original = gallery;
  ds::standardiseFeatureSet(gallery, query);

  for (std::size_t d = 0; d < 2; d++) {
    double mean = 0, sq = 0;
    for (const auto& v : gallery) mean += v[d];
    mean /= gallery.size();
    for (const auto& v : gallery) sq += (v[d] - mean) * (v[d] - mean);
    EXPECT_NEAR(mean, 0.0, 1e-6);
    EXPECT_NEAR(std::sqrt(sq / gallery.size()), 1.0, 1e-6);
  }
  for (const auto& v : gallery) EXPECT_EQ(v[2], 0.0f);
  EXPECT_EQ(query[2], 0.0f);

  // the query moves with the gallery's statistics: it equals gallery[3] in
  // the second dimension, so it must still equal it afterwards
  EXPECT_EQ(query[1], gallery[3][1]);
  EXPECT_EQ(original[3][1], 30.0f);

  std::vector<std::vector<float>> ragged = {{1, 2}, {1}};
  std::vector<float> q = {1, 2};
  EXPECT_THROW(ds::standardiseFeatureSet(ragged, q), std::invalid_argument);
}

TEST(RankGallery, PutsAnIdenticalItemFirstAndSortsNearestFirst) {
  std::vector<std::vector<float>> gallery;
  for (std::uint64_t s = 0; s < 20; s++) gallery.push_back(randomVector(32, 100 + s, true));
  const std::vector<float> query = gallery[13];

  for (const auto m : {ds::Metric::SumSquaredDifference, ds::Metric::HistogramIntersection,
                       ds::Metric::Cosine}) {
    const std::vector<ds::Match> ranked = ds::rankGallery(query, gallery, m);
    ASSERT_EQ(ranked.size(), gallery.size());
    EXPECT_EQ(ranked[0].index, 13u);
    EXPECT_NEAR(ranked[0].distance, 0.0f, 1e-6);
    for (std::size_t i = 1; i < ranked.size(); i++) {
      EXPECT_LE(ranked[i - 1].distance, ranked[i].distance);
    }
  }
}

TEST(RankGallery, KeepsGalleryOrderForTiesAndTakesAnyDistance) {
  const std::vector<std::vector<float>> gallery = {{5}, {1}, {3}, {1}, {5}};
  const auto byAbsoluteDifference = [](const std::vector<float>& a, const std::vector<float>& b) {
    return std::fabs(a[0] - b[0]);
  };
  const std::vector<ds::Match> ranked = ds::rankGallery({1}, gallery, byAbsoluteDifference);
  std::vector<std::size_t> order;
  for (const ds::Match& m : ranked) order.push_back(m.index);
  EXPECT_EQ(order, (std::vector<std::size_t>{1, 3, 2, 0, 4}));

  EXPECT_TRUE(ds::rankGallery({1}, {}, ds::Metric::Cosine).empty());
  EXPECT_THROW(ds::rankGallery({1, 2}, gallery, ds::Metric::SumSquaredDifference),
               std::invalid_argument);
}

TEST(RankGallery, FindsAnImageAmongOthersByFeature) {
  // a gallery of synthetic images: flat colours, gradients and noise
  std::vector<cv::Mat> images;
  for (int i = 0; i < 6; i++) {
    images.emplace_back(48, 64, CV_8UC3, cv::Scalar(40 * i, 255 - 40 * i, 100));
  }
  for (std::uint64_t s = 0; s < 4; s++) images.push_back(synthetic::noise({64, 48}, CV_8UC3, 50 + s));
  cv::Mat ramp(48, 64, CV_8UC3);
  for (int x = 0; x < 64; x++) ramp.col(x).setTo(cv::Scalar(x * 4, 128, 255 - x * 4));
  images.push_back(ramp);

  for (const ds::FeatureKind kind :
       {ds::FeatureKind::RgbHistogram, ds::FeatureKind::ColourTexture, ds::FeatureKind::Glcm,
        ds::FeatureKind::CentrePatch}) {
    SCOPED_TRACE(ds::featureKindName(kind));
    std::vector<std::vector<float>> gallery;
    for (const cv::Mat& img : images) gallery.push_back(ds::computeFeature(img, kind));
    const std::size_t target = images.size() - 1;  // the ramp
    const std::vector<ds::Match> ranked = ds::rankGallery(gallery[target], gallery, kind);
    EXPECT_EQ(ranked[0].index, target);
    EXPECT_NEAR(ranked[0].distance, 0.0f, 1e-6);
  }
}
