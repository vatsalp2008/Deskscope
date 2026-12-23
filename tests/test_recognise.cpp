// The object database: classification on synthetic clusters, the runner-up
// distance, novelty, saving and loading, and errors.

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "deskscope/recognise.h"

namespace ds = deskscope;
namespace fs = std::filesystem;

namespace {

// Three objects as clusters in a 4-D feature space, ten examples each, drawn
// around their centres with a different spread per feature, as real features
// have. Fixed seed.
const std::vector<std::vector<float>> kCentres = {
    {0.9f, 0.8f, -0.70f, -2.0f}, {0.6f, 0.3f, -0.55f, -1.0f}, {0.3f, 0.6f, -0.85f, -3.0f}};
const std::vector<std::string> kLabels = {"mug", "pen", "stapler"};
const std::vector<float> kSpread = {0.02f, 0.02f, 0.01f, 0.08f};

std::vector<float> sample(const std::vector<float>& centre, cv::RNG& rng, float scale = 1.0f) {
  std::vector<float> v(centre.size());
  for (std::size_t j = 0; j < v.size(); j++) {
    v[j] = centre[j] + static_cast<float>(rng.gaussian(kSpread[j] * scale));
  }
  return v;
}

ds::ObjectDB clusterDatabase() {
  ds::ObjectDB db;
  cv::RNG rng(2026);
  for (int i = 0; i < 10; i++) {
    for (std::size_t c = 0; c < kCentres.size(); c++) db.add(kLabels[c], sample(kCentres[c], rng));
  }
  return db;
}

// A path in the system temp directory that no other test run will use.
fs::path tempPath(const std::string& stem) {
  const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
  return fs::temp_directory_path() / (stem + "-" + std::to_string(ticks) + ".csv");
}

// Removes the file when the test ends, pass or fail.
struct TempFile {
  fs::path path;
  explicit TempFile(const std::string& stem) : path(tempPath(stem)) {}
  ~TempFile() {
    std::error_code ec;
    fs::remove(path, ec);
  }
  void write(const std::string& text) const { std::ofstream(path) << text; }
};

}  // namespace

TEST(ScaledEuclidean, ScalesEachFeatureAndSkipsConstantOnes) {
  EXPECT_EQ(ds::scaledEuclidean({1, 2}, {1, 2}, {1, 1}), 0.0);
  EXPECT_DOUBLE_EQ(ds::scaledEuclidean({0, 0}, {3, 8}, {1, 2}), 5.0);  // (3/1, 8/2)
  EXPECT_DOUBLE_EQ(ds::scaledEuclidean({0, 0}, {3, 100}, {1, 0}), 3.0);  // second skipped
  EXPECT_THROW(ds::scaledEuclidean({1, 2}, {1}, {1, 1}), std::invalid_argument);
  EXPECT_THROW(ds::scaledEuclidean({1, 2}, {1, 2}, {1}), std::invalid_argument);
}

TEST(ObjectDB, StoresPopulationDeviations) {
  ds::ObjectDB db;
  db.add("a", {1, 5});
  db.add("b", {3, 5});
  db.add("a", {5, 5});
  ASSERT_EQ(db.dimension(), 2u);
  EXPECT_FLOAT_EQ(db.deviations()[0], std::sqrt(8.0f / 3.0f));
  EXPECT_FLOAT_EQ(db.deviations()[1], 0.0f);
  EXPECT_EQ(db.labels(), (std::vector<std::string>{"a", "b"}));
}

TEST(ObjectDB, NearestNeighbourAndKnnRecogniseFreshSamplesOfEachCluster) {
  const ds::ObjectDB db = clusterDatabase();
  ASSERT_EQ(db.size(), 30u);
  cv::RNG rng(7);
  for (std::size_t c = 0; c < kCentres.size(); c++) {
    for (int i = 0; i < 20; i++) {
      const std::vector<float> q = sample(kCentres[c], rng);
      EXPECT_EQ(db.classify(q).label, kLabels[c]);
      EXPECT_EQ(db.classifyKnn(q, 5).label, kLabels[c]);
    }
  }
}

TEST(ObjectDB, ReportsTheNearestOtherLabelAsTheRunnerUp) {
  const ds::ObjectDB db = clusterDatabase();
  cv::RNG rng(8);
  const std::vector<float> q = sample(kCentres[1], rng);
  const ds::Classification r = db.classify(q);
  ASSERT_EQ(r.label, "pen");
  ASSERT_TRUE(r.runnerUp.has_value());

  double nearestPen = 1e18, nearestOther = 1e18;
  for (const ds::ObjectEntry& e : db.entries()) {
    const double d = ds::scaledEuclidean(q, e.features, db.deviations());
    if (e.label == "pen") {
      nearestPen = std::min(nearestPen, d);
    } else {
      nearestOther = std::min(nearestOther, d);
    }
  }
  EXPECT_DOUBLE_EQ(r.distance, nearestPen);
  EXPECT_DOUBLE_EQ(*r.runnerUp, nearestOther);
  EXPECT_GT(*r.runnerUp, r.distance);
}

TEST(ObjectDB, HasNoRunnerUpWithASingleLabel) {
  ds::ObjectDB db;
  db.add("only", {0, 0});
  db.add("only", {1, 1});
  EXPECT_FALSE(db.classify({0.5f, 0.5f}).runnerUp.has_value());
}

TEST(ObjectDB, KnnOutvotesOneMislabelledExample) {
  ds::ObjectDB db = clusterDatabase();
  const std::vector<float> stray = {0.9f, 0.8f, -0.70f, -2.0f};  // the mug centre
  db.add("pen", stray);

  const ds::Classification nn = db.classify(stray);
  EXPECT_EQ(nn.label, "pen");
  EXPECT_EQ(nn.distance, 0.0);

  // the vote goes to the mug, and the distance reported is to the nearest mug
  const ds::Classification knn = db.classifyKnn(stray, 5);
  EXPECT_EQ(knn.label, "mug");
  EXPECT_GT(knn.distance, 0.0);
  double nearestMug = 1e18;
  for (const ds::ObjectEntry& e : db.entries()) {
    if (e.label == "mug") {
      nearestMug = std::min(nearestMug, ds::scaledEuclidean(stray, e.features, db.deviations()));
    }
  }
  EXPECT_DOUBLE_EQ(knn.distance, nearestMug);
  EXPECT_FALSE(knn.runnerUp.has_value());

  // k is clamped: 0 acts as 1, and more than the database holds lets every
  // example vote, where the stray gives the pens 11 votes to 10 each
  EXPECT_EQ(db.classifyKnn(stray, 0).label, "pen");
  EXPECT_EQ(db.classifyKnn(stray, 1000).label, "pen");
}

TEST(ObjectDB, NoveltyIsHigherFarFromEveryCategory) {
  const ds::ObjectDB db = clusterDatabase();
  cv::RNG rng(9);
  const double known = db.novelty(sample(kCentres[2], rng));
  const double unknown = db.novelty({0.1f, 0.1f, -0.2f, -5.0f});
  EXPECT_GE(known, 0.0);
  EXPECT_LT(known, 2.0);
  EXPECT_GT(unknown, 5.0);
  EXPECT_GT(unknown, 3 * known);
}

TEST(ObjectDB, SavesAndLoadsExactly) {
  const ds::ObjectDB db = clusterDatabase();
  const TempFile file("deskscope-objectdb");
  db.save(file.path.string());

  const ds::ObjectDB back = ds::ObjectDB::load(file.path.string());
  ASSERT_EQ(back.size(), db.size());
  for (std::size_t i = 0; i < db.size(); i++) {
    EXPECT_EQ(back.entries()[i].label, db.entries()[i].label);
    EXPECT_EQ(back.entries()[i].features, db.entries()[i].features);  // bit for bit
  }
  EXPECT_EQ(back.deviations(), db.deviations());

  const std::vector<float> q = {0.62f, 0.31f, -0.56f, -1.1f};
  EXPECT_EQ(back.classify(q).label, db.classify(q).label);
  EXPECT_EQ(back.classify(q).distance, db.classify(q).distance);
}

TEST(ObjectDB, LoadSkipsCommentsAndBlankLines) {
  const TempFile file("deskscope-objectdb-annotated");
  file.write("# objects learned on the desk\n\nmug,1,2\r\n# a note\npen, 3 ,4\n");
  const ds::ObjectDB db = ds::ObjectDB::load(file.path.string());
  ASSERT_EQ(db.size(), 2u);
  EXPECT_EQ(db.entries()[1].label, "pen");
  EXPECT_EQ(db.entries()[1].features, (std::vector<float>{3, 4}));
}

TEST(ObjectDB, RejectsBadExamples) {
  ds::ObjectDB db;
  EXPECT_THROW(db.add("", {1, 2}), std::invalid_argument);
  EXPECT_THROW(db.add("a,b", {1, 2}), std::invalid_argument);
  EXPECT_THROW(db.add("a\nb", {1, 2}), std::invalid_argument);
  EXPECT_THROW(db.add("#a", {1, 2}), std::invalid_argument);
  EXPECT_THROW(db.add("a", {}), std::invalid_argument);
  db.add("a", {1, 2});
  EXPECT_THROW(db.add("b", {1, 2, 3}), std::invalid_argument);
  EXPECT_EQ(db.size(), 1u);
}

TEST(ObjectDB, RejectsQueriesItCannotAnswer) {
  const ds::ObjectDB empty;
  EXPECT_THROW(empty.classify({1, 2}), std::logic_error);
  EXPECT_THROW(empty.classifyKnn({1, 2}, 3), std::logic_error);
  EXPECT_THROW(empty.novelty({1, 2}), std::logic_error);

  const ds::ObjectDB db = clusterDatabase();
  EXPECT_THROW(db.classify({1, 2}), std::invalid_argument);
  EXPECT_THROW(db.classifyKnn({1, 2, 3, 4, 5}, 3), std::invalid_argument);
  EXPECT_THROW(db.novelty({}), std::invalid_argument);
}

TEST(ObjectDB, LoadRejectsMissingAndMalformedFiles) {
  EXPECT_THROW(ds::ObjectDB::load(tempPath("deskscope-missing").string()), std::runtime_error);

  const TempFile notANumber("deskscope-objectdb-nan");
  notANumber.write("mug,1,two\n");
  EXPECT_THROW(ds::ObjectDB::load(notANumber.path.string()), std::runtime_error);

  const TempFile ragged("deskscope-objectdb-ragged");
  ragged.write("mug,1,2\npen,3\n");
  EXPECT_THROW(ds::ObjectDB::load(ragged.path.string()), std::runtime_error);

  const TempFile noFeatures("deskscope-objectdb-empty-row");
  noFeatures.write("mug\n");
  EXPECT_THROW(ds::ObjectDB::load(noFeatures.path.string()), std::runtime_error);
}

TEST(ObjectDB, RemoveLastUndoesTheLatestExample) {
  ds::ObjectDB db;
  db.add("a", {1, 5});
  db.add("b", {3, 7});
  db.add("c", {9, 9});

  const ds::ObjectEntry removed = db.removeLast();
  EXPECT_EQ(removed.label, "c");
  EXPECT_EQ(removed.features, (std::vector<float>{9, 9}));
  ASSERT_EQ(db.size(), 2u);
  EXPECT_EQ(db.labels(), (std::vector<std::string>{"a", "b"}));
  // the deviations follow what is left
  EXPECT_FLOAT_EQ(db.deviations()[0], 1.0f);
  EXPECT_FLOAT_EQ(db.deviations()[1], 1.0f);

  db.removeLast();
  db.removeLast();
  EXPECT_TRUE(db.empty());
  EXPECT_EQ(db.dimension(), 0u);
  EXPECT_THROW(db.removeLast(), std::logic_error);
}
