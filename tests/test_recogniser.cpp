// The recogniser interface: the shape recogniser gives exactly what its
// database gives, the pipeline names objects with whichever recogniser it is
// handed and learns only through those that can, and the network
// recognisers recognise synthetic shapes. The network tests skip when the
// build has no ONNX Runtime or the model is not in models/.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "deskscope/onnx_model.h"
#include "deskscope/pipeline.h"
#include "deskscope/recogniser.h"
#include "synthetic.h"

namespace ds = deskscope;

namespace {

const cv::Scalar kInk(30, 30, 30);

std::string modelPath(const std::string& name) { return std::string(DESKSCOPE_MODELS_DIR) + "/" + name; }

// Skips the calling test unless the build has ONNX Runtime and the model file
// is in models/.
#define REQUIRE_MODEL(path)                                                              \
  do {                                                                                   \
    if (!ds::OnnxImageModel::available()) GTEST_SKIP() << "built without ONNX Runtime"; \
    if (!std::filesystem::exists(path)) GTEST_SKIP() << (path) << " not found";          \
  } while (0)

// A detection carrying only a feature vector, which is all the shape
// recogniser reads.
ds::Detection withFeatures(std::vector<float> v) {
  ds::Detection d;
  d.featureVector = std::move(v);
  return d;
}

ds::ObjectDB smallDatabase() {
  ds::ObjectDB db;
  db.add("a", {0.0f, 0.0f});
  db.add("a", {0.2f, 0.1f});
  db.add("a", {0.1f, 0.3f});
  db.add("b", {5.0f, 5.0f});
  db.add("b", {5.3f, 4.8f});
  db.add("b", {4.9f, 5.2f});
  return db;
}

// Synthetic objects on paper, 640x480.
enum class Shape { L, Bar, Ellipse, Triangle };

cv::Mat frameWith(Shape shape, double angle, cv::Point2d c, double scale = 1.0) {
  cv::Mat img(480, 640, CV_8UC3, synthetic::kPaper);
  switch (shape) {
    case Shape::L:
      cv::fillPoly(img, std::vector<std::vector<cv::Point>>{synthetic::lShape(c, angle, scale)}, kInk);
      break;
    case Shape::Bar:
      cv::fillPoly(img, std::vector<std::vector<cv::Point>>{synthetic::rotatedRect(c, 90 * scale, 22 * scale, angle)},
                   kInk);
      break;
    case Shape::Ellipse:
      cv::ellipse(img, cv::Point(cvRound(c.x), cvRound(c.y)), cv::Size(cvRound(80 * scale), cvRound(40 * scale)),
                  angle, 0, 360, kInk, -1);
      break;
    case Shape::Triangle: {
      const double a = angle * CV_PI / 180.0;
      std::vector<cv::Point> pts;
      for (const auto& v : {cv::Point2d(-70, -35), cv::Point2d(70, -35), cv::Point2d(-70, 45)}) {
        pts.emplace_back(cvRound(c.x + scale * (v.x * std::cos(a) - v.y * std::sin(a))),
                         cvRound(c.y + scale * (v.x * std::sin(a) + v.y * std::cos(a))));
      }
      cv::fillPoly(img, std::vector<std::vector<cv::Point>>{pts}, kInk);
      break;
    }
  }
  return img;
}

const char* nameOf(Shape s) {
  switch (s) {
    case Shape::L: return "L";
    case Shape::Bar: return "bar";
    case Shape::Ellipse: return "ellipse";
    case Shape::Triangle: return "triangle";
  }
  return "";
}

const Shape kLearned[] = {Shape::L, Shape::Bar, Shape::Ellipse};
const double kTrainAngles[] = {0, 50, 100, 160};
const double kTestAngles[] = {25, 75, 210, 300};

// Teaches the pipeline's active recogniser the learned shapes at the
// training angles.
void teach(ds::ObjectPipeline& p) {
  for (Shape s : kLearned) {
    for (double angle : kTrainAngles) {
      const cv::Mat frame = frameWith(s, angle, {320, 240});
      const ds::FrameResult r = p.measure(frame);
      ASSERT_NE(r.primaryDetection(), nullptr);
      p.learn(frame, *r.primaryDetection(), nameOf(s));
    }
  }
}

// A stand-in recogniser that calls everything by one name, to watch what
// the pipeline does with a recogniser it is handed.
class FixedRecogniser final : public ds::Recogniser {
 public:
  explicit FixedRecogniser(double score) : Recogniser(0.5), score_(score) {}
  ds::RecogniserKind kind() const override { return ds::RecogniserKind::Cnn; }
  bool ready() const override { return true; }
  ds::Recognition classify(const cv::Mat&, const ds::Detection&) const override {
    calls++;
    ds::Recognition r;
    r.match.label = "thing";
    r.match.distance = 1.0 - score_;
    r.score = score_;
    r.unknown = scale().unknown(score_, threshold());
    return r;
  }
  std::vector<std::string> labels() const override { return {"thing"}; }
  const ds::ThresholdScale& scale() const override {
    static const ds::ThresholdScale probability{"probability", false, 0.05, 0.01, 0.99};
    return probability;
  }
  mutable int calls = 0;

 private:
  double score_;
};

}  // namespace

// ---------------------------------------------------------------------------
// Names and thresholds
// ---------------------------------------------------------------------------

TEST(RecogniserKind, ParsesTheNamesItPrints) {
  for (const ds::RecogniserKind k :
       {ds::RecogniserKind::Shape, ds::RecogniserKind::Embedding, ds::RecogniserKind::Cnn}) {
    EXPECT_EQ(ds::parseRecogniserKind(ds::recogniserName(k)), k);
  }
  EXPECT_EQ(ds::parseRecogniserKind("CNN"), ds::RecogniserKind::Cnn);
  EXPECT_EQ(ds::parseRecogniserKind("Embedding"), ds::RecogniserKind::Embedding);
  EXPECT_FALSE(ds::parseRecogniserKind("knn").has_value());
  EXPECT_FALSE(ds::parseRecogniserKind("").has_value());
}

TEST(ThresholdScale, SweepsExactMultiples) {
  const ds::ShapeRecogniser shape;
  const std::vector<double> t = shape.scale().sweep();
  ASSERT_EQ(t.size(), 200u);
  EXPECT_EQ(t.front(), 0.05);
  EXPECT_EQ(t[2], 0.15);  // 3 * 0.05 would be a hair above
  EXPECT_EQ(t.back(), 10.0);

  const ds::ThresholdScale probability{"probability", false, 0.05, 0.01, 0.99};
  const std::vector<double> p = probability.sweep();
  ASSERT_EQ(p.size(), 99u);
  EXPECT_EQ(p[29], 0.3);
  EXPECT_EQ(p.back(), 0.99);
}

TEST(ThresholdScale, ReadsInEitherDirection) {
  const ds::ThresholdScale novelty{"radii", true, 0.25, 0.05, 10.0};
  EXPECT_TRUE(novelty.unknown(3.0, 2.5));
  EXPECT_FALSE(novelty.unknown(2.5, 2.5));
  const ds::ThresholdScale probability{"probability", false, 0.05, 0.01, 0.99};
  EXPECT_TRUE(probability.unknown(0.3, 0.5));
  EXPECT_FALSE(probability.unknown(0.5, 0.5));
}

// ---------------------------------------------------------------------------
// Shape
// ---------------------------------------------------------------------------

TEST(ShapeRecogniser, AnswersExactlyAsItsDatabase) {
  const ds::ObjectDB db = smallDatabase();
  ds::ShapeRecogniser r(db);
  EXPECT_TRUE(r.ready());
  EXPECT_EQ(r.threshold(), ds::ShapeRecogniser::kDefaultThreshold);
  for (const std::vector<float>& q : {std::vector<float>{0.1f, 0.1f}, std::vector<float>{4.0f, 4.5f},
                                      std::vector<float>{2.5f, 2.5f}, std::vector<float>{40.0f, -3.0f}}) {
    for (const bool knn : {false, true}) {
      r.settings().useKnn = knn;
      const ds::Recognition got = r.classify(cv::Mat(), withFeatures(q));
      const ds::Classification want = knn ? db.classifyKnn(q, 3) : db.classify(q);
      EXPECT_EQ(got.match.label, want.label);
      EXPECT_EQ(got.match.distance, want.distance);
      EXPECT_EQ(got.score, db.novelty(q));
      EXPECT_EQ(got.unknown, db.novelty(q) > r.threshold());
    }
  }
  // the far query is unknown, the near one known
  r.settings().useKnn = false;
  EXPECT_FALSE(r.classify(cv::Mat(), withFeatures({0.1f, 0.1f})).unknown);
  EXPECT_TRUE(r.classify(cv::Mat(), withFeatures({40.0f, -3.0f})).unknown);
}

TEST(ShapeRecogniser, LearnsTheFeatureVectorButNotACutOffRegion) {
  ds::ShapeRecogniser r;
  EXPECT_FALSE(r.ready());
  EXPECT_THROW(r.classify(cv::Mat(), withFeatures({1.0f, 2.0f})), std::logic_error);
  ASSERT_TRUE(r.canLearn());
  ASSERT_EQ(r.examples(), &r.database());

  ds::Detection d = withFeatures({1.0f, 2.0f});
  EXPECT_EQ(r.describe(cv::Mat(), d), d.featureVector);
  r.learn(cv::Mat(), d, "thing");
  EXPECT_EQ(r.database().size(), 1u);
  EXPECT_EQ(r.labels(), std::vector<std::string>{"thing"});

  d.status = ds::DetectionStatus::CutOff;
  EXPECT_THROW(r.learn(cv::Mat(), d, "thing"), std::invalid_argument);
  EXPECT_THROW(r.learn(cv::Mat(), withFeatures({1.0f, 2.0f}), "bad,label"), std::invalid_argument);
  EXPECT_EQ(r.database().size(), 1u);

  EXPECT_THROW(r.setThreshold(std::nan("")), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// Cosine nearest neighbour and probabilities: what the networks' answers
// are made from, checked without a network
// ---------------------------------------------------------------------------

TEST(ClassifyByCosine, ComparesDirectionNotLength) {
  ds::ObjectDB db;
  db.add("x", {1.0f, 0.0f, 0.0f});
  db.add("y", {0.0f, 1.0f, 0.0f});
  db.add("xy", {1.0f, 1.0f, 0.0f});

  // ten times longer than x, pointing the same way
  const ds::Classification c = ds::classifyByCosine(db, {10.0f, 0.0f, 0.0f});
  EXPECT_EQ(c.label, "x");
  EXPECT_NEAR(c.distance, 0.0, 1e-12);
  ASSERT_TRUE(c.runnerUp.has_value());
  EXPECT_NEAR(*c.runnerUp, 1.0 - std::sqrt(0.5), 1e-6);  // xy, at 45 degrees

  const ds::Classification away = ds::classifyByCosine(db, {0.0f, 0.0f, 2.0f});
  EXPECT_NEAR(away.distance, 1.0, 1e-12);  // perpendicular to all
}

TEST(ClassifyByCosine, RejectsBadQueries) {
  EXPECT_THROW(ds::classifyByCosine(ds::ObjectDB{}, {1.0f}), std::logic_error);
  ds::ObjectDB db;
  db.add("x", {1.0f, 0.0f});
  EXPECT_THROW(ds::classifyByCosine(db, {1.0f, 0.0f, 0.0f}), std::invalid_argument);
  EXPECT_THROW(ds::classifyByCosine(db, {0.0f, 0.0f}), std::invalid_argument);
}

TEST(ClassifyByProbability, TakesTheLargestAndTheRunnerUp) {
  const ds::Classification c = ds::classifyByProbability({0.1f, 0.7f, 0.2f}, {"a", "b", "c"});
  EXPECT_EQ(c.label, "b");
  EXPECT_NEAR(c.distance, 0.3, 1e-6);
  ASSERT_TRUE(c.runnerUp.has_value());
  EXPECT_NEAR(*c.runnerUp, 0.8, 1e-6);

  const ds::Classification one = ds::classifyByProbability({1.0f}, {"only"});
  EXPECT_EQ(one.label, "only");
  EXPECT_FALSE(one.runnerUp.has_value());

  EXPECT_THROW(ds::classifyByProbability({}, {}), std::invalid_argument);
  EXPECT_THROW(ds::classifyByProbability({0.5f, 0.5f}, {"a"}), std::invalid_argument);
}

TEST(ReadLabels, ReadsOnePerLineSkippingBlanks) {
  const std::filesystem::path dir = std::filesystem::temp_directory_path() / "deskscope_labels_test";
  std::filesystem::create_directories(dir);
  const std::string path = (dir / "labels.txt").string();
  {
    std::ofstream out(path, std::ios::binary);
    out << "bell\r\ngame box\n\nwatch\n";
  }
  EXPECT_EQ(ds::readLabels(path), (std::vector<std::string>{"bell", "game box", "watch"}));
  {
    std::ofstream out(path, std::ios::binary);
    out << "\n\n";
  }
  EXPECT_THROW(ds::readLabels(path), std::runtime_error);
  EXPECT_THROW(ds::readLabels((dir / "missing.txt").string()), std::runtime_error);
  std::filesystem::remove_all(dir);

  EXPECT_EQ(ds::CnnRecogniser::labelsPathFor("models/object_classifier.onnx"),
            "models/object_classifier.labels.txt");
  EXPECT_EQ(ds::CnnRecogniser::labelsPathFor("net"), "net.labels.txt");
}

// ---------------------------------------------------------------------------
// The pipeline with another recogniser
// ---------------------------------------------------------------------------

TEST(ObjectPipeline, NamesWithTheRecogniserItIsGivenAndBack) {
  ds::ObjectPipeline p;
  const cv::Mat frame = frameWith(Shape::Bar, 30, {320, 240});

  auto sure = std::make_shared<FixedRecogniser>(0.9);
  p.setRecogniser(sure);
  EXPECT_EQ(&p.recogniser(), sure.get());
  ds::FrameResult r = p.process(frame);
  ASSERT_NE(r.primaryDetection(), nullptr);
  EXPECT_EQ(sure->calls, 1);
  EXPECT_EQ(r.primaryDetection()->displayLabel(), "thing");
  EXPECT_EQ(r.primaryDetection()->by, ds::RecogniserKind::Cnn);
  EXPECT_EQ(r.primaryDetection()->score, 0.9);

  // below its threshold, the same answer is unknown
  p.setRecogniser(std::make_shared<FixedRecogniser>(0.2));
  r = p.process(frame);
  EXPECT_EQ(r.primaryDetection()->status, ds::DetectionStatus::Unknown);
  ASSERT_TRUE(r.primaryDetection()->match.has_value());
  EXPECT_EQ(r.primaryDetection()->match->label, "thing");

  // and back to the shape database, which has learned nothing
  p.setRecogniser(nullptr);
  EXPECT_EQ(&p.recogniser(), &p.shape());
  r = p.process(frame);
  EXPECT_EQ(r.primaryDetection()->status, ds::DetectionStatus::Unknown);
  EXPECT_FALSE(r.primaryDetection()->match.has_value());
  EXPECT_EQ(r.primaryDetection()->by, ds::RecogniserKind::Shape);
}

TEST(ObjectPipeline, MeasuresWithoutNamingAndRecognisesOnRequest) {
  ds::ObjectPipeline p;
  teach(p);
  const cv::Mat frame = frameWith(Shape::Ellipse, 75, {300, 250});
  ds::FrameResult r = p.measure(frame);
  ASSERT_NE(r.primaryDetection(), nullptr);
  EXPECT_FALSE(r.primaryDetection()->match.has_value());
  p.recognise(frame, r);
  EXPECT_EQ(r.primaryDetection()->displayLabel(), "ellipse");
  EXPECT_EQ(r.primaryDetection()->displayLabel(), p.process(frame).primaryDetection()->displayLabel());
}

TEST(ObjectPipeline, LearnsOnlyThroughARecogniserThatCan) {
  ds::ObjectPipeline p;
  p.setRecogniser(std::make_shared<FixedRecogniser>(0.1));
  const cv::Mat frame = frameWith(Shape::Triangle, 0, {320, 240});
  const ds::FrameResult r = p.process(frame);
  ASSERT_NE(r.primaryDetection(), nullptr);
  EXPECT_FALSE(p.recogniser().canLearn());
  EXPECT_EQ(p.recogniser().examples(), nullptr);
  EXPECT_THROW(p.learn(frame, *r.primaryDetection(), "triangle"), std::logic_error);
  EXPECT_THROW(p.recogniser().describe(frame, *r.primaryDetection()), std::logic_error);

  // automatic learning waits however long an unknown object is held still
  ds::AutoLearner learner({2, 1, 3.0});
  for (int i = 0; i < 10; i++) EXPECT_FALSE(learner.update(frame, p.process(frame), p).has_value());
  EXPECT_TRUE(p.database().empty());
}

// ---------------------------------------------------------------------------
// The network recognisers, on synthetic shapes
// ---------------------------------------------------------------------------

TEST(EmbeddingRecogniser, WithoutOnnxRuntimeConstructingThrows) {
  if (ds::OnnxImageModel::available()) GTEST_SKIP() << "built with ONNX Runtime";
  EXPECT_THROW(ds::EmbeddingRecogniser(modelPath(ds::EmbeddingRecogniser::kModelFile)), std::runtime_error);
  EXPECT_THROW(ds::CnnRecogniser(modelPath(ds::CnnRecogniser::kModelFile)), std::runtime_error);
}

TEST(EmbeddingRecogniser, RecognisesShapesInNewPosesFromItsExamples) {
  const std::string path = modelPath(ds::EmbeddingRecogniser::kModelFile);
  REQUIRE_MODEL(path);
  auto embedding = std::make_shared<ds::EmbeddingRecogniser>(path);
  EXPECT_FALSE(embedding->ready());
  EXPECT_TRUE(embedding->canLearn());

  ds::ObjectPipeline p;
  p.setRecogniser(embedding);
  teach(p);
  ASSERT_EQ(embedding->examples()->size(), 12u);
  EXPECT_EQ(embedding->examples()->dimension(), 512u);

  for (Shape s : kLearned) {
    for (double angle : kTestAngles) {
      const cv::Mat frame = frameWith(s, angle, {280, 260}, 0.9);
      const ds::FrameResult r = p.process(frame);
      const ds::Detection* d = r.primaryDetection();
      ASSERT_NE(d, nullptr);
      ASSERT_TRUE(d->match.has_value());
      EXPECT_EQ(d->match->label, nameOf(s)) << angle << " deg";
      EXPECT_EQ(d->by, ds::RecogniserKind::Embedding);

      // stored at unit length
      const std::vector<float> e = embedding->embed(frame, *d);
      const double norm = std::sqrt(std::inner_product(e.begin(), e.end(), e.begin(), 0.0));
      EXPECT_NEAR(norm, 1.0, 1e-5);
    }
  }
}

TEST(EmbeddingRecogniser, AutoLearnsAnObjectHeldStill) {
  const std::string path = modelPath(ds::EmbeddingRecogniser::kModelFile);
  REQUIRE_MODEL(path);
  ds::ObjectPipeline p;
  auto embedding = std::make_shared<ds::EmbeddingRecogniser>(path);
  p.setRecogniser(embedding);
  teach(p);

  // with the threshold at zero distance, the triangle is unknown however
  // near it comes, and is learned once held still
  embedding->setThreshold(0.0);
  ds::AutoLearner learner({2, 1, 3.0});
  const cv::Mat frame = frameWith(Shape::Triangle, 15, {320, 240});
  std::optional<std::string> learned;
  for (int i = 0; i < 3 && !learned; i++) learned = learner.update(frame, p.process(frame), p);
  ASSERT_EQ(learned, std::optional<std::string>("object-1"));
  EXPECT_EQ(embedding->examples()->size(), 14u);
  EXPECT_TRUE(p.database().empty());  // the shape database is untouched
}

TEST(EmbeddingRecogniser, RefusesExamplesFromAnotherNetwork) {
  const std::string path = modelPath(ds::EmbeddingRecogniser::kModelFile);
  REQUIRE_MODEL(path);
  EXPECT_THROW(ds::EmbeddingRecogniser(path, smallDatabase()), std::invalid_argument);
}

TEST(CnnRecogniser, AnswersWithOneOfItsLabelsAndCannotLearn) {
  const std::string path = modelPath(ds::CnnRecogniser::kModelFile);
  REQUIRE_MODEL(path);
  const ds::CnnRecogniser cnn(path);
  EXPECT_TRUE(cnn.ready());
  EXPECT_FALSE(cnn.canLearn());
  const std::vector<std::string> labels = cnn.labels();
  ASSERT_FALSE(labels.empty());

  const cv::Mat frame = frameWith(Shape::Bar, 40, {320, 240});
  const ds::FrameResult r = ds::ObjectPipeline().measure(frame);
  ASSERT_NE(r.primaryDetection(), nullptr);
  const ds::Recognition answer = cnn.classify(frame, *r.primaryDetection());
  EXPECT_NE(std::find(labels.begin(), labels.end(), answer.match.label), labels.end());
  EXPECT_GE(answer.score, 0.0);
  EXPECT_LE(answer.score, 1.0);
  EXPECT_NEAR(answer.score, 1.0 - answer.match.distance, 1e-6);
  EXPECT_EQ(answer.unknown, answer.score < cnn.threshold());

  const std::vector<float> p = cnn.probabilities(frame, *r.primaryDetection());
  EXPECT_NEAR(std::accumulate(p.begin(), p.end(), 0.0), 1.0, 1e-4);
}
