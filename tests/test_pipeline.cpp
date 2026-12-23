// The frame pipeline on synthetic scenes: shapes learned from some poses are
// recognised in others, an unseen shape is called unknown, cut-off regions
// are reported but not recognised, and automatic learning adds new objects.
// Also the overlay drawn from its results.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "deskscope/overlay.h"
#include "deskscope/pipeline.h"
#include "synthetic.h"

namespace ds = deskscope;

namespace {

const cv::Scalar kInk(30, 30, 30);

// The shapes the tests learn and look for. All are elongated or asymmetric:
// a shape with rotational symmetry has a second Hu moment of essentially
// zero, whose logarithm is rasterisation noise.
enum class Shape { L, Bar, Ellipse, Triangle };

const char* nameOf(Shape s) {
  switch (s) {
    case Shape::L: return "L";
    case Shape::Bar: return "bar";
    case Shape::Ellipse: return "ellipse";
    case Shape::Triangle: return "triangle";
  }
  return "";
}

struct Pose {
  double angle;  // degrees
  double scale;
  cv::Point2d centre;
};

// Draws one dark shape on img.
void drawShape(cv::Mat& img, Shape shape, const Pose& p) {
  switch (shape) {
    case Shape::L:
      cv::fillPoly(img, std::vector<std::vector<cv::Point>>{synthetic::lShape(p.centre, p.angle, p.scale)},
                   kInk);
      return;
    case Shape::Bar:  // 4:1
      cv::fillPoly(img,
                   std::vector<std::vector<cv::Point>>{
                       synthetic::rotatedRect(p.centre, 90 * p.scale, 22 * p.scale, p.angle)},
                   kInk);
      return;
    case Shape::Ellipse:  // 2:1
      cv::ellipse(img, cv::Point(cvRound(p.centre.x), cvRound(p.centre.y)),
                  cv::Size(cvRound(80 * p.scale), cvRound(40 * p.scale)), p.angle, 0, 360, kInk, -1);
      return;
    case Shape::Triangle: {  // right-angled, never learned
      const double base[3][2] = {{-70, -35}, {70, -35}, {-70, 45}};
      const double a = p.angle * CV_PI / 180.0;
      std::vector<cv::Point> pts;
      for (const auto& v : base) {
        const double x = v[0] * p.scale, y = v[1] * p.scale;
        pts.emplace_back(cvRound(p.centre.x + x * std::cos(a) - y * std::sin(a)),
                         cvRound(p.centre.y + x * std::sin(a) + y * std::cos(a)));
      }
      cv::fillPoly(img, std::vector<std::vector<cv::Point>>{pts}, kInk);
      return;
    }
  }
}

// A 640x480 frame of paper with one shape on it.
cv::Mat frameWith(Shape shape, const Pose& p) {
  cv::Mat img(480, 640, CV_8UC3, synthetic::kPaper);
  drawShape(img, shape, p);
  return img;
}

// Poses to learn from, and different ones to recognise: other angles, sizes
// and positions, so a match cannot come from the pixels being the same.
const std::vector<Pose> kTrainPoses = {
    {0, 1.0, {320, 240}}, {50, 0.85, {250, 200}}, {100, 1.15, {380, 260}}, {160, 1.0, {300, 280}}};
const std::vector<Pose> kTestPoses = {{25, 0.9, {200, 180}},
                                      {75, 1.1, {420, 300}},
                                      {130, 1.0, {330, 220}},
                                      {210, 1.2, {300, 250}},
                                      {300, 0.8, {450, 200}}};

const Shape kLearned[] = {Shape::L, Shape::Bar, Shape::Ellipse};

// A pipeline that has learned the L, the bar and the ellipse from the
// training poses, each through the whole pipeline as a camera frame would go.
ds::ObjectPipeline trainedPipeline() {
  ds::ObjectPipeline p;
  for (Shape s : kLearned) {
    for (const Pose& pose : kTrainPoses) {
      const cv::Mat frame = frameWith(s, pose);
      const ds::FrameResult r = p.process(frame);
      const ds::Detection* d = r.primaryDetection();
      if (d == nullptr) throw std::runtime_error("training frame did not segment");
      p.learn(frame, *d, nameOf(s));
    }
  }
  return p;
}

}  // namespace

TEST(ObjectPipeline, RecognisesShapesInNewPosesFromOtherExamples) {
  ds::ObjectPipeline p = trainedPipeline();
  ASSERT_EQ(p.database().size(), 12u);

  for (const bool knn : {false, true}) {
    p.shape().settings().useKnn = knn;
    for (Shape s : kLearned) {
      for (const Pose& pose : kTestPoses) {
        const ds::FrameResult r = p.process(frameWith(s, pose));
        ASSERT_EQ(r.detections.size(), 1u);
        const ds::Detection* d = r.primaryDetection();
        ASSERT_NE(d, nullptr);
        EXPECT_EQ(d->status, ds::DetectionStatus::Known)
            << nameOf(s) << " at " << pose.angle << " deg, knn " << knn;
        EXPECT_EQ(d->displayLabel(), nameOf(s)) << pose.angle << " deg, knn " << knn;
        ASSERT_TRUE(d->score.has_value());
        // measured at most 0.64 radii for these poses, against 2.5 allowed
        EXPECT_LT(*d->score, 1.0);
      }
    }
  }
}

TEST(ObjectPipeline, FindsAndNamesEveryObjectInAScene) {
  const ds::ObjectPipeline p = trainedPipeline();

  cv::Mat img(480, 640, CV_8UC3, synthetic::kPaper);
  drawShape(img, Shape::L, {35, 0.9, {150, 140}});
  drawShape(img, Shape::Bar, {120, 1.0, {470, 150}});
  drawShape(img, Shape::Ellipse, {-20, 1.2, {320, 350}});

  const ds::FrameResult r = p.process(img);
  ASSERT_EQ(r.detections.size(), 3u);
  std::vector<std::string> names;
  for (const ds::Detection& d : r.detections) {
    EXPECT_TRUE(d.known());
    names.push_back(d.displayLabel());
  }
  std::sort(names.begin(), names.end());
  EXPECT_EQ(names, (std::vector<std::string>{"L", "bar", "ellipse"}));

  // the primary object is the largest: the ellipse at 1.2 times
  ASSERT_NE(r.primaryDetection(), nullptr);
  EXPECT_EQ(r.primaryDetection()->displayLabel(), "ellipse");
}

TEST(ObjectPipeline, FlagsAnUnseenShapeAsUnknown) {
  ds::ObjectPipeline p = trainedPipeline();

  for (const Pose& pose : kTestPoses) {
    const ds::FrameResult r = p.process(frameWith(Shape::Triangle, pose));
    const ds::Detection* d = r.primaryDetection();
    ASSERT_NE(d, nullptr);
    EXPECT_EQ(d->status, ds::DetectionStatus::Unknown) << pose.angle << " deg";
    EXPECT_EQ(d->displayLabel(), "unknown");
    // the classifier still has a nearest guess; it is the novelty that
    // refuses it
    ASSERT_TRUE(d->match.has_value());
    ASSERT_TRUE(d->score.has_value());
    EXPECT_GT(*d->score, p.recogniser().threshold());
  }

  // The threshold is what decides: raised past the triangle's novelty
  // (measured at 9 to 10 radii), the nearest guess is accepted.
  p.recogniser().setThreshold(50.0);
  const ds::FrameResult r = p.process(frameWith(Shape::Triangle, kTestPoses[0]));
  ASSERT_NE(r.primaryDetection(), nullptr);
  EXPECT_TRUE(r.primaryDetection()->known());
}

TEST(ObjectPipeline, CallsEverythingUnknownBeforeAnythingIsLearned) {
  const ds::ObjectPipeline p;
  const ds::FrameResult r = p.process(frameWith(Shape::L, kTrainPoses[0]));
  const ds::Detection* d = r.primaryDetection();
  ASSERT_NE(d, nullptr);
  EXPECT_EQ(d->status, ds::DetectionStatus::Unknown);
  EXPECT_FALSE(d->match.has_value());
  EXPECT_FALSE(d->score.has_value());
}

TEST(ObjectPipeline, ReportsButDoesNotRecogniseRegionsCutOffByTheFrameEdge) {
  ds::ObjectPipeline p = trainedPipeline();
  // a bar running off the left edge, as an arm reaching in would
  const cv::Mat img = frameWith(Shape::Bar, {0, 1.0, {40, 240}});

  const ds::FrameResult r = p.process(img);
  ASSERT_EQ(r.detections.size(), 1u);
  const ds::Detection& d = r.detections[0];
  EXPECT_TRUE(d.region.touchesBorder);
  EXPECT_EQ(d.status, ds::DetectionStatus::CutOff);
  EXPECT_EQ(d.displayLabel(), "cut off");
  EXPECT_FALSE(d.match.has_value());
  EXPECT_THROW(p.learn(img, d, "bar"), std::invalid_argument);
  EXPECT_EQ(p.database().size(), 12u);

  p.settings().recogniseBorderRegions = true;
  const ds::FrameResult kept = p.process(img);
  ASSERT_EQ(kept.detections.size(), 1u);
  EXPECT_NE(kept.detections[0].status, ds::DetectionStatus::CutOff);
  EXPECT_TRUE(kept.detections[0].match.has_value());
}

TEST(ObjectPipeline, ReturnsEveryStageItRan) {
  const ds::ObjectPipeline p;
  cv::Mat img(480, 640, CV_8UC3, synthetic::kPaper);
  drawShape(img, Shape::L, {35, 0.9, {150, 140}});
  drawShape(img, Shape::Ellipse, {-20, 1.2, {420, 330}});
  // a speck below the minimum area: thresholded, but not an object
  cv::circle(img, cv::Point(560, 60), 8, kInk, -1);

  const ds::FrameResult r = p.process(img);
  EXPECT_GT(r.threshold, 30);
  EXPECT_LT(r.threshold, 245);
  ASSERT_EQ(r.binary.type(), CV_8UC1);
  EXPECT_EQ(r.binary.size(), img.size());
  EXPECT_EQ(r.regions.labels.size(), img.size());
  ASSERT_EQ(r.regions.stats.size(), 2u);
  ASSERT_EQ(r.detections.size(), 2u);

  for (std::size_t i = 0; i < r.detections.size(); i++) {
    const ds::Detection& d = r.detections[i];
    EXPECT_EQ(d.region.id, r.regions.stats[i].id);
    // Measured inside the region's box, then moved back into the frame: the
    // same as measuring over the whole map.
    const ds::RegionFeatures whole = ds::computeRegionFeatures(r.regions.labels, d.region.id);
    EXPECT_NEAR(d.features.centroid.x, whole.centroid.x, 1e-9);
    EXPECT_NEAR(d.features.centroid.y, whole.centroid.y, 1e-9);
    EXPECT_NEAR(d.features.percentFilled, whole.percentFilled, 1e-9);
    EXPECT_NEAR(d.features.hu2, whole.hu2, 1e-9);
    for (int c = 0; c < 4; c++) {
      EXPECT_NEAR(d.features.corners[c].x, whole.corners[c].x, 1e-3);
      EXPECT_NEAR(d.features.corners[c].y, whole.corners[c].y, 1e-3);
    }
    EXPECT_EQ(d.featureVector, ds::shapeFeatureVector(d.features));
  }
}

TEST(ObjectPipeline, FindsNothingToRecogniseOnBlankPaper) {
  // With no object, the per-frame threshold has only the paper to split, so
  // whatever it marks spreads to the frame edge. That has to come out as cut
  // off, never as an object to name or learn.
  ds::ObjectPipeline p = trainedPipeline();
  const cv::Mat paper(480, 640, CV_8UC3, synthetic::kPaper);
  const ds::FrameResult r = p.process(paper);
  for (const ds::Detection& d : r.detections) {
    EXPECT_EQ(d.status, ds::DetectionStatus::CutOff);
    EXPECT_THROW(p.learn(paper, d, "paper"), std::invalid_argument);
  }
}

TEST(ObjectPipeline, RejectsBadInput) {
  const ds::ObjectPipeline p;
  EXPECT_THROW(p.process(cv::Mat()), std::invalid_argument);
  EXPECT_THROW(p.process(cv::Mat(48, 64, CV_8UC1, cv::Scalar(0))), std::invalid_argument);
}

TEST(ObjectPipeline, NamesUnnamedObjectsWithTheFirstFreeNumber) {
  ds::ObjectPipeline p;
  EXPECT_EQ(p.nextObjectName(), "object-1");
  p.database().add("object-1", {1, 2});
  p.database().add("object-3", {2, 1});
  EXPECT_EQ(p.nextObjectName(), "object-2");
  p.database().add("object-2", {3, 3});
  EXPECT_EQ(p.nextObjectName(), "object-4");
}

TEST(AutoLearner, LearnsAnUnknownObjectHeldStill) {
  ds::ObjectPipeline p = trainedPipeline();
  ds::AutoLearner learner;
  const ds::AutoLearnSettings& s = learner.settings();
  const cv::Mat frame = frameWith(Shape::Triangle, kTestPoses[2]);

  // The first frame only sets where the object is; every frame after that it
  // is still, and a sample is taken every `every` frames.
  const int needed = 1 + s.samples * s.every;
  std::optional<std::string> learned;
  for (int i = 1; i <= needed; i++) {
    learned = learner.update(frame, p.process(frame), p);
    if (i < needed) {
      ASSERT_FALSE(learned.has_value()) << "learned after only " << i << " frames";
    }
  }
  ASSERT_TRUE(learned.has_value());
  EXPECT_EQ(*learned, "object-1");
  EXPECT_EQ(p.database().size(), 12u + static_cast<std::size_t>(s.samples));
  EXPECT_EQ(p.database().labels(), (std::vector<std::string>{"L", "bar", "ellipse", "object-1"}));

  // the triangle is now known, in other poses too
  for (const Pose& pose : kTestPoses) {
    const ds::FrameResult r = p.process(frameWith(Shape::Triangle, pose));
    ASSERT_NE(r.primaryDetection(), nullptr);
    EXPECT_TRUE(r.primaryDetection()->known()) << pose.angle << " deg";
    EXPECT_EQ(r.primaryDetection()->displayLabel(), "object-1");
  }
  // and what was known before still is
  const ds::FrameResult bar = p.process(frameWith(Shape::Bar, kTestPoses[1]));
  ASSERT_NE(bar.primaryDetection(), nullptr);
  EXPECT_EQ(bar.primaryDetection()->displayLabel(), "bar");
}

namespace {

// A quicker learner for the tests that only check when learning happens:
// two samples, one every other frame.
const ds::AutoLearnSettings kQuick{2, 2, 3.0};

}  // namespace

TEST(AutoLearner, IgnoresKnownObjectsAndObjectsOnTheMove) {
  ds::ObjectPipeline p = trainedPipeline();
  ds::AutoLearner learner(kQuick);
  const int needed = 1 + kQuick.samples * kQuick.every;

  const cv::Mat known = frameWith(Shape::L, kTestPoses[0]);
  for (int i = 0; i < 3 * needed; i++) {
    ASSERT_FALSE(learner.update(known, p.process(known), p).has_value());
  }

  // an unknown object sliding 6 pixels a frame never counts as still
  for (int i = 0; i < 3 * needed; i++) {
    const cv::Mat moving = frameWith(Shape::Triangle, {30, 1.0, {150.0 + 6 * i, 240}});
    ASSERT_FALSE(learner.update(moving, p.process(moving), p).has_value()) << "frame " << i;
  }
  EXPECT_EQ(p.database().size(), 12u);
}

TEST(AutoLearner, LearnsAgainOnlyOnceTheObjectHasLeft) {
  ds::ObjectPipeline p = trainedPipeline();
  ds::AutoLearner learner(kQuick);
  const int needed = 1 + kQuick.samples * kQuick.every;

  const cv::Mat triangle = frameWith(Shape::Triangle, kTestPoses[2]);
  std::optional<std::string> learned;
  for (int i = 0; i < needed; i++) learned = learner.update(triangle, p.process(triangle), p);
  ASSERT_EQ(learned, std::optional<std::string>("object-1"));

  // With the threshold below any novelty, so that everything is unknown, the
  // same object left in place is still not learned a second time...
  p.recogniser().setThreshold(-1.0);
  for (int i = 0; i < 3 * needed; i++) {
    ASSERT_FALSE(learner.update(triangle, p.process(triangle), p).has_value());
  }

  // ...until it leaves the frame, and then it is learned afresh.
  const cv::Mat paper(480, 640, CV_8UC3, synthetic::kPaper);
  learner.update(paper, p.process(paper), p);
  for (int i = 0; i < needed; i++) learned = learner.update(triangle, p.process(triangle), p);
  EXPECT_EQ(learned, std::optional<std::string>("object-2"));
}

namespace {

// Pixels within 20 grey levels of the colour a status is drawn in.
int pixelsInColourOf(const cv::Mat& img, ds::DetectionStatus status) {
  const cv::Scalar c = ds::statusColour(status);
  cv::Mat near;
  cv::inRange(img, c - cv::Scalar::all(20), c + cv::Scalar::all(20), near);
  return cv::countNonZero(near);
}

}  // namespace

TEST(Overlay, DrawsKnownAndUnknownObjectsInTheirColours) {
  const ds::ObjectPipeline p = trainedPipeline();

  cv::Mat img(480, 640, CV_8UC3, synthetic::kPaper);
  drawShape(img, Shape::Bar, {30, 1.0, {460, 300}});       // known
  drawShape(img, Shape::Triangle, {0, 0.9, {200, 300}});   // unknown
  drawShape(img, Shape::Ellipse, {0, 1.0, {600, 60}});     // cut off at the corner
  const ds::FrameResult r = p.process(img);
  ASSERT_EQ(r.detections.size(), 3u);

  cv::Mat drawn = img.clone();
  EXPECT_NO_THROW(ds::drawDetections(drawn, r));
  EXPECT_GT(pixelsInColourOf(drawn, ds::DetectionStatus::Known), 30);
  EXPECT_GT(pixelsInColourOf(drawn, ds::DetectionStatus::Unknown), 30);
  // the cut-off region is not the primary, so it is background and left out
  EXPECT_EQ(pixelsInColourOf(drawn, ds::DetectionStatus::CutOff), 0);
}

TEST(Overlay, DrawsACutOffPrimaryObject) {
  const ds::ObjectPipeline p = trainedPipeline();
  const cv::Mat img = frameWith(Shape::Ellipse, {0, 1.0, {600, 60}});
  const ds::FrameResult r = p.process(img);
  ASSERT_NE(r.primaryDetection(), nullptr);
  ASSERT_EQ(r.primaryDetection()->status, ds::DetectionStatus::CutOff);

  cv::Mat drawn = img.clone();
  ds::drawDetections(drawn, r);
  EXPECT_GT(pixelsInColourOf(drawn, ds::DetectionStatus::CutOff), 30);
}

TEST(Overlay, DrawsAtTheEdgesAndOnEmptyResults) {
  const ds::ObjectPipeline p = trainedPipeline();
  // objects hard against the top and bottom, where the labels have to move
  cv::Mat img(480, 640, CV_8UC3, synthetic::kPaper);
  drawShape(img, Shape::Bar, {0, 1.0, {320, 30}});
  drawShape(img, Shape::L, {90, 1.0, {320, 420}});
  const ds::FrameResult r = p.process(img);
  cv::Mat drawn = img.clone();
  EXPECT_NO_THROW(ds::drawDetections(drawn, r));
  for (const ds::Detection& d : r.detections) {
    EXPECT_NO_THROW(ds::drawDetection(drawn, d, true));
    EXPECT_NO_THROW(ds::drawDetection(drawn, d, false));
  }

  const ds::FrameResult blank = p.process(cv::Mat(480, 640, CV_8UC3, synthetic::kPaper));
  cv::Mat out(480, 640, CV_8UC3, synthetic::kPaper);
  EXPECT_NO_THROW(ds::drawDetections(out, blank));
}

TEST(Overlay, RejectsBadInput) {
  const ds::ObjectPipeline p = trainedPipeline();
  const ds::FrameResult r = p.process(frameWith(Shape::L, kTestPoses[0]));

  cv::Mat grey(480, 640, CV_8UC1, cv::Scalar(0));
  EXPECT_THROW(ds::drawDetections(grey, r), std::invalid_argument);
  cv::Mat small(240, 320, CV_8UC3, cv::Scalar::all(0));
  EXPECT_THROW(ds::drawDetections(small, r), std::invalid_argument);
  cv::Mat empty;
  EXPECT_THROW(ds::drawOutlinedText(empty, "x", {10, 10}, 1.0, cv::Scalar::all(255)),
               std::invalid_argument);
}
