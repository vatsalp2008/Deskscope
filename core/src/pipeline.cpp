// The frame pipeline and automatic learning. The reasoning behind the
// settings and the learning rules is in pipeline.h.

#include "deskscope/pipeline.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <utility>

#include "checks.h"

namespace deskscope {

namespace {

// The features of one region, measured inside its bounding box.
//
// computeRegionFeatures sweeps every pixel of the map it is given. Handing it
// only the region's box makes the cost follow the size of the object rather
// than the frame, which matters once several objects are in view. The box is
// a view, not a copy; only the positions need moving back into the frame.
RegionFeatures measureRegion(const cv::Mat& labels, const RegionStats& region) {
  RegionFeatures f = computeRegionFeatures(labels(region.box), region.id);
  const cv::Point2d offset(region.box.x, region.box.y);
  f.centroid += offset;
  for (cv::Point2f& corner : f.corners) {
    corner += cv::Point2f(static_cast<float>(offset.x), static_cast<float>(offset.y));
  }
  return f;
}

}  // namespace

std::string Detection::displayLabel() const {
  switch (status) {
    case DetectionStatus::Known:
      return match ? match->label : "unknown";
    case DetectionStatus::CutOff:
      return "cut off";
    case DetectionStatus::Unknown:
      break;
  }
  return "unknown";
}

const Detection* FrameResult::primaryDetection() const {
  if (!primary || *primary >= detections.size()) return nullptr;
  return &detections[*primary];
}

ObjectPipeline::ObjectPipeline(PipelineSettings settings, ObjectDB database)
    : settings_(settings), shape_(std::move(database)) {}

FrameResult ObjectPipeline::process(const cv::Mat& bgr) const {
  detail::requireType(bgr, CV_8UC3, "ObjectPipeline::process", "frame");
  FrameResult result = measure(bgr);
  recognise(bgr, result);
  return result;
}

FrameResult ObjectPipeline::measure(const cv::Mat& bgr) const {
  detail::requireType(bgr, CV_8UC3, "ObjectPipeline::measure", "frame");

  FrameResult result;
  const ThresholdResult t = thresholdFrame(bgr, settings_.saturationWeight, settings_.sampleStride);
  result.threshold = t.threshold;
  result.binary = cleanBinary(t.binary);
  result.regions = labelRegions(result.binary, std::max(0, settings_.minArea));
  result.primary = selectPrimaryRegion(result.regions.stats, bgr.size());

  result.detections.reserve(result.regions.stats.size());
  for (const RegionStats& region : result.regions.stats) {
    Detection d;
    d.region = region;
    d.features = measureRegion(result.regions.labels, region);
    d.featureVector = shapeFeatureVector(d.features);
    d.status = region.touchesBorder && !settings_.recogniseBorderRegions ? DetectionStatus::CutOff
                                                                         : DetectionStatus::Unknown;
    result.detections.push_back(std::move(d));
  }
  return result;
}

void ObjectPipeline::recognise(const cv::Mat& bgr, FrameResult& result) const {
  const Recogniser& r = recogniser();
  for (Detection& d : result.detections) {
    if (d.status == DetectionStatus::CutOff) continue;
    d.status = DetectionStatus::Unknown;
    d.match.reset();
    d.score.reset();
    d.by = r.kind();
    if (!r.ready()) continue;  // nothing to compare against yet

    Recognition answer = r.classify(bgr, d);
    d.status = answer.unknown ? DetectionStatus::Unknown : DetectionStatus::Known;
    d.match = std::move(answer.match);
    d.score = answer.score;
  }
}

void ObjectPipeline::learn(const cv::Mat& frame, const Detection& detection,
                           const std::string& label) {
  recogniser().learn(frame, detection, label);
}

std::string ObjectPipeline::nextObjectName() const {
  const std::vector<std::string> taken = recogniser().labels();
  const std::set<std::string> used(taken.begin(), taken.end());
  for (int n = 1;; n++) {
    std::string name = "object-" + std::to_string(n);
    if (used.count(name) == 0) return name;
  }
}

AutoLearner::AutoLearner(AutoLearnSettings settings) : settings_(settings) {
  settings_.samples = std::max(1, settings_.samples);
  settings_.every = std::max(1, settings_.every);
}

void AutoLearner::reset() {
  armed_ = true;
  streak_ = 0;
  lastCentroid_.reset();
  samples_.clear();
  samplesFor_ = nullptr;
}

std::optional<std::string> AutoLearner::update(const cv::Mat& frame, const FrameResult& result,
                                               ObjectPipeline& pipeline) {
  const Detection* d = result.primaryDetection();
  Recogniser& recogniser = pipeline.recogniser();

  // Nothing measurable in view: the object has gone, so the next one placed
  // may be learned. A recogniser that cannot learn is treated the same way,
  // so switching to one that can starts afresh.
  if (d == nullptr || d->status == DetectionStatus::CutOff || !recogniser.canLearn()) {
    reset();
    return std::nullopt;
  }
  if (samplesFor_ != &recogniser) {
    samples_.clear();
    streak_ = 0;
    samplesFor_ = &recogniser;
  }

  const cv::Point2d c = d->region.centroid;
  const bool still =
      lastCentroid_ && std::hypot(c.x - lastCentroid_->x, c.y - lastCentroid_->y) < settings_.stillPixels;
  lastCentroid_ = c;

  // Any frame that breaks a condition starts the count again, so the samples
  // always come from one unbroken stretch of the object at rest.
  if (!armed_ || d->status != DetectionStatus::Unknown || !still) {
    streak_ = 0;
    samples_.clear();
    return std::nullopt;
  }

  streak_++;
  if (streak_ % settings_.every == 0) samples_.push_back(recogniser.describe(frame, *d));
  if (collected() < settings_.samples) return std::nullopt;

  const std::string name = pipeline.nextObjectName();
  for (const std::vector<float>& s : samples_) recogniser.examples()->add(name, s);
  armed_ = false;
  streak_ = 0;
  samples_.clear();
  return name;
}

}  // namespace deskscope
