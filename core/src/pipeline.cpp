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
    : settings_(settings), db_(std::move(database)) {}

FrameResult ObjectPipeline::process(const cv::Mat& bgr) const {
  detail::requireType(bgr, CV_8UC3, "ObjectPipeline::process", "frame");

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

    if (region.touchesBorder && !settings_.recogniseBorderRegions) {
      d.status = DetectionStatus::CutOff;
    } else if (db_.empty()) {
      d.status = DetectionStatus::Unknown;  // nothing to compare against yet
    } else {
      d.match = settings_.useKnn ? db_.classifyKnn(d.featureVector, settings_.k)
                                 : db_.classify(d.featureVector);
      d.novelty = db_.novelty(d.featureVector);
      // The novelty test decides known or unknown whichever classifier named
      // the object, because it is the part judged against objects never
      // learned.
      d.status = *d.novelty > settings_.noveltyThreshold ? DetectionStatus::Unknown
                                                         : DetectionStatus::Known;
    }
    result.detections.push_back(std::move(d));
  }
  return result;
}

void ObjectPipeline::learn(const Detection& detection, const std::string& label) {
  detail::require(detection.status != DetectionStatus::CutOff, "ObjectPipeline::learn",
                  "the object runs off the edge of the frame, so its features describe a "
                  "fragment of it");
  db_.add(label, detection.featureVector);
}

std::string ObjectPipeline::nextObjectName() const {
  const std::vector<std::string> taken = db_.labels();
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
}

std::optional<std::string> AutoLearner::update(const FrameResult& frame,
                                               ObjectPipeline& pipeline) {
  const Detection* d = frame.primaryDetection();

  // Nothing measurable in view: the object has gone, so the next one placed
  // may be learned.
  if (d == nullptr || d->status == DetectionStatus::CutOff) {
    reset();
    return std::nullopt;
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
  if (streak_ % settings_.every == 0) samples_.push_back(d->featureVector);
  if (collected() < settings_.samples) return std::nullopt;

  const std::string name = pipeline.nextObjectName();
  for (const std::vector<float>& s : samples_) pipeline.database().add(name, s);
  armed_ = false;
  streak_ = 0;
  samples_.clear();
  return name;
}

}  // namespace deskscope
