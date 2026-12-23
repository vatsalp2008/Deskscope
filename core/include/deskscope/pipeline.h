// The object pipeline: one frame in, every object on the desk found, measured
// and named.
//
// This strings together the stages of segment.h, shape.h and recognise.h in
// the order a frame needs them: threshold, clean up, label the regions,
// measure each one, then ask the object database what it is and whether it
// is anything known at all.
//
// Like the rest of core it is pure: no camera, no window and no clock. The
// app feeds it camera frames and the tools feed it image files, and both get
// the same answer for the same pixels. That is what lets an evaluation run by
// a tool stand for what the live program does.
//
// Invalid input throws std::invalid_argument naming the function.
#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "deskscope/recognise.h"
#include "deskscope/segment.h"
#include "deskscope/shape.h"

namespace deskscope {

// What the pipeline does with a frame. The defaults suit a 640x480 camera
// looking down at objects on white paper.
struct PipelineSettings {
  // Thresholding, as for thresholdFrame.
  float saturationWeight = 0.6f;
  int sampleStride = 4;

  // Regions smaller than this many pixels are noise, not objects. At 640x480
  // an object under the camera covers thousands of pixels, so the floor can
  // sit well above anything cleanup leaves behind without risking a real
  // object.
  int minArea = 1000;

  // Whether a region touching the frame edge is recognised.
  //
  // Off by default. A region that runs off the frame is cut off, so its
  // features describe the visible fragment, and the usual cause is a hand
  // still on the object, joining it to an arm that leaves the frame.
  // Recognising it, or worse learning it, would store "watch plus forearm"
  // as "watch", and nothing later would show that it happened. The region is
  // still reported, with the status CutOff, so the display can say why
  // nothing is named. Turn it on only when objects are deliberately larger
  // than the frame.
  bool recogniseBorderRegions = false;

  // The classifier: nearest neighbour, or a vote among the k nearest.
  bool useKnn = false;
  int k = 3;

  // How far outside the nearest known object a region may sit, in units of
  // that object's own radius (ObjectDB::novelty), before it is called
  // unknown. Tuned on frames of trained and never-trained objects; the
  // deskscope-eval tool's --sweep measures the trade-off for a database.
  double noveltyThreshold = 2.5;
};

enum class DetectionStatus {
  Known,    // matched a learned object within the novelty threshold
  Unknown,  // unlike every learned object, or nothing is learned yet
  CutOff,   // touches the frame edge, so not recognised; see PipelineSettings
};

// One object region in a frame.
struct Detection {
  RegionStats region;                // area, centroid, box, border contact
  RegionFeatures features;           // shape and the oriented box
  std::vector<float> featureVector;  // shapeFeatureVector(features): what the database stores
  DetectionStatus status = DetectionStatus::Unknown;

  // The database's answer. Set for every region that is not cut off once
  // anything has been learned. For an Unknown detection it is the nearest
  // guess, kept because how near the miss was is worth showing.
  std::optional<Classification> match;

  // ObjectDB::novelty of featureVector; set together with match.
  std::optional<double> novelty;

  bool known() const { return status == DetectionStatus::Known; }

  // What to call it on screen: the matched label when known, otherwise
  // "unknown" or "cut off".
  std::string displayLabel() const;
};

// Everything the pipeline found in one frame.
struct FrameResult {
  int threshold = 0;   // the cut ISODATA chose
  cv::Mat binary;      // after cleanup, 8UC1, object 255
  RegionMap regions;   // regions of at least minArea pixels

  // One per region, in the order of regions.stats.
  std::vector<Detection> detections;

  // Index into detections of the object placed under the camera, as chosen
  // by selectPrimaryRegion; nothing when the frame holds no region.
  std::optional<std::size_t> primary;

  // The primary detection, or nullptr.
  const Detection* primaryDetection() const;
};

// The pipeline and the object database it recognises against.
//
// It owns the database, so learning an object changes what the next frame is
// recognised as, with no second copy to keep in step.
class ObjectPipeline {
 public:
  explicit ObjectPipeline(PipelineSettings settings = {}, ObjectDB database = {});

  // Runs every stage on one frame.
  //
  // bgr: 8UC3.
  FrameResult process(const cv::Mat& bgr) const;

  PipelineSettings& settings() { return settings_; }
  const PipelineSettings& settings() const { return settings_; }
  ObjectDB& database() { return db_; }
  const ObjectDB& database() const { return db_; }

  // Adds a detection to the database under label: how the object under the
  // camera gets its name.
  //
  // Throws std::invalid_argument if the detection is cut off (its features
  // describe a fragment, not the object) or the label is not one the
  // database can store; see ObjectDB::add.
  void learn(const Detection& detection, const std::string& label);

  // The name for an object learned without being named: "object-N" with the
  // smallest N from 1 that is not already a label.
  std::string nextObjectName() const;

 private:
  PipelineSettings settings_;
  ObjectDB db_;
};

// How patient automatic learning is.
struct AutoLearnSettings {
  int samples = 5;           // measurements stored per object
  int every = 4;             // frames between measurements
  double stillPixels = 3.0;  // centroid movement per frame that still counts as still
};

// Learns objects nobody has named.
//
// An object is learned once it has been unknown, whole inside the frame and
// still for long enough to collect `samples` measurements, one every `every`
// frames: about two thirds of a second at 30 frames a second with the
// defaults. Still means the centroid moved less than `stillPixels` since the
// previous frame. A hand setting an object down moves it far more than that,
// and a resting object jitters by well under a pixel, so the samples are of
// the object at rest, never of it on its way in.
//
// Several samples rather than one, because a single frame can catch a
// shadow or a reflection, and the category radius in ObjectDB::novelty needs
// some spread to be meaningful.
//
// Once an object has been learned nothing more is learned until the frame
// holds no measurable object, so one placement is never learned twice.
//
// Counts frames, not seconds, so it behaves the same on a replayed recording
// as it did live.
class AutoLearner {
 public:
  explicit AutoLearner(AutoLearnSettings settings = {});

  // Feeds one processed frame. When the primary object has been unknown and
  // still for long enough, adds its samples to the pipeline's database under
  // pipeline.nextObjectName() and returns that name.
  std::optional<std::string> update(const FrameResult& frame, ObjectPipeline& pipeline);

  // Measurements collected for the object now in view, 0 to settings().samples.
  int collected() const { return static_cast<int>(samples_.size()); }

  // True while an object is being measured, for display.
  bool collecting() const { return armed_ && streak_ > 0; }

  // Forgets the object in view and re-arms. Call when learning is switched
  // on or the source changes.
  void reset();

  const AutoLearnSettings& settings() const { return settings_; }

 private:
  AutoLearnSettings settings_;
  bool armed_ = true;
  int streak_ = 0;
  std::optional<cv::Point2d> lastCentroid_;
  std::vector<std::vector<float>> samples_;
};

}  // namespace deskscope
