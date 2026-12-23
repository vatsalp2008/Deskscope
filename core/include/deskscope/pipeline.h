// The object pipeline: one frame in, every object on the desk found, measured
// and named.
//
// This strings together the stages of segment.h, shape.h and recogniser.h in
// the order a frame needs them: threshold, clean up, label the regions,
// measure each one, then ask a recogniser what it is and whether it is
// anything known at all. The recogniser is the shape database unless another
// is chosen.
//
// Like the rest of core it is pure: no camera, no window and no clock. The
// app feeds it camera frames and the tools feed it image files, and both get
// the same answer for the same pixels. That is what lets an evaluation run by
// a tool stand for what the live program does.
//
// Invalid input throws std::invalid_argument naming the function.
#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "deskscope/detection.h"
#include "deskscope/recognise.h"
#include "deskscope/recogniser.h"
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

// The pipeline and the recogniser that names what it finds.
//
// It owns the shape recogniser and its database, so learning an object
// changes what the next frame is recognised as, with no second copy to keep
// in step. Another recogniser can be set in its place; the shape one stays,
// ready to be switched back to.
class ObjectPipeline {
 public:
  // database: the shape recogniser's examples.
  explicit ObjectPipeline(PipelineSettings settings = {}, ObjectDB database = {});

  // Runs every stage on one frame: measure, then name.
  //
  // bgr: 8UC3.
  FrameResult process(const cv::Mat& bgr) const;

  // Every stage but naming: each detection comes back Unknown with no match,
  // or CutOff. Followed by recognise, the same as process; apart, so an
  // evaluation can measure a frame once and try several recognisers on the
  // same regions.
  FrameResult measure(const cv::Mat& bgr) const;

  // Names every detection that is not cut off with the active recogniser,
  // replacing any earlier answer. If the recogniser is not ready, they are
  // left Unknown with no match.
  //
  // bgr: the 8UC3 frame result was measured from.
  void recognise(const cv::Mat& bgr, FrameResult& result) const;

  PipelineSettings& settings() { return settings_; }
  const PipelineSettings& settings() const { return settings_; }

  // The shape recogniser: the default, and the one that needs no network.
  ShapeRecogniser& shape() { return shape_; }
  const ShapeRecogniser& shape() const { return shape_; }

  // The shape recogniser's database.
  ObjectDB& database() { return shape_.database(); }
  const ObjectDB& database() const { return shape_.database(); }

  // The recogniser that names detections: the shape one unless another was
  // set.
  Recogniser& recogniser() { return other_ ? *other_ : static_cast<Recogniser&>(shape_); }
  const Recogniser& recogniser() const {
    return other_ ? *other_ : static_cast<const Recogniser&>(shape_);
  }

  // Names detections with another recogniser from now on, or with the shape
  // one again if nullptr. Shared rather than handed over, so the app can keep
  // every recogniser it has loaded and switch between them without loading a
  // network again.
  void setRecogniser(std::shared_ptr<Recogniser> recogniser) { other_ = std::move(recogniser); }

  // Teaches the active recogniser a detection under label: how the object
  // under the camera gets its name. See Recogniser::learn for the errors;
  // notably the CNN cannot learn.
  //
  // frame: the 8UC3 frame the detection was measured in.
  void learn(const cv::Mat& frame, const Detection& detection, const std::string& label);

  // The name for an object learned without being named: "object-N" with the
  // smallest N from 1 that is not already a label of the active recogniser.
  std::string nextObjectName() const;

 private:
  PipelineSettings settings_;
  ShapeRecogniser shape_;
  std::shared_ptr<Recogniser> other_;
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
  // still for long enough, adds its samples to the active recogniser under
  // pipeline.nextObjectName() and returns that name.
  //
  // A sample is what that recogniser stores (Recogniser::describe): the
  // shape features, or the embedding. A recogniser that cannot learn is
  // never fed, and switching recognisers starts the count again, since
  // samples of one kind mean nothing to another.
  //
  // frame: the 8UC3 frame result came from.
  std::optional<std::string> update(const cv::Mat& frame, const FrameResult& result,
                                    ObjectPipeline& pipeline);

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
  const Recogniser* samplesFor_ = nullptr;  // whose samples they are
};

}  // namespace deskscope
