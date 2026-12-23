// What the command-line tools share: reading an image file and measuring the
// object in it exactly as the live app measures a camera frame.
#pragma once

#include <string>

#include <opencv2/imgcodecs.hpp>

#include "deskscope/pipeline.h"

namespace deskscope::tools {

// What became of one image.
enum class FrameOutcome {
  Measured,    // the primary object is whole inside the frame
  Unreadable,  // not an image OpenCV can decode
  NoObject,    // nothing large enough to be an object
  CutOff,      // the primary object runs off the frame, usually because a hand is on it
};

inline const char* outcomeName(FrameOutcome outcome) {
  switch (outcome) {
    case FrameOutcome::Measured: return "measured";
    case FrameOutcome::Unreadable: return "unreadable";
    case FrameOutcome::NoObject: return "no object";
    case FrameOutcome::CutOff: return "cut off";
  }
  return "";
}

struct PrimaryMeasurement {
  FrameOutcome outcome = FrameOutcome::NoObject;
  Detection detection;  // the primary object; meaningful when outcome is Measured
};

// Runs the pipeline on an image file and returns its primary object: the
// one a person places under the camera, which is what a training still or a
// recorded frame is a picture of.
inline PrimaryMeasurement measurePrimary(const ObjectPipeline& pipeline, const std::string& path) {
  PrimaryMeasurement m;
  const cv::Mat frame = cv::imread(path, cv::IMREAD_COLOR);
  if (frame.empty()) {
    m.outcome = FrameOutcome::Unreadable;
    return m;
  }
  const FrameResult result = pipeline.process(frame);
  const Detection* d = result.primaryDetection();
  if (d == nullptr) {
    m.outcome = FrameOutcome::NoObject;
    return m;
  }
  m.detection = *d;
  m.outcome = d->status == DetectionStatus::CutOff ? FrameOutcome::CutOff : FrameOutcome::Measured;
  return m;
}

}  // namespace deskscope::tools
