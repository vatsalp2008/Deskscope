// What the command-line tools share: reading an image file and measuring the
// object in it exactly as the live app measures a camera frame, and teaching
// a recogniser from a folder of labelled images.
#pragma once

#include <filesystem>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>

#include "deskscope/dataset.h"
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
  cv::Mat frame;        // the image as read; empty if it could not be
  Detection detection;  // the primary object; meaningful when outcome is Measured
};

// Measures the primary object of a frame: the one a person places under the
// camera, which is what a training still or a recorded frame is a picture
// of. Measures only: the detection is not named, so each tool can name it
// with whichever recognisers it is comparing.
//
// frame: 8UC3, or empty for an image that could not be read.
inline PrimaryMeasurement measurePrimary(const ObjectPipeline& pipeline, const cv::Mat& frame) {
  PrimaryMeasurement m;
  m.frame = frame;
  if (m.frame.empty()) {
    m.outcome = FrameOutcome::Unreadable;
    return m;
  }
  const FrameResult result = pipeline.measure(m.frame);
  const Detection* d = result.primaryDetection();
  if (d == nullptr) {
    m.outcome = FrameOutcome::NoObject;
    return m;
  }
  m.detection = *d;
  m.outcome = d->status == DetectionStatus::CutOff ? FrameOutcome::CutOff : FrameOutcome::Measured;
  return m;
}

// Reads an image file and measures its primary object.
inline PrimaryMeasurement measurePrimary(const ObjectPipeline& pipeline, const std::string& path) {
  return measurePrimary(pipeline, cv::imread(path, cv::IMREAD_COLOR));
}

// What teaching a recogniser from a folder came to.
struct LearnSummary {
  std::map<std::string, int> found, stored;  // images and examples per label
  std::vector<std::string> skipped;          // "file (why)"
};

// Teaches the pipeline's active recogniser the primary object of every
// labelled image under its label. The images are the record and the
// examples are derived from them, so a database can be rebuilt from the same
// pictures after any change to the pipeline.
inline LearnSummary learnImages(ObjectPipeline& pipeline, const std::vector<LabelledImage>& images) {
  LearnSummary summary;
  for (const LabelledImage& image : images) {
    summary.found[image.label]++;
    const PrimaryMeasurement m = measurePrimary(pipeline, image.path);
    const std::string name = std::filesystem::path(image.path).filename().string();
    if (m.outcome != FrameOutcome::Measured) {
      summary.skipped.push_back(name + " (" + outcomeName(m.outcome) + ")");
      continue;
    }
    try {
      pipeline.learn(m.frame, m.detection, image.label);
      summary.stored[image.label]++;
    } catch (const std::invalid_argument& e) {
      summary.skipped.push_back(name + " (" + e.what() + ")");
    }
  }
  return summary;
}

}  // namespace deskscope::tools
