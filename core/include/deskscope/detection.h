// One object found in a frame, and what a recogniser made of it.
//
// Its own header, apart from the pipeline that produces detections, because
// the recognisers (recogniser.h) take a detection to name and the pipeline
// holds the recognisers: each needs the other's types, and this is the part
// both need.
#pragma once

#include <optional>
#include <string>
#include <vector>

#include "deskscope/recognise.h"
#include "deskscope/segment.h"
#include "deskscope/shape.h"

namespace deskscope {

// The three ways an object can be named.
enum class RecogniserKind {
  Shape,      // invariant shape features, nearest neighbour in an ObjectDB
  Embedding,  // a pretrained network's description of the object's crop, nearest neighbour
  Cnn,        // a network fine-tuned on crops of the objects, one probability per object
};

enum class DetectionStatus {
  Known,    // the recogniser named it, inside its threshold
  Unknown,  // unlike everything the recogniser knows, or it knows nothing yet
  CutOff,   // touches the frame edge, so not recognised; see PipelineSettings
};

// One object region in a frame.
struct Detection {
  RegionStats region;                // area, centroid, box, border contact
  RegionFeatures features;           // shape and the oriented box
  std::vector<float> featureVector;  // shapeFeatureVector(features): what the shape database stores
  DetectionStatus status = DetectionStatus::Unknown;

  // The recogniser's answer. Set for every region that is not cut off once
  // the recogniser knows anything. For an Unknown detection it is the nearest
  // guess, kept because how near the miss was is worth showing.
  //
  // distance is in the recogniser's own units: scaled Euclidean for shape,
  // cosine distance for the embedding, and one minus the probability for the
  // CNN, so that for all three smaller means surer.
  std::optional<Classification> match;

  // The number the recogniser held against its threshold to decide between
  // Known and Unknown; set together with match. For the shape recogniser it
  // is a novelty in category radii (ObjectDB::novelty) and for the embedding
  // the cosine distance to the nearest example, both larger for less
  // familiar objects; for the CNN it is the top probability, smaller for
  // less sure answers. `by` says which.
  std::optional<double> score;

  // Which recogniser named it.
  RecogniserKind by = RecogniserKind::Shape;

  bool known() const { return status == DetectionStatus::Known; }

  // What to call it on screen: the matched label when known, otherwise
  // "unknown" or "cut off".
  std::string displayLabel() const;
};

}  // namespace deskscope
