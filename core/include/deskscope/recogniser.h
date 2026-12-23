// Three ways to name an object, behind one interface.
//
//   shape      the invariant shape features of shape.h, nearest neighbour in
//              an ObjectDB under scaled Euclidean distance
//   embedding  a pretrained ResNet18's 512-value description of the
//              object's crop, nearest neighbour under cosine distance
//   cnn        the same ResNet18 fine-tuned on crops of the objects, giving
//              one probability per object
//
// They answer the same question about the same detection, so the pipeline
// can name objects with any of them and the evaluation can score all three
// on identical regions. Each also decides whether an object is anything it
// knows, by comparing a score with a threshold of its own; the scales differ,
// so each recogniser describes its own (ThresholdScale).
//
// The shape and embedding recognisers learn the way a person teaches them:
// one stored example per view, added at run time, saved as a CSV. The CNN
// cannot: what it knows is in its weights, and teaching it a new object
// means training it again in Python (training/).
//
// The two network recognisers need ONNX Runtime and their model files.
// Without them the classes still compile, and constructing one throws
// std::runtime_error, so callers can offer whichever recognisers are there.
//
// Invalid input throws std::invalid_argument naming the function.
#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "deskscope/crop.h"
#include "deskscope/detection.h"
#include "deskscope/onnx_model.h"
#include "deskscope/recognise.h"

namespace deskscope {

// "shape", "embedding" or "cnn": the names the tools and the display use.
const char* recogniserName(RecogniserKind kind);

// The kind with that name, in any case, or nothing.
std::optional<RecogniserKind> parseRecogniserKind(const std::string& name);

// How a recogniser's unknown-object threshold reads.
struct ThresholdScale {
  const char* unit = "";     // "radii", "cosine", "probability": for display
  bool unknownAbove = true;  // unknown when the score is above the threshold (a novelty
                             // or a distance), or below it (a probability)
  double step = 0.25;        // a sensible change at a time, as the app's [ and ] keys make
  double resolution = 0.05;  // the spacing of a sweep
  double limit = 10.0;       // the highest threshold worth sweeping to

  // Whether a score counts as unknown at a threshold.
  bool unknown(double score, double threshold) const {
    return unknownAbove ? score > threshold : score < threshold;
  }

  // resolution, 2 x resolution, ... up to limit, each computed as an exact
  // multiple so a value read off a sweep can be typed back in and give the
  // same numbers.
  std::vector<double> sweep() const;
};

// A recogniser's answer for one detection.
struct Recognition {
  // The best guess, even when unknown, with its distance in the
  // recogniser's units (see Detection::match).
  Classification match;
  // What was held against the threshold (see Detection::score).
  double score = 0.0;
  bool unknown = true;
};

// The common interface.
class Recogniser {
 public:
  virtual ~Recogniser() = default;

  virtual RecogniserKind kind() const = 0;
  const char* name() const { return recogniserName(kind()); }

  // True once there is something to compare against: an example learned,
  // or for the CNN, always.
  virtual bool ready() const = 0;

  // Names one detection.
  //
  // frame: 8UC3, the frame the detection was measured in, for the
  //        recognisers that look at the object's pixels.
  // Throws std::logic_error if !ready(), std::invalid_argument for a frame
  // or detection it cannot use, and std::runtime_error if a network fails.
  virtual Recognition classify(const cv::Mat& frame, const Detection& detection) const = 0;

  // The labels it can answer with.
  virtual std::vector<std::string> labels() const = 0;

  virtual const ThresholdScale& scale() const = 0;
  double threshold() const { return threshold_; }
  // Throws std::invalid_argument unless t is finite.
  void setThreshold(double t);

  // ---- learning, for the recognisers that can ----

  virtual bool canLearn() const { return false; }

  // The vector learn() would store for a detection: its shape features, or
  // its embedding. Throws std::logic_error if the recogniser cannot learn.
  virtual std::vector<float> describe(const cv::Mat& frame, const Detection& detection) const;

  // The examples learned, or nullptr if the recogniser cannot learn.
  virtual ObjectDB* examples() { return nullptr; }
  virtual const ObjectDB* examples() const { return nullptr; }

  // Stores describe(frame, detection) under label.
  //
  // Throws std::logic_error if the recogniser cannot learn, and
  // std::invalid_argument if the detection is cut off (its pixels and
  // features show a fragment of the object) or the label is not one an
  // ObjectDB can store.
  void learn(const cv::Mat& frame, const Detection& detection, const std::string& label);

 protected:
  explicit Recogniser(double threshold) : threshold_(threshold) {}
  Recogniser(const Recogniser&) = default;
  Recogniser& operator=(const Recogniser&) = default;

 private:
  double threshold_;
};

// ---------------------------------------------------------------------------
// Shape
// ---------------------------------------------------------------------------

struct ShapeSettings {
  // Nearest neighbour, or a vote among the k nearest (ObjectDB::classifyKnn).
  bool useKnn = false;
  int k = 3;
};

// The shape features in an ObjectDB: the classical recogniser, which needs
// no network.
//
// Its score is ObjectDB::novelty, whichever classifier named the object,
// because novelty is the part judged against objects never learned.
class ShapeRecogniser final : public Recogniser {
 public:
  // How far outside the nearest known object a region may sit, in units of
  // that object's own radius, before it is called unknown. Tuned on frames
  // of trained and never-trained objects; deskscope-eval --sweep measures
  // the trade-off for a database.
  static constexpr double kDefaultThreshold = 2.5;

  explicit ShapeRecogniser(ObjectDB database = {}, ShapeSettings settings = {});

  ObjectDB& database() { return db_; }
  const ObjectDB& database() const { return db_; }
  ShapeSettings& settings() { return settings_; }
  const ShapeSettings& settings() const { return settings_; }

  RecogniserKind kind() const override { return RecogniserKind::Shape; }
  bool ready() const override { return !db_.empty(); }
  // Reads only the detection's feature vector; the frame is not used.
  Recognition classify(const cv::Mat& frame, const Detection& detection) const override;
  std::vector<std::string> labels() const override { return db_.labels(); }
  const ThresholdScale& scale() const override;

  bool canLearn() const override { return true; }
  std::vector<float> describe(const cv::Mat& frame, const Detection& detection) const override;
  ObjectDB* examples() override { return &db_; }
  const ObjectDB* examples() const override { return &db_; }

 private:
  ObjectDB db_;
  ShapeSettings settings_;
};

// ---------------------------------------------------------------------------
// Embedding
// ---------------------------------------------------------------------------

// The pretrained image embedding of each object's upright crop, nearest
// neighbour under cosine distance.
//
// The network is ImageNet's ResNet18 without its last layer, never trained
// on these objects. It already describes any picture in terms that separate
// objects well, so learning an object is just storing the description of a
// view of it, as the shape recogniser stores its features: no training, and
// a new object can be taught at run time.
//
// The embeddings are stored scaled to unit length, which cosine distance
// ignores but which keeps the saved numbers comparable by eye.
//
// An object is unknown when even its nearest stored example is further than
// the threshold. The per-category radius the shape recogniser uses
// (ObjectDB::novelty) was tried here too and did worse: on the recorded test
// frames, letting 2% of known frames be rejected, the plain distance
// rejected 96% of never-learned frames and the radius 71%. Half a dozen
// views are likely too few to estimate how far a category spreads in 512
// dimensions, and a poor estimate of the radius is worse than none.
class EmbeddingRecogniser final : public Recogniser {
 public:
  // The model file's usual name in models/.
  static constexpr const char* kModelFile = "resnet18_embedding.onnx";

  // Cosine distance to the nearest example beyond which an object is
  // unknown. Chosen from the training stills alone, leaving each out in
  // turn: the furthest any still lay from its nearest view of the same
  // object was 0.12, and the nearest any came to another object 0.17. The
  // default sits between the two.
  static constexpr double kDefaultThreshold = 0.15;

  // Loads the network. examples: embeddings learned before, as saved from
  // examples(); every one must have as many values as the network returns.
  //
  // Throws std::runtime_error as OnnxImageModel does, notably when the build
  // has no ONNX Runtime or the file is missing, and std::invalid_argument
  // if the examples do not fit the network.
  explicit EmbeddingRecogniser(const std::string& modelPath, ObjectDB examples = {},
                               const OnnxOptions& options = {}, const CropSettings& crop = {});

  // The unit-length embedding of the detection's upright crop.
  std::vector<float> embed(const cv::Mat& frame, const Detection& detection) const;

  // The ONNX provider the network runs on.
  ExecutionProvider provider() const;

  RecogniserKind kind() const override { return RecogniserKind::Embedding; }
  bool ready() const override { return !db_.empty(); }
  Recognition classify(const cv::Mat& frame, const Detection& detection) const override;
  std::vector<std::string> labels() const override { return db_.labels(); }
  const ThresholdScale& scale() const override;

  bool canLearn() const override { return true; }
  std::vector<float> describe(const cv::Mat& frame, const Detection& detection) const override {
    return embed(frame, detection);
  }
  ObjectDB* examples() override { return &db_; }
  const ObjectDB* examples() const override { return &db_; }

 private:
  // Shared, so a copy of the recogniser uses the network already loaded.
  std::shared_ptr<const OnnxImageModel> model_;
  ObjectDB db_;
  CropSettings crop_;
};

// ---------------------------------------------------------------------------
// CNN
// ---------------------------------------------------------------------------

// The labels of a classifier, one per line in output order. Blank lines are
// skipped and a trailing carriage return is dropped. Throws
// std::runtime_error if the file cannot be read or holds no label.
std::vector<std::string> readLabels(const std::string& path);

// A classifier's answer from its probabilities: the label of the largest,
// with distance 1 - its probability and runnerUp 1 - the next largest, so
// that smaller means surer as for the other recognisers.
//
// Throws std::invalid_argument if the two lengths differ or are zero.
Classification classifyByProbability(const std::vector<float>& probabilities,
                                     const std::vector<std::string>& labels);

// ResNet18 fine-tuned on crops of the objects (training/train_classifier.py),
// with a softmax on the end. An object is unknown when its top probability
// is below the threshold.
//
// It cannot learn at run time: canLearn() is false, and a new object means
// cropping its photos and training again.
class CnnRecogniser final : public Recogniser {
 public:
  static constexpr const char* kModelFile = "object_classifier.onnx";

  // Below a half, the network finds the other objects together likelier
  // than its best guess, which is no answer at all.
  static constexpr double kDefaultThreshold = 0.5;

  // labelsPath: the labels, one per line in output order; empty for the
  // file training writes beside the model (labelsPathFor).
  //
  // Throws std::runtime_error as OnnxImageModel does, or if the labels
  // cannot be read; std::invalid_argument if the number of labels differs
  // from the network's outputs.
  explicit CnnRecogniser(const std::string& modelPath, const std::string& labelsPath = "",
                         const OnnxOptions& options = {}, const CropSettings& crop = {});

  // object_classifier.onnx -> object_classifier.labels.txt, in the same folder.
  static std::string labelsPathFor(const std::string& modelPath);

  // One probability per label, for the detection's upright crop.
  std::vector<float> probabilities(const cv::Mat& frame, const Detection& detection) const;

  ExecutionProvider provider() const;

  RecogniserKind kind() const override { return RecogniserKind::Cnn; }
  bool ready() const override { return true; }
  Recognition classify(const cv::Mat& frame, const Detection& detection) const override;
  std::vector<std::string> labels() const override { return labels_; }
  const ThresholdScale& scale() const override;

 private:
  std::shared_ptr<const OnnxImageModel> model_;
  std::vector<std::string> labels_;
  CropSettings crop_;
};

}  // namespace deskscope
