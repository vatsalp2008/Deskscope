// The three recognisers. What each does and why is in recogniser.h.

#include "deskscope/recogniser.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <utility>

#include "checks.h"

namespace deskscope {

using detail::require;

namespace {

// Scales v to unit length in place. A vector of zeros has no direction to
// keep and is left as it is.
void normalise(std::vector<float>& v) {
  double sumsq = 0.0;
  for (const float x : v) sumsq += static_cast<double>(x) * x;
  if (sumsq <= 0.0) return;
  const double inv = 1.0 / std::sqrt(sumsq);
  for (float& x : v) x = static_cast<float>(x * inv);
}

std::shared_ptr<const OnnxImageModel> loadModel(const std::string& path, const OnnxOptions& options) {
  return std::make_shared<const OnnxImageModel>(path, ImagePreprocessing{}, options);
}

[[noreturn]] void throwNothingLearned(const char* where) {
  throw std::logic_error(std::string("deskscope::") + where + ": nothing has been learned yet");
}

}  // namespace

const char* recogniserName(RecogniserKind kind) {
  switch (kind) {
    case RecogniserKind::Shape: return "shape";
    case RecogniserKind::Embedding: return "embedding";
    case RecogniserKind::Cnn: return "cnn";
  }
  return "";
}

std::optional<RecogniserKind> parseRecogniserKind(const std::string& name) {
  std::string lower;
  for (const char c : name) lower += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  for (const RecogniserKind kind :
       {RecogniserKind::Shape, RecogniserKind::Embedding, RecogniserKind::Cnn}) {
    if (lower == recogniserName(kind)) return kind;
  }
  return std::nullopt;
}

std::vector<double> ThresholdScale::sweep() const {
  std::vector<double> thresholds;
  if (!(resolution > 0.0) || !(limit >= resolution)) return thresholds;
  // Dividing by a whole number of steps per unit gives the double nearest to
  // each step exactly (3 / 20.0 is 0.15, where 3 * 0.05 is a hair above).
  const double perUnit = 1.0 / resolution;
  const bool whole = std::fabs(perUnit - std::round(perUnit)) < 1e-9;
  const int n = static_cast<int>(std::floor(limit / resolution + 1e-9));
  for (int i = 1; i <= n; i++) {
    thresholds.push_back(whole ? i / std::round(perUnit) : i * resolution);
  }
  return thresholds;
}

// ---------------------------------------------------------------------------
// The interface
// ---------------------------------------------------------------------------

void Recogniser::setThreshold(double t) {
  require(std::isfinite(t), "Recogniser::setThreshold", "threshold must be finite");
  threshold_ = t;
}

std::vector<float> Recogniser::describe(const cv::Mat&, const Detection&) const {
  throw std::logic_error(std::string("deskscope::Recogniser::describe: the ") + name() +
                         " recogniser cannot learn at run time");
}

void Recogniser::learn(const cv::Mat& frame, const Detection& detection, const std::string& label) {
  ObjectDB* store = canLearn() ? examples() : nullptr;
  if (store == nullptr) {
    throw std::logic_error(std::string("deskscope::Recogniser::learn: the ") + name() +
                           " recogniser cannot learn at run time");
  }
  require(detection.status != DetectionStatus::CutOff, "Recogniser::learn",
          "the object runs off the edge of the frame, so its features describe a fragment of it");
  store->add(label, describe(frame, detection));
}

// ---------------------------------------------------------------------------
// Shape
// ---------------------------------------------------------------------------

ShapeRecogniser::ShapeRecogniser(ObjectDB database, ShapeSettings settings)
    : Recogniser(kDefaultThreshold), db_(std::move(database)), settings_(settings) {}

Recognition ShapeRecogniser::classify(const cv::Mat&, const Detection& detection) const {
  if (db_.empty()) throwNothingLearned("ShapeRecogniser::classify");
  Recognition r;
  r.match = settings_.useKnn ? db_.classifyKnn(detection.featureVector, settings_.k)
                             : db_.classify(detection.featureVector);
  r.score = db_.novelty(detection.featureVector);
  r.unknown = scale().unknown(r.score, threshold());
  return r;
}

std::vector<float> ShapeRecogniser::describe(const cv::Mat&, const Detection& detection) const {
  return detection.featureVector;
}

const ThresholdScale& ShapeRecogniser::scale() const {
  static const ThresholdScale radii{"radii", true, 0.25, 0.05, 10.0};
  return radii;
}

// ---------------------------------------------------------------------------
// Embedding
// ---------------------------------------------------------------------------

EmbeddingRecogniser::EmbeddingRecogniser(const std::string& modelPath, ObjectDB examples,
                                         const OnnxOptions& options, const CropSettings& crop)
    : Recogniser(kDefaultThreshold),
      model_(loadModel(modelPath, options)),
      db_(std::move(examples)),
      crop_(crop) {
  const std::size_t n = model_->outputSize();
  require(db_.empty() || n == 0 || db_.dimension() == n, "EmbeddingRecogniser",
          "the stored examples have " + std::to_string(db_.dimension()) +
              " values each, but the network returns " + std::to_string(n) +
              ": they were not made by this network");
}

std::vector<float> EmbeddingRecogniser::embed(const cv::Mat& frame, const Detection& detection) const {
  detail::requireType(frame, CV_8UC3, "EmbeddingRecogniser::embed", "frame");
  std::vector<float> e = model_->run(uprightCrop(frame, detection.features, crop_));
  normalise(e);
  return e;
}

ExecutionProvider EmbeddingRecogniser::provider() const { return model_->provider(); }

Recognition EmbeddingRecogniser::classify(const cv::Mat& frame, const Detection& detection) const {
  if (db_.empty()) throwNothingLearned("EmbeddingRecogniser::classify");
  const std::vector<float> e = embed(frame, detection);
  Recognition r;
  r.match = classifyByCosine(db_, e);
  r.score = r.match.distance;
  r.unknown = scale().unknown(r.score, threshold());
  return r;
}

const ThresholdScale& EmbeddingRecogniser::scale() const {
  static const ThresholdScale cosine{"cosine", true, 0.02, 0.01, 1.0};
  return cosine;
}

// ---------------------------------------------------------------------------
// CNN
// ---------------------------------------------------------------------------

std::vector<std::string> readLabels(const std::string& path) {
  std::ifstream in(path);
  if (!in.is_open()) throw std::runtime_error("deskscope::readLabels: cannot open " + path);
  std::vector<std::string> labels;
  for (std::string line; std::getline(in, line);) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (!line.empty()) labels.push_back(line);
  }
  if (labels.empty()) throw std::runtime_error("deskscope::readLabels: no labels in " + path);
  return labels;
}

Classification classifyByProbability(const std::vector<float>& probabilities,
                                     const std::vector<std::string>& labels) {
  const char* where = "classifyByProbability";
  require(!probabilities.empty(), where, "no probabilities");
  require(probabilities.size() == labels.size(), where,
          std::to_string(probabilities.size()) + " probabilities for " +
              std::to_string(labels.size()) + " labels");

  std::size_t top = 0;
  for (std::size_t i = 1; i < probabilities.size(); i++) {
    if (probabilities[i] > probabilities[top]) top = i;
  }
  Classification c;
  c.label = labels[top];
  c.distance = 1.0 - probabilities[top];
  for (std::size_t i = 0; i < probabilities.size(); i++) {
    if (i == top) continue;
    const double d = 1.0 - probabilities[i];
    if (!c.runnerUp || d < *c.runnerUp) c.runnerUp = d;
  }
  return c;
}

CnnRecogniser::CnnRecogniser(const std::string& modelPath, const std::string& labelsPath,
                             const OnnxOptions& options, const CropSettings& crop)
    : Recogniser(kDefaultThreshold),
      model_(loadModel(modelPath, options)),
      labels_(readLabels(labelsPath.empty() ? labelsPathFor(modelPath) : labelsPath)),
      crop_(crop) {
  const std::size_t n = model_->outputSize();
  require(n == 0 || n == labels_.size(), "CnnRecogniser",
          "the network has " + std::to_string(n) + " outputs but there are " +
              std::to_string(labels_.size()) + " labels");
}

std::string CnnRecogniser::labelsPathFor(const std::string& modelPath) {
  const std::string suffix = ".onnx";
  std::string stem = modelPath;
  if (stem.size() >= suffix.size() &&
      stem.compare(stem.size() - suffix.size(), suffix.size(), suffix) == 0) {
    stem.resize(stem.size() - suffix.size());
  }
  return stem + ".labels.txt";
}

std::vector<float> CnnRecogniser::probabilities(const cv::Mat& frame,
                                                const Detection& detection) const {
  detail::requireType(frame, CV_8UC3, "CnnRecogniser::probabilities", "frame");
  std::vector<float> p = model_->run(uprightCrop(frame, detection.features, crop_));
  if (p.size() != labels_.size()) {
    throw std::runtime_error("deskscope::CnnRecogniser::probabilities: the network returned " +
                             std::to_string(p.size()) + " values for " +
                             std::to_string(labels_.size()) + " labels");
  }
  return p;
}

ExecutionProvider CnnRecogniser::provider() const { return model_->provider(); }

Recognition CnnRecogniser::classify(const cv::Mat& frame, const Detection& detection) const {
  const std::vector<float> p = probabilities(frame, detection);
  Recognition r;
  r.match = classifyByProbability(p, labels_);
  r.score = *std::max_element(p.begin(), p.end());
  r.unknown = scale().unknown(r.score, threshold());
  return r;
}

const ThresholdScale& CnnRecogniser::scale() const {
  static const ThresholdScale probability{"probability", false, 0.05, 0.01, 0.99};
  return probability;
}

}  // namespace deskscope
