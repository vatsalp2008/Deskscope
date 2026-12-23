// Recognising objects from their feature vectors: a database of labelled
// examples, nearest-neighbour and k-nearest-neighbour classification under a
// scaled Euclidean distance, and a novelty score for rejecting objects the
// database has never seen.
//
// The features differ in spread. In the shape features of shape.h, for
// example, a log-scaled Hu moment can vary several times more across objects
// than the fraction of its box a region fills, so in a plain Euclidean
// distance its squared differences would dominate and the other features
// would barely register. Dividing each difference by that feature's standard
// deviation across the database puts every feature on equal terms.
#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace deskscope {

// One labelled training example.
struct ObjectEntry {
  std::string label;
  std::vector<float> features;
};

// Scaled Euclidean distance: sqrt(sum(((a_i - b_i) / sigma_i)^2)).
//
// A feature whose sigma is zero or close to it never varies in the database,
// so it cannot separate one object from another, and dividing by it would
// blow the distance up on floating-point dust. It is skipped: it contributes
// no evidence either way.
//
// a, b, sigma: vectors of the same length; otherwise throws
//              std::invalid_argument.
double scaledEuclidean(const std::vector<float>& a, const std::vector<float>& b,
                       const std::vector<float>& sigma);

// The answer of a classifier.
struct Classification {
  std::string label;
  // Distance to the nearest stored example carrying `label`.
  double distance = 0.0;
  // Nearest-neighbour only: distance to the nearest example carrying any
  // other label, or nothing when the database holds a single label. Not the
  // second-nearest example overall, which is usually another view of the same
  // object and says nothing about confidence. The gap between distance and
  // runnerUp is how sure the answer is.
  std::optional<double> runnerUp;
};

// Labelled feature vectors, with the per-feature standard deviations that
// scale the distance.
//
// The deviations are cached and recomputed whenever the contents change,
// since classification needs them on every frame and the database changes
// only when an object is learned.
//
// Saved as plain text, one example per line:
//
//     label,f0,f1,f2,...
//
// Plain text rather than binary because examples are captured by hand under a
// camera, and mistakes happen: a mislabelled line can be fixed in a text
// editor instead of by rebuilding the database. Blank lines and lines
// starting with '#' are ignored, so a file can be annotated.
//
// Every example must have the same number of features. Adding or loading one
// of another length throws.
class ObjectDB {
 public:
  // Reads a database written by save. Throws std::runtime_error if the file
  // cannot be opened or a line is malformed. A missing file usually means
  // nothing has been learned yet; callers that expect that should check for
  // the file first and start from an empty ObjectDB.
  static ObjectDB load(const std::string& path);

  // Writes every example to path. Values are written with nine significant
  // digits, enough for a float to read back exactly. Throws
  // std::runtime_error on failure.
  void save(const std::string& path) const;

  // Appends one example. Throws std::invalid_argument if the label is empty,
  // contains a comma or line break, or starts with '#' (any of which would
  // not survive a save and load), if features is empty, or if its length
  // differs from the examples already stored.
  void add(const std::string& label, const std::vector<float>& features);

  // Removes the example added last and returns it: the undo for a bad
  // capture, which is far more common than wanting to remove an arbitrary
  // one. Throws std::logic_error on an empty database.
  ObjectEntry removeLast();

  const std::vector<ObjectEntry>& entries() const { return entries_; }
  std::size_t size() const { return entries_.size(); }
  bool empty() const { return entries_.empty(); }
  void clear();

  // Length of the stored feature vectors, or 0 when empty.
  std::size_t dimension() const { return sigma_.size(); }

  // The distinct labels, sorted.
  std::vector<std::string> labels() const;

  // Per-feature population standard deviations across every example.
  //
  // Population rather than sample: the database is not a sample from a larger
  // set of captures but the whole of what the classifier knows, and with a
  // handful of examples per object the Bessel correction would change the
  // scale noticeably for no principled reason.
  const std::vector<float>& deviations() const { return sigma_; }

  // Nearest neighbour. Ties go to the example stored first.
  //
  // Throws std::logic_error on an empty database and std::invalid_argument if
  // the length of features differs from dimension().
  Classification classify(const std::vector<float>& features) const;

  // k nearest neighbours, majority vote. Equal votes go to the label whose
  // neighbours are closer in total, the only further evidence there is.
  //
  // Nearest neighbour answers from a single example, so one bad frame
  // captured while learning can mislabel an object for good. A vote over k
  // neighbours tolerates that.
  //
  // k: neighbours to consider, clamped to [1, size()].
  // The result's distance is to the nearest neighbour carrying the winning
  // label; runnerUp is left empty. Errors are as for classify.
  Classification classifyKnn(const std::vector<float>& features, int k) const;

  // How unlike every known object a feature vector is, in units of the
  // nearest category's own radius. Large means unlike anything known.
  //
  // A single distance threshold does not separate known from unknown objects
  // well. The categories already spread across the feature space, so a novel
  // object almost always lands fairly near something, often nearer than a
  // poor view of a known object sits to its own examples.
  //
  // What separates them is asking per category rather than globally. Each
  // category has a mean and a typical radius about it, from its own examples:
  // the mean distance of those examples from their centre plus one standard
  // deviation of that distance, so a category whose examples vary a lot gets
  // more room. A view of a known object sits well inside its own category's
  // radius; a novel object may be close to a category in absolute terms and
  // still be several radii outside it, because categories are tight.
  //
  // The radius has a floor, of the order of the frame-to-frame jitter of a
  // stationary object's features. Without it, a category learned from nearly
  // identical examples would have a radius near zero and reject everything,
  // including itself on the next frame.
  //
  // Returns the smallest ratio of distance to radius over all categories.
  // Errors are as for classify.
  double novelty(const std::vector<float>& features) const;

 private:
  friend Classification classifyByCosine(const ObjectDB& db, const std::vector<float>& features);

  void requireExample(const std::string& label, const std::vector<float>& features,
                      const char* where) const;
  void requireQuery(const std::vector<float>& features, const char* where) const;
  void recomputeDeviations();

  std::vector<ObjectEntry> entries_;
  std::vector<float> sigma_;
};

// ---------------------------------------------------------------------------
// Cosine distance, for image embeddings
//
// An embedding is hundreds of values that mean nothing one at a time, so
// there is no per-feature spread worth scaling by, as there is for the shape
// features. What carries the meaning is the direction: two crops of the same
// object point the same way, whatever their overall magnitude, which moves
// with contrast and lighting. Cosine distance compares directions only.
//
// An ObjectDB holds the embeddings just as it holds shape features, and is
// saved the same way; classifyByCosine reads it under cosine distance
// (1 - cos of the angle, as cosineDistance in retrieval.h) instead of its
// own scaled Euclidean one.
// ---------------------------------------------------------------------------

// Nearest neighbour under cosine distance, with runnerUp as for
// ObjectDB::classify. Ties go to the example stored first. A stored example
// of all zeros has no direction and counts as unrelated to anything, at
// distance 1.
//
// Throws std::logic_error on an empty database, std::invalid_argument if the
// length of features differs from db.dimension() or features is all zeros.
Classification classifyByCosine(const ObjectDB& db, const std::vector<float>& features);

}  // namespace deskscope
