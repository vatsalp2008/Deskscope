// The object database and its classifiers. Why scaled Euclidean distance and
// how novelty is measured are documented in recognise.h.

#include "deskscope/recognise.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "checks.h"

namespace deskscope {

using detail::require;

namespace {

// A feature whose spread is below this is treated as constant and left out
// of the distance. Small next to any real feature's spread, but large enough
// to stay clear of floating-point noise when the database holds a single
// example, where every deviation is exactly zero.
constexpr double kMinDeviation = 1e-6;

// Floor on a category's radius in novelty(); see recognise.h.
constexpr double kMinCategoryRadius = 0.15;

bool hasDirection(const std::vector<float>& v) {
  return std::any_of(v.begin(), v.end(), [](float x) { return x != 0.0f; });
}

// Cosine distance of two vectors of the same length, as cosineDistance in
// retrieval.h computes it, except that a vector of zeros, which has no
// direction to compare, counts as unrelated to anything: distance 1, as for
// perpendicular vectors, rather than an error. Only a stored example can be
// all zeros; queries are rejected up front.
double cosineDistanceOrOne(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0.0, aa = 0.0, bb = 0.0;
  for (std::size_t i = 0; i < a.size(); i++) {
    const double x = a[i], y = b[i];
    dot += x * y;
    aa += x * x;
    bb += y * y;
  }
  if (aa <= 0.0 || bb <= 0.0) return 1.0;
  // rounding can take identical vectors a hair outside [0, 2]
  return std::clamp(1.0 - dot / std::sqrt(aa * bb), 0.0, 2.0);
}

double scaledDistance(const std::vector<float>& a, const std::vector<float>& b,
                      const std::vector<float>& sigma) {
  double sum = 0.0;
  for (std::size_t i = 0; i < a.size(); i++) {
    if (sigma[i] < kMinDeviation) continue;
    const double d = (static_cast<double>(a[i]) - static_cast<double>(b[i])) / sigma[i];
    sum += d * d;
  }
  return std::sqrt(sum);
}

// Parses one feature value strictly: the whole field must be a number.
float parseFeature(const std::string& field, const std::string& path, int lineNo) {
  const char* begin = field.c_str();
  char* end = nullptr;
  errno = 0;
  const double v = std::strtod(begin, &end);
  while (*end == ' ' || *end == '\t' || *end == '\r') end++;
  if (end == begin || *end != '\0' || errno == ERANGE) {
    throw std::runtime_error("deskscope::ObjectDB::load: " + path + ":" + std::to_string(lineNo) +
                             ": '" + field + "' is not a number");
  }
  return static_cast<float>(v);
}

}  // namespace

double scaledEuclidean(const std::vector<float>& a, const std::vector<float>& b,
                       const std::vector<float>& sigma) {
  require(a.size() == b.size() && a.size() == sigma.size(), "scaledEuclidean",
          "a, b and sigma must have the same length");
  return scaledDistance(a, b, sigma);
}

void ObjectDB::clear() {
  entries_.clear();
  sigma_.clear();
}

void ObjectDB::requireExample(const std::string& label, const std::vector<float>& features,
                              const char* where) const {
  require(!label.empty(), where, "label is empty");
  require(label.find_first_of(",\r\n") == std::string::npos, where,
          "label '" + label + "' contains a comma or line break");
  require(label[0] != '#', where, "label must not start with '#'");
  require(!features.empty(), where, "feature vector is empty");
  if (!entries_.empty()) {
    const std::size_t n = entries_[0].features.size();
    require(features.size() == n, where,
            "feature vector has " + std::to_string(features.size()) + " values, the database " +
                std::to_string(n));
  }
}

void ObjectDB::add(const std::string& label, const std::vector<float>& features) {
  requireExample(label, features, "ObjectDB::add");
  entries_.push_back(ObjectEntry{label, features});
  recomputeDeviations();
}

ObjectEntry ObjectDB::removeLast() {
  if (entries_.empty()) {
    throw std::logic_error("deskscope::ObjectDB::removeLast: the database is empty");
  }
  ObjectEntry last = std::move(entries_.back());
  entries_.pop_back();
  recomputeDeviations();
  return last;
}

ObjectDB ObjectDB::load(const std::string& path) {
  std::ifstream in(path);
  if (!in.is_open()) {
    throw std::runtime_error("deskscope::ObjectDB::load: cannot open " + path);
  }

  ObjectDB db;
  std::string line;
  int lineNo = 0;
  while (std::getline(in, line)) {
    lineNo++;
    if (!line.empty() && line.back() == '\r') line.pop_back();  // written on Windows
    if (line.empty() || line[0] == '#') continue;

    std::istringstream ss(line);
    std::string label, field;
    std::getline(ss, label, ',');

    std::vector<float> features;
    while (std::getline(ss, field, ',')) {
      if (field.empty()) continue;
      features.push_back(parseFeature(field, path, lineNo));
    }

    try {
      db.requireExample(label, features, "ObjectDB::load");
    } catch (const std::invalid_argument& e) {
      throw std::runtime_error(path + ":" + std::to_string(lineNo) + ": " + e.what());
    }
    // deviations are computed once at the end, not per line
    db.entries_.push_back(ObjectEntry{label, std::move(features)});
  }
  db.recomputeDeviations();
  return db;
}

void ObjectDB::save(const std::string& path) const {
  std::ofstream out(path);
  if (!out.is_open()) {
    throw std::runtime_error("deskscope::ObjectDB::save: cannot open " + path);
  }

  for (const ObjectEntry& e : entries_) {
    out << e.label;
    for (const float f : e.features) {
      // nine significant digits round-trip any float exactly
      char buf[32];
      std::snprintf(buf, sizeof(buf), ",%.9g", static_cast<double>(f));
      out << buf;
    }
    out << '\n';
  }

  out.close();
  if (!out) {
    throw std::runtime_error("deskscope::ObjectDB::save: failed writing " + path);
  }
}

std::vector<std::string> ObjectDB::labels() const {
  std::set<std::string> unique;
  for (const ObjectEntry& e : entries_) unique.insert(e.label);
  return {unique.begin(), unique.end()};
}

void ObjectDB::recomputeDeviations() {
  sigma_.clear();
  if (entries_.empty()) return;

  const std::size_t n = entries_[0].features.size();
  const double count = static_cast<double>(entries_.size());

  std::vector<double> mean(n, 0.0);
  for (const ObjectEntry& e : entries_) {
    for (std::size_t j = 0; j < n; j++) mean[j] += e.features[j];
  }
  for (double& m : mean) m /= count;

  std::vector<double> var(n, 0.0);
  for (const ObjectEntry& e : entries_) {
    for (std::size_t j = 0; j < n; j++) {
      const double d = e.features[j] - mean[j];
      var[j] += d * d;
    }
  }

  sigma_.resize(n);
  for (std::size_t j = 0; j < n; j++) sigma_[j] = static_cast<float>(std::sqrt(var[j] / count));
}

void ObjectDB::requireQuery(const std::vector<float>& features, const char* where) const {
  if (entries_.empty()) {
    throw std::logic_error(std::string("deskscope::") + where + ": the database is empty");
  }
  require(features.size() == dimension(), where,
          "feature vector has " + std::to_string(features.size()) + " values, the database " +
              std::to_string(dimension()));
}

Classification ObjectDB::classify(const std::vector<float>& features) const {
  requireQuery(features, "ObjectDB::classify");

  std::size_t best = 0;
  double bestDistance = -1.0;
  for (std::size_t i = 0; i < entries_.size(); i++) {
    const double d = scaledDistance(features, entries_[i].features, sigma_);
    if (bestDistance < 0.0 || d < bestDistance) {
      bestDistance = d;
      best = i;
    }
  }

  Classification result;
  result.label = entries_[best].label;
  result.distance = bestDistance;

  // second pass for the nearest example of any other label
  for (const ObjectEntry& e : entries_) {
    if (e.label == result.label) continue;
    const double d = scaledDistance(features, e.features, sigma_);
    if (!result.runnerUp || d < *result.runnerUp) result.runnerUp = d;
  }

  return result;
}

Classification ObjectDB::classifyKnn(const std::vector<float>& features, int k) const {
  requireQuery(features, "ObjectDB::classifyKnn");

  std::vector<std::pair<double, std::string>> ranked;
  ranked.reserve(entries_.size());
  for (const ObjectEntry& e : entries_) {
    ranked.emplace_back(scaledDistance(features, e.features, sigma_), e.label);
  }
  std::sort(ranked.begin(), ranked.end());

  const std::size_t kk = k < 1 ? 1 : std::min(static_cast<std::size_t>(k), ranked.size());

  // votes among the k nearest, and their summed distances for the tiebreak
  std::map<std::string, int> votes;
  std::map<std::string, double> totals;
  for (std::size_t i = 0; i < kk; i++) {
    votes[ranked[i].second] += 1;
    totals[ranked[i].second] += ranked[i].first;
  }

  std::string bestLabel;
  int bestVotes = -1;
  double bestTotal = 0.0;
  for (const auto& [label, count] : votes) {
    const double total = totals[label];
    if (count > bestVotes || (count == bestVotes && total < bestTotal)) {
      bestVotes = count;
      bestTotal = total;
      bestLabel = label;
    }
  }

  Classification result;
  result.label = bestLabel;
  // ranked is sorted, so the first example with the winning label is its
  // nearest
  for (const auto& [d, label] : ranked) {
    if (label == bestLabel) {
      result.distance = d;
      break;
    }
  }
  return result;
}

double ObjectDB::novelty(const std::vector<float>& features) const {
  requireQuery(features, "ObjectDB::novelty");

  const std::size_t n = features.size();
  double best = -1.0;

  // one pass per label; the database is small enough that the repeated scan
  // costs nothing next to the clarity of not caching it
  for (const std::string& name : labels()) {
    // mean of this category's examples
    std::vector<double> centre(n, 0.0);
    int count = 0;
    for (const ObjectEntry& e : entries_) {
      if (e.label != name) continue;
      for (std::size_t j = 0; j < n; j++) centre[j] += e.features[j];
      count++;
    }
    std::vector<float> mean(n);
    for (std::size_t j = 0; j < n; j++) mean[j] = static_cast<float>(centre[j] / count);

    // typical radius: mean distance from the centre plus one standard
    // deviation of that distance, with a floor
    double sum = 0.0, sumsq = 0.0;
    for (const ObjectEntry& e : entries_) {
      if (e.label != name) continue;
      const double d = scaledDistance(e.features, mean, sigma_);
      sum += d;
      sumsq += d * d;
    }
    const double m = sum / count;
    const double var = sumsq / count - m * m;
    const double radius = std::max(kMinCategoryRadius, m + std::sqrt(std::max(var, 0.0)));

    const double ratio = scaledDistance(features, mean, sigma_) / radius;
    if (best < 0.0 || ratio < best) best = ratio;
  }

  return best;
}

Classification classifyByCosine(const ObjectDB& db, const std::vector<float>& features) {
  db.requireQuery(features, "classifyByCosine");
  require(hasDirection(features), "classifyByCosine",
          "feature vector is all zeros, so it has no direction");
  const std::vector<ObjectEntry>& entries = db.entries();

  std::size_t best = 0;
  double bestDistance = -1.0;
  for (std::size_t i = 0; i < entries.size(); i++) {
    const double d = cosineDistanceOrOne(features, entries[i].features);
    if (bestDistance < 0.0 || d < bestDistance) {
      bestDistance = d;
      best = i;
    }
  }

  Classification result;
  result.label = entries[best].label;
  result.distance = bestDistance;

  // second pass for the nearest example of any other label
  for (const ObjectEntry& e : entries) {
    if (e.label == result.label) continue;
    const double d = cosineDistanceOrOne(features, e.features);
    if (!result.runnerUp || d < *result.runnerUp) result.runnerUp = d;
  }
  return result;
}

}  // namespace deskscope
