// Distance metrics and gallery ranking. What each metric means is documented
// in retrieval.h.

#include "deskscope/retrieval.h"

#include <algorithm>
#include <cmath>
#include <string>

#include "checks.h"

namespace deskscope {

using detail::require;

namespace {

void requirePair(const std::vector<float>& a, const std::vector<float>& b, const char* where) {
  require(!a.empty() && !b.empty(), where, "feature vector is empty");
  require(a.size() == b.size(), where,
          "feature vectors differ in length (" + std::to_string(a.size()) + " and " +
              std::to_string(b.size()) + ")");
}

// 1 minus the intersection of a[begin, end) and b[begin, end).
double intersectionDistance(const std::vector<float>& a, const std::vector<float>& b,
                            std::size_t begin, std::size_t end) {
  double intersection = 0.0;
  for (std::size_t i = begin; i < end; i++) intersection += std::min(a[i], b[i]);

  // For normalised histograms the intersection is at most 1, but summing a
  // thousand floats leaves a residue that can push it a hair above 1. A
  // negative distance would sort ahead of a genuine exact match, so it is
  // clamped away.
  return std::max(0.0, 1.0 - intersection);
}

}  // namespace

float sumSquaredDifference(const std::vector<float>& a, const std::vector<float>& b) {
  requirePair(a, b, "sumSquaredDifference");
  double total = 0.0;
  for (std::size_t i = 0; i < a.size(); i++) {
    const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    total += d * d;
  }
  return static_cast<float>(total);
}

float histogramIntersectionDistance(const std::vector<float>& a, const std::vector<float>& b) {
  requirePair(a, b, "histogramIntersectionDistance");
  return static_cast<float>(intersectionDistance(a, b, 0, a.size()));
}

float segmentedIntersectionDistance(const std::vector<float>& a, const std::vector<float>& b,
                                    const std::vector<int>& segments) {
  requirePair(a, b, "segmentedIntersectionDistance");
  if (segments.empty()) return histogramIntersectionDistance(a, b);

  std::size_t total = 0;
  for (const int n : segments) {
    require(n > 0, "segmentedIntersectionDistance", "segment lengths must be positive");
    total += static_cast<std::size_t>(n);
  }
  require(total == a.size(), "segmentedIntersectionDistance",
          "segment lengths sum to " + std::to_string(total) + ", vectors have " +
              std::to_string(a.size()));

  double sum = 0.0;
  std::size_t offset = 0;
  for (const int n : segments) {
    sum += intersectionDistance(a, b, offset, offset + static_cast<std::size_t>(n));
    offset += static_cast<std::size_t>(n);
  }
  return static_cast<float>(sum / static_cast<double>(segments.size()));
}

float cosineDistance(const std::vector<float>& a, const std::vector<float>& b) {
  requirePair(a, b, "cosineDistance");

  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < a.size(); i++) {
    dot += static_cast<double>(a[i]) * b[i];
    na += static_cast<double>(a[i]) * a[i];
    nb += static_cast<double>(b[i]) * b[i];
  }
  require(na > 0.0 && nb > 0.0, "cosineDistance", "a zero vector has no direction");

  // dividing by both lengths is the same as normalising each vector first,
  // without building two scaled copies
  double cosine = dot / (std::sqrt(na) * std::sqrt(nb));

  // rounding can push this a hair outside [-1, 1]; a negative distance would
  // sort ahead of an exact match
  cosine = std::clamp(cosine, -1.0, 1.0);
  return static_cast<float>(1.0 - cosine);
}

float metricDistance(Metric metric, const std::vector<float>& a, const std::vector<float>& b) {
  switch (metric) {
    case Metric::SumSquaredDifference: return sumSquaredDifference(a, b);
    case Metric::HistogramIntersection: return histogramIntersectionDistance(a, b);
    case Metric::Cosine: return cosineDistance(a, b);
  }
  throw std::invalid_argument("deskscope::metricDistance: unknown metric");
}

float distanceFor(FeatureKind kind, const std::vector<float>& a, const std::vector<float>& b) {
  switch (kind) {
    case FeatureKind::CentrePatch:
      return sumSquaredDifference(a, b);

    case FeatureKind::RgChromaticity:
    case FeatureKind::RgbHistogram:
    case FeatureKind::ColourSignature:
    case FeatureKind::LawsEnergy:
      // genuine distributions, so intersection applies directly
      return histogramIntersectionDistance(a, b);

    case FeatureKind::Gabor:
    case FeatureKind::Glcm:
    case FeatureKind::ColourSpread:
      // heterogeneous statistics, standardised before ranking, so a squared
      // Euclidean distance is the right comparison
      return sumSquaredDifference(a, b);

    case FeatureKind::TopBottom:
    case FeatureKind::ColourTexture:
    case FeatureKind::ColourTextureLog:
      return segmentedIntersectionDistance(a, b, featureSegments(kind));
  }
  throw std::invalid_argument("deskscope::distanceFor: unknown feature kind");
}

void standardiseFeatureSet(std::vector<std::vector<float>>& gallery, std::vector<float>& query) {
  require(!gallery.empty(), "standardiseFeatureSet", "gallery is empty");
  require(!query.empty(), "standardiseFeatureSet", "query is empty");
  const std::size_t n = query.size();
  for (const auto& v : gallery) {
    require(v.size() == n, "standardiseFeatureSet",
            "every gallery vector must have the query's length");
  }

  std::vector<double> mean(n, 0.0), sd(n, 0.0);
  for (const auto& v : gallery) {
    for (std::size_t d = 0; d < n; d++) mean[d] += v[d];
  }
  for (double& m : mean) m /= static_cast<double>(gallery.size());

  for (const auto& v : gallery) {
    for (std::size_t d = 0; d < n; d++) {
      const double diff = v[d] - mean[d];
      sd[d] += diff * diff;
    }
  }
  for (double& s : sd) s = std::sqrt(s / static_cast<double>(gallery.size()));

  auto transform = [&](std::vector<float>& v) {
    for (std::size_t d = 0; d < n; d++) {
      v[d] = sd[d] > 1e-9 ? static_cast<float>((v[d] - mean[d]) / sd[d]) : 0.0f;
    }
  };
  for (auto& v : gallery) transform(v);
  transform(query);
}

std::vector<Match> rankGallery(const std::vector<float>& query,
                               const std::vector<std::vector<float>>& gallery,
                               const DistanceFunction& distance) {
  require(static_cast<bool>(distance), "rankGallery", "no distance function given");

  std::vector<Match> matches;
  matches.reserve(gallery.size());
  for (std::size_t i = 0; i < gallery.size(); i++) {
    matches.push_back(Match{i, distance(query, gallery[i])});
  }

  // stable, so equal distances keep gallery order and the ranking does not
  // depend on how the sort happens to arrange ties
  std::stable_sort(matches.begin(), matches.end(),
                   [](const Match& x, const Match& y) { return x.distance < y.distance; });
  return matches;
}

std::vector<Match> rankGallery(const std::vector<float>& query,
                               const std::vector<std::vector<float>>& gallery, Metric metric) {
  return rankGallery(query, gallery,
                     [metric](const std::vector<float>& a, const std::vector<float>& b) {
                       return metricDistance(metric, a, b);
                     });
}

std::vector<Match> rankGallery(const std::vector<float>& query,
                               const std::vector<std::vector<float>>& gallery, FeatureKind kind) {
  auto byKind = [kind](const std::vector<float>& a, const std::vector<float>& b) {
    return distanceFor(kind, a, b);
  };
  if (!featureNeedsStandardisation(kind) || gallery.empty()) {
    return rankGallery(query, gallery, byKind);
  }

  std::vector<std::vector<float>> scaledGallery = gallery;
  std::vector<float> scaledQuery = query;
  standardiseFeatureSet(scaledGallery, scaledQuery);
  return rankGallery(scaledQuery, scaledGallery, byKind);
}

}  // namespace deskscope
