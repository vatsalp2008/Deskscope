// Comparing feature vectors and ranking a gallery against a query.
//
// Every metric here returns a distance, never a similarity, so smaller always
// means more alike and one sort order serves every feature. Histogram
// intersection and cosine similarity are turned into distances by subtracting
// from 1.
//
// Invalid input (empty vectors, mismatched lengths) throws
// std::invalid_argument naming the function.
#pragma once

#include <cstddef>
#include <functional>
#include <vector>

#include "deskscope/features.h"

namespace deskscope {

// ---------------------------------------------------------------------------
// Metrics
// ---------------------------------------------------------------------------

// Sum of squared differences. Accumulated in double: a few hundred squared
// byte differences reach the millions, where a float starts losing precision.
float sumSquaredDifference(const std::vector<float>& a, const std::vector<float>& b);

// Histogram intersection as a distance: 1 minus the sum of the per-bin
// minimums. For two histograms that each sum to 1 the intersection lies in
// [0, 1] and measures how much distribution they share, so the distance does
// too, with 0 meaning identical.
float histogramIntersectionDistance(const std::vector<float>& a, const std::vector<float>& b);

// Compares vectors that are each a concatenation of histograms: the
// intersection distance of each part, averaged with equal weight.
//
// Averaging per part rather than intersecting the whole vector matters: two
// concatenated normalised histograms sum to 2, not 1, and a part with more
// bins would otherwise count for more simply by being longer.
//
// segments: the length of each part in order, summing to the vector length.
//           Empty compares the whole vector as one histogram.
float segmentedIntersectionDistance(const std::vector<float>& a, const std::vector<float>& b,
                                    const std::vector<int>& segments);

// Cosine distance: 1 minus the cosine of the angle between the vectors, in
// [0, 2]. Only direction is compared; overall magnitude is ignored, which
// suits network embeddings. Throws if either vector has zero length, since
// its direction is undefined.
float cosineDistance(const std::vector<float>& a, const std::vector<float>& b);

// A metric chosen by name rather than by function.
enum class Metric { SumSquaredDifference, HistogramIntersection, Cosine };

// Applies the chosen metric.
float metricDistance(Metric metric, const std::vector<float>& a, const std::vector<float>& b);

// Applies the distance that belongs with a feature: sum of squared
// differences for the centre patch and for the standardised statistics
// (Gabor, GLCM, colour spread), intersection for the single histograms, and
// the per-part average for the top-bottom and texture features.
float distanceFor(FeatureKind kind, const std::vector<float>& a, const std::vector<float>& b);

// ---------------------------------------------------------------------------
// Ranking
// ---------------------------------------------------------------------------

// Rescales every dimension of a gallery to zero mean and unit standard
// deviation, measured across the gallery itself, and applies the same
// transform to the query. A dimension that is constant across the gallery
// carries no information and is set to 0 rather than divided by a vanishing
// spread, which would turn rounding noise into the loudest term of the
// distance.
//
// gallery: transformed in place; every vector must have the query's length.
// query:   transformed with the gallery's statistics.
void standardiseFeatureSet(std::vector<std::vector<float>>& gallery, std::vector<float>& query);

// One gallery item and its distance from the query.
struct Match {
  std::size_t index = 0;  // position in the gallery
  float distance = 0.0f;
};

// A distance between two feature vectors.
using DistanceFunction = std::function<float(const std::vector<float>&, const std::vector<float>&)>;

// Ranks every gallery vector by its distance from the query, nearest first.
// Equal distances keep gallery order, so the ranking is deterministic. An
// empty gallery gives an empty ranking.
std::vector<Match> rankGallery(const std::vector<float>& query,
                               const std::vector<std::vector<float>>& gallery,
                               const DistanceFunction& distance);

// Ranks with one of the built-in metrics.
std::vector<Match> rankGallery(const std::vector<float>& query,
                               const std::vector<std::vector<float>>& gallery, Metric metric);

// Ranks with the distance that belongs with a feature, standardising a copy
// of the gallery and query first when the feature needs it.
std::vector<Match> rankGallery(const std::vector<float>& query,
                               const std::vector<std::vector<float>>& gallery, FeatureKind kind);

}  // namespace deskscope
