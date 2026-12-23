// Connected regions. Why two passes and union-find is documented in
// segment.h.

#include <algorithm>
#include <cmath>
#include <limits>

#include "checks.h"
#include "deskscope/segment.h"

namespace deskscope {

namespace {

// Union-find over provisional labels.
//
// Find halves the path as it walks, so a chain of equivalences collapses the
// first time it is followed. Union attaches the larger root to the smaller,
// which keeps the smallest label of a set as its representative and makes the
// renumbering deterministic: the same image always produces the same labels.
class UnionFind {
 public:
  // Creates a new set and returns its label.
  int makeSet() {
    parent_.push_back(static_cast<int>(parent_.size()));
    return static_cast<int>(parent_.size()) - 1;
  }

  int find(int x) {
    while (parent_[x] != x) {
      parent_[x] = parent_[parent_[x]];
      x = parent_[x];
    }
    return x;
  }

  void unite(int a, int b) {
    const int ra = find(a), rb = find(b);
    if (ra == rb) return;
    if (ra < rb) {
      parent_[rb] = ra;
    } else {
      parent_[ra] = rb;
    }
  }

  std::size_t size() const { return parent_.size(); }

 private:
  std::vector<int> parent_;
};

}  // namespace

RegionMap labelRegions(const cv::Mat& binary, int minArea) {
  detail::requireType(binary, CV_8UC1, "labelRegions");

  const int rows = binary.rows, cols = binary.cols;
  cv::Mat provisional(rows, cols, CV_32SC1, cv::Scalar(0));

  UnionFind uf;
  uf.makeSet();  // label 0 is background and is never a root

  // pass one: assign provisional labels and record equivalences
  for (int y = 0; y < rows; y++) {
    const uchar* brow = binary.ptr<uchar>(y);
    int* prow = provisional.ptr<int>(y);
    const int* pprev = y > 0 ? provisional.ptr<int>(y - 1) : nullptr;

    for (int x = 0; x < cols; x++) {
      if (brow[x] == 0) continue;

      // the four already-visited neighbours of an eight-connected sweep:
      // north-west, north, north-east, west
      int neigh[4];
      int n = 0;
      if (pprev) {
        if (x > 0 && pprev[x - 1]) neigh[n++] = pprev[x - 1];
        if (pprev[x]) neigh[n++] = pprev[x];
        if (x < cols - 1 && pprev[x + 1]) neigh[n++] = pprev[x + 1];
      }
      if (x > 0 && prow[x - 1]) neigh[n++] = prow[x - 1];

      if (n == 0) {
        prow[x] = uf.makeSet();
        continue;
      }

      int smallest = neigh[0];
      for (int i = 1; i < n; i++) smallest = std::min(smallest, neigh[i]);
      prow[x] = smallest;
      for (int i = 0; i < n; i++) uf.unite(smallest, neigh[i]);
    }
  }

  // pass two: resolve every pixel to its root and gather statistics
  const std::size_t nSets = uf.size();
  std::vector<int> rootArea(nSets, 0);
  std::vector<double> rootSumX(nSets, 0.0), rootSumY(nSets, 0.0);
  std::vector<int> rootMinX(nSets, std::numeric_limits<int>::max());
  std::vector<int> rootMinY(nSets, std::numeric_limits<int>::max());
  std::vector<int> rootMaxX(nSets, -1), rootMaxY(nSets, -1);

  for (int y = 0; y < rows; y++) {
    int* prow = provisional.ptr<int>(y);
    for (int x = 0; x < cols; x++) {
      if (prow[x] == 0) continue;
      const int r = uf.find(prow[x]);
      prow[x] = r;
      rootArea[r]++;
      rootSumX[r] += x;
      rootSumY[r] += y;
      rootMinX[r] = std::min(rootMinX[r], x);
      rootMinY[r] = std::min(rootMinY[r], y);
      rootMaxX[r] = std::max(rootMaxX[r], x);
      rootMaxY[r] = std::max(rootMaxY[r], y);
    }
  }

  // renumber the survivors 1..N
  RegionMap result;
  std::vector<int> finalId(nSets, 0);
  int next = 1;
  for (std::size_t r = 1; r < nSets; r++) {
    if (rootArea[r] == 0) continue;        // not a root
    if (rootArea[r] < minArea) continue;   // too small to be an object

    RegionStats s;
    s.id = next;
    s.area = rootArea[r];
    s.centroid = cv::Point2d(rootSumX[r] / rootArea[r], rootSumY[r] / rootArea[r]);
    s.box = cv::Rect(rootMinX[r], rootMinY[r], rootMaxX[r] - rootMinX[r] + 1,
                     rootMaxY[r] - rootMinY[r] + 1);
    s.touchesBorder = rootMinX[r] == 0 || rootMinY[r] == 0 || rootMaxX[r] == cols - 1 ||
                      rootMaxY[r] == rows - 1;
    result.stats.push_back(s);
    finalId[r] = next++;
  }

  result.labels.create(rows, cols, CV_32SC1);
  for (int y = 0; y < rows; y++) {
    const int* prow = provisional.ptr<int>(y);
    int* lrow = result.labels.ptr<int>(y);
    for (int x = 0; x < cols; x++) lrow[x] = prow[x] == 0 ? 0 : finalId[prow[x]];
  }

  return result;
}

std::optional<std::size_t> selectPrimaryRegion(const std::vector<RegionStats>& stats,
                                               cv::Size frameSize) {
  if (stats.empty()) return std::nullopt;

  const double ccx = frameSize.width * 0.5, ccy = frameSize.height * 0.5;

  // largest region that is not cut off by the frame edge
  std::optional<std::size_t> largest;
  for (std::size_t i = 0; i < stats.size(); i++) {
    if (stats[i].touchesBorder) continue;
    if (!largest || stats[i].area > stats[*largest].area) largest = i;
  }

  if (largest) {
    // a rival must come within this fraction of the largest area before
    // centrality may override size
    constexpr double kComparable = 0.80;
    const double floorArea = stats[*largest].area * kComparable;

    std::size_t best = *largest;
    double bestDist = -1.0;
    for (std::size_t i = 0; i < stats.size(); i++) {
      if (stats[i].touchesBorder) continue;
      if (stats[i].area < floorArea) continue;

      const double d = std::hypot(stats[i].centroid.x - ccx, stats[i].centroid.y - ccy);
      if (bestDist < 0.0 || d < bestDist) {
        best = i;
        bestDist = d;
      }
    }
    return best;
  }

  // every region touches the border: fall back to the largest
  std::size_t fallback = 0;
  for (std::size_t i = 1; i < stats.size(); i++) {
    if (stats[i].area > stats[fallback].area) fallback = i;
  }
  return fallback;
}

// ---- colour display ----

RegionPalette::RegionPalette() {
  // RGB here for readability; OpenCV wants BGR
  static const int table[16][3] = {
      {231, 76, 60},  {46, 204, 113}, {52, 152, 219},  {241, 196, 15},
      {155, 89, 182}, {26, 188, 156}, {230, 126, 34},  {52, 73, 94},
      {236, 112, 99}, {88, 214, 141}, {93, 173, 226},  {244, 208, 63},
      {175, 122, 197}, {72, 201, 176}, {235, 152, 78}, {133, 146, 158},
  };
  for (const auto& rgb : table) {
    palette_.emplace_back(static_cast<uchar>(rgb[2]), static_cast<uchar>(rgb[1]),
                          static_cast<uchar>(rgb[0]));
  }
}

void RegionPalette::reset() {
  previous_.clear();
  nextColour_ = 0;
}

cv::Mat RegionPalette::colourise(const cv::Mat& labels, const std::vector<RegionStats>& stats) {
  detail::requireType(labels, CV_32SC1, "RegionPalette::colourise", "labels");

  // Match each region to the nearest centroid of the previous frame. An
  // object moves only a little between frames at video rate, so nearest is
  // reliable, while a region that has just appeared has nothing close and
  // correctly takes a fresh colour.
  constexpr double kMaxMatch = 60.0;  // pixels; beyond this it is not the same region

  std::vector<int> colourFor(stats.size(), -1);
  std::vector<bool> claimed(previous_.size(), false);

  for (std::size_t i = 0; i < stats.size(); i++) {
    int bestJ = -1;
    double bestD = kMaxMatch;
    for (std::size_t j = 0; j < previous_.size(); j++) {
      if (claimed[j]) continue;
      const double d = std::hypot(stats[i].centroid.x - previous_[j].centroid.x,
                                  stats[i].centroid.y - previous_[j].centroid.y);
      if (d < bestD) {
        bestD = d;
        bestJ = static_cast<int>(j);
      }
    }
    if (bestJ >= 0) {
      colourFor[i] = previous_[bestJ].colour;
      claimed[bestJ] = true;
    }
  }

  const int nColours = static_cast<int>(palette_.size());
  for (int& c : colourFor) {
    if (c < 0) c = nextColour_++ % nColours;
  }

  // region id -> palette index; ids not in stats stay black
  int maxId = 0;
  for (const RegionStats& s : stats) maxId = std::max(maxId, s.id);
  std::vector<int> colourOfId(static_cast<std::size_t>(maxId) + 1, -1);
  for (std::size_t i = 0; i < stats.size(); i++) {
    if (stats[i].id > 0) colourOfId[stats[i].id] = colourFor[i];
  }

  cv::Mat dst(labels.size(), CV_8UC3, cv::Scalar(0, 0, 0));
  for (int y = 0; y < labels.rows; y++) {
    const int* lrow = labels.ptr<int>(y);
    cv::Vec3b* drow = dst.ptr<cv::Vec3b>(y);
    for (int x = 0; x < labels.cols; x++) {
      const int id = lrow[x];
      if (id <= 0 || id > maxId || colourOfId[id] < 0) continue;
      drow[x] = palette_[colourOfId[id]];
    }
  }

  previous_.clear();
  for (std::size_t i = 0; i < stats.size(); i++) {
    previous_.push_back(Tracked{stats[i].centroid, colourFor[i]});
  }

  return dst;
}

}  // namespace deskscope
