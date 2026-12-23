// Morphology. Why closing comes before opening is documented in segment.h.

#include "checks.h"
#include "deskscope/segment.h"

namespace deskscope {

namespace {

// Offsets (row, column) of the structuring element, centre included. Returned
// as a pointer into static storage with the count written out, which avoids
// allocating on every call; these run on every frame.
const int* elementOffsets(StructuringElement element, int& count) {
  static const int cross[5][2] = {{0, 0}, {-1, 0}, {1, 0}, {0, -1}, {0, 1}};
  static const int square[9][2] = {{-1, -1}, {-1, 0}, {-1, 1}, {0, -1}, {0, 0},
                                   {0, 1},   {1, -1}, {1, 0},  {1, 1}};
  if (element == StructuringElement::Cross4) {
    count = 5;
    return &cross[0][0];
  }
  count = 9;
  return &square[0][0];
}

inline int clampIndex(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// One pass of dilation or erosion.
//
// The two differ only in how the neighbourhood is reduced: dilation takes the
// maximum, erosion the minimum. One function with a flag keeps the border
// handling and the offset walk in a single place, so the two cannot drift
// apart.
cv::Mat morphPass(const cv::Mat& src, StructuringElement element, bool wantMax) {
  int n = 0;
  const int* off = elementOffsets(element, n);

  const int rows = src.rows, cols = src.cols;
  cv::Mat dst(rows, cols, CV_8UC1);

  for (int y = 0; y < rows; y++) {
    uchar* drow = dst.ptr<uchar>(y);
    for (int x = 0; x < cols; x++) {
      int acc = wantMax ? 0 : 255;
      for (int i = 0; i < n; i++) {
        const int yy = clampIndex(y + off[i * 2 + 0], 0, rows - 1);
        const int xx = clampIndex(x + off[i * 2 + 1], 0, cols - 1);
        const int v = src.ptr<uchar>(yy)[xx];
        if (wantMax ? v > acc : v < acc) acc = v;
      }
      drow[x] = static_cast<uchar>(acc);
    }
  }
  return dst;
}

// Applies morphPass the requested number of times.
cv::Mat morphRepeat(const cv::Mat& src, StructuringElement element, int iterations, bool wantMax,
                    const char* where) {
  detail::requireType(src, CV_8UC1, where);
  if (iterations < 1) iterations = 1;

  cv::Mat current = morphPass(src, element, wantMax);
  for (int i = 1; i < iterations; i++) current = morphPass(current, element, wantMax);
  return current;
}

}  // namespace

cv::Mat dilateBinary(const cv::Mat& binary, StructuringElement element, int iterations) {
  return morphRepeat(binary, element, iterations, true, "dilateBinary");
}

cv::Mat erodeBinary(const cv::Mat& binary, StructuringElement element, int iterations) {
  return morphRepeat(binary, element, iterations, false, "erodeBinary");
}

cv::Mat closeBinary(const cv::Mat& binary, StructuringElement element, int iterations) {
  detail::requireType(binary, CV_8UC1, "closeBinary");
  return erodeBinary(dilateBinary(binary, element, iterations), element, iterations);
}

cv::Mat openBinary(const cv::Mat& binary, StructuringElement element, int iterations) {
  detail::requireType(binary, CV_8UC1, "openBinary");
  return dilateBinary(erodeBinary(binary, element, iterations), element, iterations);
}

cv::Mat cleanBinary(const cv::Mat& binary) {
  detail::requireType(binary, CV_8UC1, "cleanBinary");
  const cv::Mat closed = closeBinary(binary, StructuringElement::Square8, 2);
  return openBinary(closed, StructuringElement::Cross4, 1);
}

}  // namespace deskscope
