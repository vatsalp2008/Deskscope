// Thresholding. Why each step is here is documented in segment.h.

#include <algorithm>
#include <cmath>

#include "checks.h"
#include "deskscope/imgproc.h"
#include "deskscope/segment.h"

namespace deskscope {

cv::Mat saturationWeightedGrey(const cv::Mat& bgr, float alpha) {
  detail::requireType(bgr, CV_8UC3, "saturationWeightedGrey");
  alpha = std::clamp(alpha, 0.0f, 1.0f);

  cv::Mat dst(bgr.rows, bgr.cols, CV_8UC1);
  for (int y = 0; y < bgr.rows; y++) {
    const uchar* srow = bgr.ptr<uchar>(y);
    uchar* drow = dst.ptr<uchar>(y);
    for (int x = 0; x < bgr.cols; x++) {
      const int b = srow[x * 3 + 0];
      const int g = srow[x * 3 + 1];
      const int r = srow[x * 3 + 2];

      const float lum = 0.114f * b + 0.587f * g + 0.299f * r;

      // saturation as HSV defines it, straight from the pixel
      const int mx = std::max(b, std::max(g, r));
      const int mn = std::min(b, std::min(g, r));
      const float sat = mx > 0 ? static_cast<float>(mx - mn) / static_cast<float>(mx) : 0.0f;

      const float v = std::clamp(lum * (1.0f - alpha * sat), 0.0f, 255.0f);
      drow[x] = static_cast<uchar>(v + 0.5f);
    }
  }
  return dst;
}

int isodataThreshold(const cv::Mat& grey, int stride) {
  detail::requireType(grey, CV_8UC1, "isodataThreshold");
  if (stride < 1) stride = 1;

  // A 256-bin tally of the sample is enough: k-means on scalars only needs how
  // many pixels hold each value, not which pixels they were, and it turns
  // every later pass over the sample into 256 steps.
  long counts[256] = {0};
  for (int y = 0; y < grey.rows; y += stride) {
    const uchar* row = grey.ptr<uchar>(y);
    for (int x = 0; x < grey.cols; x += stride) counts[row[x]]++;
  }

  int lo = 0;
  while (lo < 255 && counts[lo] == 0) lo++;
  int hi = 255;
  while (hi > 0 && counts[hi] == 0) hi--;

  // a uniform image has nothing to separate
  if (lo >= hi) return lo;

  double m0 = lo, m1 = hi;
  for (int iter = 0; iter < 100; iter++) {
    double sum0 = 0, sum1 = 0;
    long n0 = 0, n1 = 0;
    for (int v = lo; v <= hi; v++) {
      if (counts[v] == 0) continue;
      if (std::fabs(v - m0) <= std::fabs(v - m1)) {
        sum0 += static_cast<double>(v) * counts[v];
        n0 += counts[v];
      } else {
        sum1 += static_cast<double>(v) * counts[v];
        n1 += counts[v];
      }
    }

    // an empty cluster keeps its previous mean rather than becoming NaN
    const double new0 = n0 > 0 ? sum0 / n0 : m0;
    const double new1 = n1 > 0 ? sum1 / n1 : m1;

    const bool settled = std::fabs(new0 - m0) < 1.0 && std::fabs(new1 - m1) < 1.0;
    m0 = new0;
    m1 = new1;
    if (settled) break;
  }

  return static_cast<int>((m0 + m1) * 0.5 + 0.5);
}

cv::Mat applyThreshold(const cv::Mat& grey, int threshold) {
  detail::requireType(grey, CV_8UC1, "applyThreshold");

  cv::Mat dst(grey.rows, grey.cols, CV_8UC1);
  for (int y = 0; y < grey.rows; y++) {
    const uchar* srow = grey.ptr<uchar>(y);
    uchar* drow = dst.ptr<uchar>(y);
    for (int x = 0; x < grey.cols; x++) {
      drow[x] = srow[x] <= threshold ? 255 : 0;  // the object is darker
    }
  }
  return dst;
}

ThresholdResult thresholdFrame(const cv::Mat& bgr, float saturationWeight, int sampleStride) {
  detail::requireType(bgr, CV_8UC3, "thresholdFrame");

  const cv::Mat grey = saturationWeightedGrey(blur5x5(bgr), saturationWeight);
  ThresholdResult result;
  result.threshold = isodataThreshold(grey, sampleStride);
  result.binary = applyThreshold(grey, result.threshold);
  return result;
}

}  // namespace deskscope
