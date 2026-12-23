// Feature extractors. What each one computes is documented in features.h;
// the comments here cover how.

#include "deskscope/features.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

#include "checks.h"
#include "deskscope/imgproc.h"

namespace deskscope {

using detail::require;

namespace {

void requireBgr(const cv::Mat& bgr, const char* where) { detail::requireType(bgr, CV_8UC3, where); }

void requireBins(int bins, int maxBins, const char* where, const char* name) {
  require(bins >= 1 && bins <= maxBins, where,
          std::string(name) + " must be between 1 and " + std::to_string(maxBins));
}

// Divides elements [begin, begin + count) by their sum, so a count becomes a
// distribution over bins. An all-zero range is left alone rather than divided
// by zero.
void normalise(std::vector<float>& h, std::size_t begin, std::size_t count) {
  double total = 0.0;
  for (std::size_t i = begin; i < begin + count; i++) total += h[i];
  if (total <= 0.0) return;
  for (std::size_t i = begin; i < begin + count; i++) h[i] = static_cast<float>(h[i] / total);
}

// Adds an RGB histogram of a rectangle of the image into out, starting at
// offset, so callers building several histograms can share one buffer.
void accumulateRgb(const cv::Mat& src, const cv::Rect& roi, int bins, std::vector<float>& out,
                   std::size_t offset) {
  const int div = 256 / bins;  // width of one bin in intensity levels

  for (int y = roi.y; y < roi.y + roi.height; y++) {
    const cv::Vec3b* row = src.ptr<cv::Vec3b>(y);
    for (int x = roi.x; x < roi.x + roi.width; x++) {
      int b = row[x][0] / div;
      int g = row[x][1] / div;
      int r = row[x][2] / div;
      if (b >= bins) b = bins - 1;
      if (g >= bins) g = bins - 1;
      if (r >= bins) r = bins - 1;
      out[offset + static_cast<std::size_t>((b * bins + g) * bins + r)] += 1.0f;
    }
  }
}

cv::Mat toGrey(const cv::Mat& bgr) {
  cv::Mat grey;
  cv::cvtColor(bgr, grey, cv::COLOR_BGR2GRAY);
  return grey;
}

// Thresholds below which a pixel has no usable colour. OpenCV puts hue in
// [0, 180) and saturation and value in [0, 256).
constexpr int kMinSaturation = 60;
constexpr int kMinValue = 50;

}  // namespace

std::vector<float> centrePatch7x7(const cv::Mat& bgr) {
  requireBgr(bgr, "centrePatch7x7");
  require(bgr.rows >= 7 && bgr.cols >= 7, "centrePatch7x7", "image must be at least 7x7");

  const int r0 = (bgr.rows - 7) / 2;
  const int c0 = (bgr.cols - 7) / 2;

  std::vector<float> feature;
  feature.reserve(7 * 7 * 3);
  for (int y = r0; y < r0 + 7; y++) {
    const cv::Vec3b* row = bgr.ptr<cv::Vec3b>(y);
    for (int x = c0; x < c0 + 7; x++) {
      for (int c = 0; c < 3; c++) feature.push_back(static_cast<float>(row[x][c]));
    }
  }
  return feature;
}

std::vector<float> rgChromaticityHistogram(const cv::Mat& bgr, int bins) {
  requireBgr(bgr, "rgChromaticityHistogram");
  require(bins >= 1, "rgChromaticityHistogram", "bins must be at least 1");

  std::vector<float> feature(static_cast<std::size_t>(bins) * bins, 0.0f);
  for (int y = 0; y < bgr.rows; y++) {
    const cv::Vec3b* row = bgr.ptr<cv::Vec3b>(y);
    for (int x = 0; x < bgr.cols; x++) {
      const float B = row[x][0];
      const float G = row[x][1];
      const float R = row[x][2];
      const float sum = R + G + B;

      float r = 0.0f, g = 0.0f;
      if (sum > 0.0f) {
        r = R / sum;
        g = G / sum;
      }

      int ri = static_cast<int>(r * bins);
      int gi = static_cast<int>(g * bins);
      if (ri >= bins) ri = bins - 1;  // r == 1 exactly would overflow
      if (gi >= bins) gi = bins - 1;
      feature[static_cast<std::size_t>(ri) * bins + gi] += 1.0f;
    }
  }

  normalise(feature, 0, feature.size());
  return feature;
}

std::vector<float> rgbHistogram(const cv::Mat& bgr, int bins) {
  requireBgr(bgr, "rgbHistogram");
  requireBins(bins, 256, "rgbHistogram", "bins");

  const std::size_t size = static_cast<std::size_t>(bins) * bins * bins;
  std::vector<float> feature(size, 0.0f);
  accumulateRgb(bgr, cv::Rect(0, 0, bgr.cols, bgr.rows), bins, feature, 0);
  normalise(feature, 0, size);
  return feature;
}

std::vector<float> topBottomHistogram(const cv::Mat& bgr, int bins) {
  requireBgr(bgr, "topBottomHistogram");
  requireBins(bins, 256, "topBottomHistogram", "bins");
  require(bgr.rows >= 2, "topBottomHistogram", "image must have at least two rows");

  const std::size_t size = static_cast<std::size_t>(bins) * bins * bins;
  std::vector<float> feature(size * 2, 0.0f);

  const int mid = bgr.rows / 2;
  accumulateRgb(bgr, cv::Rect(0, 0, bgr.cols, mid), bins, feature, 0);
  accumulateRgb(bgr, cv::Rect(0, mid, bgr.cols, bgr.rows - mid), bins, feature, size);

  // each half normalised on its own, so a half with more pixels does not
  // dominate the combined distance
  normalise(feature, 0, size);
  normalise(feature, size, size);
  return feature;
}

std::vector<float> colourTextureHistogram(const cv::Mat& bgr, int colourBins, int textureBins,
                                          bool logScale) {
  requireBgr(bgr, "colourTextureHistogram");
  requireBins(colourBins, 256, "colourTextureHistogram", "colourBins");
  requireBins(textureBins, 256, "colourTextureHistogram", "textureBins");
  require(bgr.rows >= 3 && bgr.cols >= 3, "colourTextureHistogram", "image must be at least 3x3");

  const std::size_t colourSize = static_cast<std::size_t>(colourBins) * colourBins * colourBins;
  std::vector<float> feature(colourSize + textureBins, 0.0f);

  // colour half
  accumulateRgb(bgr, cv::Rect(0, 0, bgr.cols, bgr.rows), colourBins, feature, 0);
  normalise(feature, 0, colourSize);

  // texture half, on luminance so it describes structure and leaves colour
  // to the other half
  const cv::Mat grey = toGrey(bgr);
  const cv::Mat mag = gradientMagnitude(sobelX3x3(grey), sobelY3x3(grey));

  const int div = 256 / textureBins;
  const float logMax = std::log(256.0f);  // log(1 + 255)

  for (int y = 0; y < mag.rows; y++) {
    const uchar* row = mag.ptr<uchar>(y);
    for (int x = 0; x < mag.cols; x++) {
      const int value = row[x];
      int m;
      if (logScale) {
        // log(1 + m) maps [0, 255] onto [0, log 256] and stretches the crowded
        // low end across many more bins than a linear split would
        m = static_cast<int>(std::log(1.0f + value) / logMax * textureBins);
      } else {
        m = value / div;
      }
      if (m >= textureBins) m = textureBins - 1;
      if (m < 0) m = 0;
      feature[colourSize + m] += 1.0f;
    }
  }
  normalise(feature, colourSize, textureBins);

  return feature;
}

std::vector<float> colourSignatureHistogram(const cv::Mat& bgr, int hueBins, int satBins) {
  requireBgr(bgr, "colourSignatureHistogram");
  require(hueBins >= 1 && satBins >= 1, "colourSignatureHistogram",
          "hueBins and satBins must be at least 1");

  std::vector<float> feature(static_cast<std::size_t>(hueBins) * satBins, 0.0f);

  cv::Mat hsv;
  cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);

  long kept = 0;
  for (int y = 0; y < hsv.rows; y++) {
    const cv::Vec3b* row = hsv.ptr<cv::Vec3b>(y);
    for (int x = 0; x < hsv.cols; x++) {
      const int h = row[x][0];
      const int s = row[x][1];
      const int v = row[x][2];
      if (s < kMinSaturation || v < kMinValue) continue;  // grey, dark or washed out

      int hi = h * hueBins / 180;
      int si = s * satBins / 256;
      if (hi >= hueBins) hi = hueBins - 1;
      if (si >= satBins) si = satBins - 1;
      feature[static_cast<std::size_t>(hi) * satBins + si] += 1.0f;
      kept++;
    }
  }

  if (kept > 0) normalise(feature, 0, feature.size());
  return feature;
}

std::vector<float> lawsTextureEnergy(const cv::Mat& bgr) {
  requireBgr(bgr, "lawsTextureEnergy");

  // L5 level, E5 edge, S5 spot, W5 wave, R5 ripple; the 2D filters are their
  // outer products
  static const int kLaws[5][5] = {
      {1, 4, 6, 4, 1},     // L5
      {-1, -2, 0, 2, 1},   // E5
      {-1, 0, 2, 0, -1},   // S5
      {-1, 2, 0, -2, 1},   // W5
      {1, -4, 6, -4, 1},   // R5
  };

  cv::Mat g32;
  toGrey(bgr).convertTo(g32, CV_32F);

  cv::Mat responses[5][5];
  for (int a = 0; a < 5; a++) {
    cv::Mat kv(5, 1, CV_32F);
    for (int i = 0; i < 5; i++) kv.at<float>(i, 0) = static_cast<float>(kLaws[a][i]);
    for (int b = 0; b < 5; b++) {
      cv::Mat kh(1, 5, CV_32F);
      for (int i = 0; i < 5; i++) kh.at<float>(0, i) = static_cast<float>(kLaws[b][i]);
      cv::sepFilter2D(g32, responses[a][b], CV_32F, kh, kv);
    }
  }

  // L5L5 is the local brightness; dividing by it removes illumination
  const cv::Mat norm = cv::abs(responses[0][0]) + 1.0f;

  std::vector<float> feature;
  feature.reserve(24);
  for (int a = 0; a < 5; a++) {
    for (int b = 0; b < 5; b++) {
      if (a == 0 && b == 0) continue;  // the normaliser itself
      cv::Mat ratio;
      cv::divide(cv::abs(responses[a][b]), norm, ratio);
      feature.push_back(static_cast<float>(cv::mean(ratio)[0]));
    }
  }

  normalise(feature, 0, feature.size());
  return feature;
}

std::vector<float> gaborResponses(const cv::Mat& bgr) {
  requireBgr(bgr, "gaborResponses");
  require(bgr.rows >= 3 && bgr.cols >= 3, "gaborResponses", "image must be at least 3x3");

  cv::Mat g32;
  toGrey(bgr).convertTo(g32, CV_32F, 1.0 / 255.0);

  constexpr int kGrid = 3;
  const double sigma = 3.0, gamma = 0.5, psi = 0.0;
  const double wavelengths[3] = {4.0, 8.0, 16.0};

  std::vector<float> feature;
  feature.reserve(4 * 3 * kGrid * kGrid);
  for (int o = 0; o < 4; o++) {
    const double theta = o * CV_PI / 4.0;
    for (const double lambda : wavelengths) {
      const cv::Mat kern =
          cv::getGaborKernel(cv::Size(15, 15), sigma, theta, lambda, gamma, psi, CV_32F);
      cv::Mat resp;
      cv::filter2D(g32, resp, CV_32F, kern);
      const cv::Mat mag = cv::abs(resp);

      for (int gy = 0; gy < kGrid; gy++) {
        for (int gx = 0; gx < kGrid; gx++) {
          const int x0 = gx * mag.cols / kGrid, x1 = (gx + 1) * mag.cols / kGrid;
          const int y0 = gy * mag.rows / kGrid, y1 = (gy + 1) * mag.rows / kGrid;
          feature.push_back(static_cast<float>(cv::mean(mag(cv::Rect(x0, y0, x1 - x0, y1 - y0)))[0]));
        }
      }
    }
  }
  return feature;
}

std::vector<float> glcmFeatures(const cv::Mat& bgr) {
  requireBgr(bgr, "glcmFeatures");
  require(bgr.rows >= 2 && bgr.cols >= 2, "glcmFeatures", "image must be at least 2x2");

  constexpr int kLevels = 16;
  constexpr int kShift = 4;  // 256 / 16 = 2^4 grey levels per quantised level
  constexpr int kGrid = 2;
  const cv::Mat grey = toGrey(bgr);

  // right, down-right, down, down-left
  const int dx[4] = {1, 1, 0, -1};
  const int dy[4] = {0, 1, 1, 1};

  std::vector<float> feature;
  feature.reserve(kGrid * kGrid * 4 * 5);
  for (int gy = 0; gy < kGrid; gy++) {
    for (int gx = 0; gx < kGrid; gx++) {
      const int x0 = gx * grey.cols / kGrid, x1 = (gx + 1) * grey.cols / kGrid;
      const int y0 = gy * grey.rows / kGrid, y1 = (gy + 1) * grey.rows / kGrid;

      for (int o = 0; o < 4; o++) {
        std::vector<double> m(static_cast<std::size_t>(kLevels) * kLevels, 0.0);
        double total = 0.0;

        for (int y = y0; y < y1; y++) {
          const uchar* row = grey.ptr<uchar>(y);
          for (int x = x0; x < x1; x++) {
            const int ny = y + dy[o], nx = x + dx[o];
            if (ny < y0 || ny >= y1 || nx < x0 || nx >= x1) continue;
            const int a = row[x] >> kShift;
            const int b = grey.ptr<uchar>(ny)[nx] >> kShift;
            m[static_cast<std::size_t>(a) * kLevels + b] += 1.0;
            total += 1.0;
          }
        }
        if (total <= 0.0) total = 1.0;

        double energy = 0, entropy = 0, contrast = 0, homogeneity = 0, maxp = 0;
        for (int a = 0; a < kLevels; a++) {
          for (int b = 0; b < kLevels; b++) {
            const double p = m[static_cast<std::size_t>(a) * kLevels + b] / total;
            if (p <= 0.0) continue;
            energy += p * p;
            entropy -= p * std::log(p);
            contrast += (a - b) * (a - b) * p;
            homogeneity += p / (1.0 + std::abs(a - b));
            if (p > maxp) maxp = p;
          }
        }
        feature.push_back(static_cast<float>(energy));
        feature.push_back(static_cast<float>(entropy));
        feature.push_back(static_cast<float>(contrast));
        feature.push_back(static_cast<float>(homogeneity));
        feature.push_back(static_cast<float>(maxp));
      }
    }
  }
  return feature;
}

std::vector<float> colourSpatialVariance(const cv::Mat& bgr) {
  requireBgr(bgr, "colourSpatialVariance");

  constexpr int kBins = 8;  // coarse hue bins
  cv::Mat hsv;
  cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);

  std::vector<double> count(kBins, 0.0), sx(kBins, 0.0), sy(kBins, 0.0), sxx(kBins, 0.0),
      syy(kBins, 0.0);

  for (int y = 0; y < hsv.rows; y++) {
    const cv::Vec3b* row = hsv.ptr<cv::Vec3b>(y);
    for (int x = 0; x < hsv.cols; x++) {
      if (row[x][1] < kMinSaturation || row[x][2] < kMinValue) continue;
      int h = row[x][0] * kBins / 180;
      if (h >= kBins) h = kBins - 1;

      // positions scaled to [0, 1] so the result does not depend on the size
      const double px = static_cast<double>(x) / hsv.cols;
      const double py = static_cast<double>(y) / hsv.rows;
      count[h] += 1.0;
      sx[h] += px;
      sy[h] += py;
      sxx[h] += px * px;
      syy[h] += py * py;
    }
  }

  const double totalPixels = static_cast<double>(hsv.rows) * hsv.cols;
  std::vector<float> feature;
  feature.reserve(kBins * 3);
  for (int h = 0; h < kBins; h++) {
    const double n = count[h];
    feature.push_back(static_cast<float>(n / totalPixels));  // how much of the frame

    if (n < 2.0) {
      feature.push_back(0.0f);
      feature.push_back(0.0f);
      continue;
    }
    // how spread out it is
    const double mx = sx[h] / n, my = sy[h] / n;
    const double vx = std::max(0.0, sxx[h] / n - mx * mx);
    const double vy = std::max(0.0, syy[h] / n - my * my);
    feature.push_back(static_cast<float>(std::sqrt(vx)));
    feature.push_back(static_cast<float>(std::sqrt(vy)));
  }
  return feature;
}

// ---- feature kinds ----

namespace {

struct KindInfo {
  FeatureKind kind;
  const char* name;
};

constexpr KindInfo kKinds[] = {
    {FeatureKind::CentrePatch, "centre-patch"},
    {FeatureKind::RgChromaticity, "rg"},
    {FeatureKind::RgbHistogram, "rgb"},
    {FeatureKind::TopBottom, "top-bottom"},
    {FeatureKind::ColourTexture, "texture"},
    {FeatureKind::ColourTextureLog, "texture-log"},
    {FeatureKind::ColourSignature, "signature"},
    {FeatureKind::LawsEnergy, "laws"},
    {FeatureKind::Gabor, "gabor"},
    {FeatureKind::Glcm, "glcm"},
    {FeatureKind::ColourSpread, "colour-spread"},
};

}  // namespace

const std::vector<FeatureKind>& allFeatureKinds() {
  static const std::vector<FeatureKind> kinds = [] {
    std::vector<FeatureKind> v;
    for (const KindInfo& k : kKinds) v.push_back(k.kind);
    return v;
  }();
  return kinds;
}

std::string featureKindName(FeatureKind kind) {
  for (const KindInfo& k : kKinds) {
    if (k.kind == kind) return k.name;
  }
  throw std::invalid_argument("deskscope::featureKindName: unknown feature kind");
}

std::optional<FeatureKind> featureKindFromName(const std::string& name) {
  for (const KindInfo& k : kKinds) {
    if (name == k.name) return k.kind;
  }
  return std::nullopt;
}

std::vector<float> computeFeature(const cv::Mat& bgr, FeatureKind kind) {
  switch (kind) {
    case FeatureKind::CentrePatch: return centrePatch7x7(bgr);
    case FeatureKind::RgChromaticity: return rgChromaticityHistogram(bgr, kRgBins);
    case FeatureKind::RgbHistogram: return rgbHistogram(bgr, kRgbBins);
    case FeatureKind::TopBottom: return topBottomHistogram(bgr, kRgbBins);
    case FeatureKind::ColourTexture: return colourTextureHistogram(bgr, kRgbBins, kTextureBins, false);
    case FeatureKind::ColourTextureLog: return colourTextureHistogram(bgr, kRgbBins, kTextureBins, true);
    case FeatureKind::ColourSignature:
      return colourSignatureHistogram(bgr, kSignatureHueBins, kSignatureSatBins);
    case FeatureKind::LawsEnergy: return lawsTextureEnergy(bgr);
    case FeatureKind::Gabor: return gaborResponses(bgr);
    case FeatureKind::Glcm: return glcmFeatures(bgr);
    case FeatureKind::ColourSpread: return colourSpatialVariance(bgr);
  }
  throw std::invalid_argument("deskscope::computeFeature: unknown feature kind");
}

std::vector<int> featureSegments(FeatureKind kind) {
  constexpr int colour = kRgbBins * kRgbBins * kRgbBins;
  switch (kind) {
    case FeatureKind::TopBottom: return {colour, colour};
    case FeatureKind::ColourTexture:
    case FeatureKind::ColourTextureLog: return {colour, kTextureBins};
    default: return {};
  }
}

bool featureNeedsStandardisation(FeatureKind kind) {
  return kind == FeatureKind::Gabor || kind == FeatureKind::Glcm ||
         kind == FeatureKind::ColourSpread;
}

}  // namespace deskscope
