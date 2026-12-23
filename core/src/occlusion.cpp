// Occlusion from monocular depth: the target's plane in the depth map, the
// mask of what is in front of the scene, and compositing. The reasoning is in
// occlusion.h.

#include "deskscope/occlusion.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include "checks.h"
#include "geometry_detail.h"

namespace deskscope {

using detail::require;

namespace {

// Fewer target pixels than this and there is no plane to speak of.
constexpr int kMinSamples = 12;
// Random triples tried by the least-median search. With 40% of the target
// covered, a triple of plane pixels turns up with probability 0.6^3 = 0.22,
// so a hundred tries all miss with probability below 1e-10.
constexpr int kTriples = 100;
// Each triple is scored on at most this many samples, spread evenly.
constexpr int kScoreSamples = 1500;
// Tukey's biweight constant, 95% efficient on Gaussian noise; residuals
// beyond this many standard deviations get no weight at all.
constexpr double kTukey = 4.685;
constexpr int kReweightings = 8;
// The scale is trusted only if the fitted plane varies across the target the
// way the true inverse depth does, with at least this correlation. It is
// close to 1 when the network and the pose agree on which way the target is
// tilted, and falls when the tilt is too slight for the network to see.
constexpr double kMinAgreement = 0.9;
// The same seed for every frame: a replay must give the same plane.
constexpr std::uint64_t kSeed = 0x0cc1d0e5;

struct Sample {
  double x, y, d, w;
};

void requireSettings(const OcclusionSettings& s, const char* where) {
  require(s.margin >= 0.0, where, "the margin must not be negative");
  require(s.noiseMultiple >= 0.0, where, "noiseMultiple must not be negative");
  require(s.sampleStep >= 1, where, "the sample step must be at least 1");
  require(s.minSpan > 0.0, where, "minSpan must be positive");
  require(s.cleanRadius >= 0, where, "the clean radius must not be negative");
}

void requireLike(const cv::Mat& m, const cv::Mat& like, int type, const char* where,
                 const char* name) {
  detail::requireType(m, type, where, name);
  require(m.size() == like.size(), where,
          std::string(name) + " must be the same size as the depth map");
}

// The plane through the samples by weighted least squares, in coordinates
// centred on (cx, cy) so the normal equations stay well conditioned across a
// 1280-pixel frame. Returns false if the samples are collinear.
bool leastSquaresPlane(const std::vector<Sample>& samples, const std::vector<double>& weight,
                       double cx, double cy, cv::Vec3d& abc) {
  cv::Matx33d ata = cv::Matx33d::zeros();
  cv::Vec3d atb(0, 0, 0);
  for (std::size_t i = 0; i < samples.size(); i++) {
    if (weight[i] <= 0.0) continue;
    const cv::Vec3d a(samples[i].x - cx, samples[i].y - cy, 1.0);
    ata += weight[i] * (a * a.t());
    atb += weight[i] * samples[i].d * a;
  }
  cv::Vec3d p;
  if (!cv::solve(ata, atb, p, cv::DECOMP_CHOLESKY)) return false;
  const cv::Vec3d out(p[0], p[1], p[2] - p[0] * cx - p[1] * cy);
  if (!std::isfinite(out[0]) || !std::isfinite(out[1]) || !std::isfinite(out[2])) return false;
  abc = out;
  return true;
}

// The plane through three samples, or false if they are collinear.
bool planeThrough(const Sample& a, const Sample& b, const Sample& c, cv::Vec3d& abc) {
  const cv::Matx33d m(0.0, 0.0, 1.0, b.x - a.x, b.y - a.y, 1.0, c.x - a.x, c.y - a.y, 1.0);
  const double det = cv::determinant(m);
  // Collinear, or so nearly that the plane would tilt wildly: the area of
  // the triangle in pixels squared, below a few pixels.
  if (std::fabs(det) < 4.0) return false;
  cv::Vec3d p;
  cv::solve(m, cv::Vec3d(a.d, b.d, c.d), p, cv::DECOMP_LU);
  abc = cv::Vec3d(p[0], p[1], p[2] - p[0] * a.x - p[1] * a.y);
  return true;
}

double residual(const Sample& s, const cv::Vec3d& abc) {
  return s.d - (abc[0] * s.x + abc[1] * s.y + abc[2]);
}

// The median of v, which it reorders.
double median(std::vector<double>& v) {
  const auto mid = v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2);
  std::nth_element(v.begin(), mid, v.end());
  return *mid;
}

// The value at fraction q of the way through v in sorted order, which it
// reorders.
double quantile(std::vector<double>& v, double q) {
  const auto at = v.begin() + static_cast<std::ptrdiff_t>(q * static_cast<double>(v.size() - 1));
  std::nth_element(v.begin(), at, v.end());
  return *at;
}

// The spread of a depth map from its 2nd to its 98th percentile, sampled
// every step pixels: the scale the margin is measured against. Percentiles
// rather than the extremes, which are single noisy pixels.
double depthSpread(const cv::Mat& inverseDepth, int step) {
  std::vector<double> v;
  v.reserve(static_cast<std::size_t>((inverseDepth.rows / step + 1) * (inverseDepth.cols / step + 1)));
  for (int y = step / 2; y < inverseDepth.rows; y += step) {
    const float* d = inverseDepth.ptr<float>(y);
    for (int x = step / 2; x < inverseDepth.cols; x += step) {
      if (std::isfinite(d[x])) v.push_back(d[x]);
    }
  }
  if (v.size() < 2) return 0.0;
  const double hi = quantile(v, 0.98);
  return hi - quantile(v, 0.02);
}

}  // namespace

cv::Mat planeInverseDepth(cv::Size size, const Pose& pose, const CameraCalibration& calibration) {
  const char* where = "planeInverseDepth";
  require(size.width > 0 && size.height > 0, where, "the size must be positive");
  detail::requireCalibration(calibration, where);
  cv::Matx33d r;
  cv::Rodrigues(pose.rvec, r);
  // The target's plane is z = 0 in its world: its normal is the world's z
  // axis seen from the camera, and the world origin lies on it.
  const cv::Vec3d normal(r(0, 2), r(1, 2), r(2, 2));
  cv::Mat out = cv::Mat::zeros(size, CV_32FC1);
  cv::Vec3d abc;
  if (!detail::planeInverseDepthCoefficients(calibration.cameraMatrix, normal,
                                             cv::Vec3d(pose.tvec), abc)) {
    return out;
  }
  for (int y = 0; y < size.height; y++) {
    float* o = out.ptr<float>(y);
    const double row = abc[1] * y + abc[2];
    for (int x = 0; x < size.width; x++) {
      // negative where the ray meets the plane behind the camera
      o[x] = static_cast<float>(std::max(0.0, abc[0] * x + row));
    }
  }
  return out;
}

cv::Mat sceneLift(const cv::Mat& sceneInverseDepth, const Pose& pose,
                  const CameraCalibration& calibration) {
  detail::requireType(sceneInverseDepth, CV_32FC1, "sceneLift", "sceneInverseDepth");
  const cv::Mat plane = planeInverseDepth(sceneInverseDepth.size(), pose, calibration);
  cv::Mat lift = cv::Mat::zeros(sceneInverseDepth.size(), CV_32FC1);
  for (int y = 0; y < lift.rows; y++) {
    const float* s = sceneInverseDepth.ptr<float>(y);
    const float* p = plane.ptr<float>(y);
    float* l = lift.ptr<float>(y);
    for (int x = 0; x < lift.cols; x++) {
      // Not clamped at 0: something drawn behind the target should be
      // hidden by the target itself.
      if (s[x] > 0.0f) l[x] = s[x] - p[x];
    }
  }
  return lift;
}

PlaneDepth fitPlaneDepth(const cv::Mat& inverseDepth, const cv::Mat& targetMask,
                         const cv::Mat& trueInverseDepth, const OcclusionSettings& settings) {
  const char* where = "fitPlaneDepth";
  detail::requireType(inverseDepth, CV_32FC1, where, "inverseDepth");
  requireLike(targetMask, inverseDepth, CV_8UC1, where, "targetMask");
  const bool geometry = !trueInverseDepth.empty();
  if (geometry) requireLike(trueInverseDepth, inverseDepth, CV_32FC1, where, "trueInverseDepth");
  requireSettings(settings, where);

  // Sample the target.
  const int step = settings.sampleStep;
  std::vector<Sample> samples;
  double cx = 0.0, cy = 0.0;
  for (int y = step / 2; y < inverseDepth.rows; y += step) {
    const float* d = inverseDepth.ptr<float>(y);
    const uchar* m = targetMask.ptr<uchar>(y);
    const float* w = geometry ? trueInverseDepth.ptr<float>(y) : nullptr;
    for (int x = step / 2; x < inverseDepth.cols; x += step) {
      if (!m[x] || !std::isfinite(d[x])) continue;
      samples.push_back({double(x), double(y), double(d[x]), w ? double(w[x]) : 0.0});
      cx += x;
      cy += y;
    }
  }
  PlaneDepth plane;
  const int n = static_cast<int>(samples.size());
  if (n < kMinSamples) return plane;
  cx /= n;
  cy /= n;

  // Least median of squares: the plane through three random samples that
  // leaves the smallest median residual. Unlike least squares, a hand over
  // part of the target cannot drag it, as long as most of the target shows.
  cv::RNG rng(kSeed);
  const int scoreStride = std::max(1, n / kScoreSamples);
  std::vector<double> scores;
  scores.reserve(static_cast<std::size_t>(n / scoreStride + 1));
  cv::Vec3d best(0, 0, 0);
  double bestMedian = -1.0;
  for (int k = 0; k < kTriples; k++) {
    cv::Vec3d abc;
    if (!planeThrough(samples[rng.uniform(0, n)], samples[rng.uniform(0, n)],
                      samples[rng.uniform(0, n)], abc)) {
      continue;
    }
    scores.clear();
    for (int i = 0; i < n; i += scoreStride) scores.push_back(std::fabs(residual(samples[i], abc)));
    const double med = median(scores);
    if (bestMedian < 0.0 || med < bestMedian) {
      bestMedian = med;
      best = abc;
    }
  }
  if (bestMedian < 0.0) return plane;  // every triple was collinear: a line of pixels

  // The robust standard deviation that goes with it (Rousseeuw's estimate,
  // with his small-sample correction), then iteratively reweighted least
  // squares. Each pass re-estimates the deviation from the samples still
  // weighted, so whatever covers the target does not inflate it.
  std::vector<double> r(samples.size()), weight(samples.size());
  for (int i = 0; i < n; i++) r[i] = std::fabs(residual(samples[i], best));
  std::vector<double> tmp(r);
  double sigma = 1.4826 * (1.0 + 5.0 / (n - 3)) * median(tmp);
  // A perfect plane, in tests: a tiny deviation rather than a division by 0.
  const double smallest = 1e-9 * (1.0 + std::fabs(best[2]));
  for (int pass = 0; pass < kReweightings; pass++) {
    sigma = std::max(sigma, smallest);
    const double cut = kTukey * sigma;
    for (int i = 0; i < n; i++) {
      const double u = r[i] / cut;
      weight[i] = u < 1.0 ? (1.0 - u * u) * (1.0 - u * u) : 0.0;
    }
    if (!leastSquaresPlane(samples, weight, cx, cy, best)) break;
    tmp.clear();
    for (int i = 0; i < n; i++) {
      r[i] = std::fabs(residual(samples[i], best));
      if (r[i] < cut) tmp.push_back(r[i]);
    }
    if (tmp.empty()) break;
    sigma = 1.4826 * median(tmp);
  }
  sigma = std::max(sigma, smallest);

  plane.coefficients = best;
  plane.spread = sigma;
  plane.samples = n;
  std::vector<int> inliers;
  for (int i = 0; i < n; i++) {
    if (r[i] < kTukey * sigma) inliers.push_back(i);
  }
  plane.inlierShare = static_cast<double>(inliers.size()) / n;
  if (!geometry || inliers.size() < static_cast<std::size_t>(kMinSamples)) return plane;

  // The scale: how the fitted plane changes against the true inverse depth
  // across the target, by least squares of one on the other. Both are
  // affine in the pixel position, so if the network's depth is affine in the
  // true inverse depth the fit is exact and the slope is s.
  std::vector<double> w;
  double mw = 0.0, mp = 0.0;
  for (int i : inliers) {
    if (samples[i].w <= 0.0) continue;
    w.push_back(samples[i].w);
    mw += samples[i].w;
    mp += plane.at(samples[i].x, samples[i].y);
  }
  if (w.size() < static_cast<std::size_t>(kMinSamples)) return plane;
  mw /= static_cast<double>(w.size());
  mp /= static_cast<double>(w.size());
  double sww = 0.0, spp = 0.0, swp = 0.0;
  for (int i : inliers) {
    if (samples[i].w <= 0.0) continue;
    const double dw = samples[i].w - mw, dp = plane.at(samples[i].x, samples[i].y) - mp;
    sww += dw * dw;
    spp += dp * dp;
    swp += dw * dp;
  }
  const double hi = quantile(w, 0.95);
  plane.span = (hi - quantile(w, 0.05)) / mw;
  const double agreement = (sww > 0.0 && spp > 0.0) ? swp / std::sqrt(sww * spp) : 0.0;
  if (plane.span >= settings.minSpan && agreement >= kMinAgreement) plane.scale = swp / sww;
  return plane;
}

cv::Mat occlusionMask(const cv::Mat& inverseDepth, const PlaneDepth& plane, const cv::Mat& lift,
                      double scale, const OcclusionSettings& settings) {
  const char* where = "occlusionMask";
  detail::requireType(inverseDepth, CV_32FC1, where, "inverseDepth");
  if (!lift.empty()) requireLike(lift, inverseDepth, CV_32FC1, where, "lift");
  require(std::isfinite(scale) && scale >= 0.0, where, "the scale must be finite and not negative");
  requireSettings(settings, where);

  cv::Mat mask = cv::Mat::zeros(inverseDepth.size(), CV_8UC1);
  if (plane.samples == 0) return mask;

  const double margin = std::max(settings.margin * depthSpread(inverseDepth, settings.sampleStep),
                                 settings.noiseMultiple * plane.spread);
  const bool lifted = !lift.empty() && scale > 0.0;
  const cv::Vec3d& c = plane.coefficients;
  for (int y = 0; y < mask.rows; y++) {
    const float* d = inverseDepth.ptr<float>(y);
    const float* l = lifted ? lift.ptr<float>(y) : nullptr;
    uchar* m = mask.ptr<uchar>(y);
    const double row = c[1] * y + c[2] + margin;
    for (int x = 0; x < mask.cols; x++) {
      // the virtual surface's inverse depth in the network's units, or the
      // plane's where nothing is drawn, plus the margin
      double limit = c[0] * x + row;
      if (l) limit += scale * l[x];
      if (d[x] > limit) m[x] = 255;
    }
  }

  if (settings.cleanRadius > 0) {
    const int k = 2 * settings.cleanRadius + 1;
    const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(k, k));
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel);
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel);
  }
  return mask;
}

cv::Mat compositeOccluded(const cv::Mat& frame, const cv::Mat& layer, const cv::Mat& hidden,
                          double feather) {
  const char* where = "compositeOccluded";
  detail::requireType(frame, CV_8UC3, where, "frame");
  detail::requireType(layer, CV_8UC3, where, "layer");
  detail::requireType(hidden, CV_8UC1, where, "hidden");
  require(layer.size() == frame.size() && hidden.size() == frame.size(), where,
          "frame, layer and hidden must be the same size");
  require(std::isfinite(feather) && feather >= 0.0, where, "feather must not be negative");

  cv::Mat out = layer.clone();
  if (feather == 0.0) {
    frame.copyTo(out, hidden);
    return out;
  }

  cv::Mat alpha;
  cv::compare(hidden, 0, alpha, cv::CMP_NE);
  alpha.convertTo(alpha, CV_32F, 1.0 / 255.0);
  cv::GaussianBlur(alpha, alpha, cv::Size(0, 0), feather);
  for (int y = 0; y < out.rows; y++) {
    const float* a = alpha.ptr<float>(y);
    const cv::Vec3b* f = frame.ptr<cv::Vec3b>(y);
    cv::Vec3b* o = out.ptr<cv::Vec3b>(y);
    for (int x = 0; x < out.cols; x++) {
      if (a[x] <= 0.0f || o[x] == f[x]) continue;
      for (int ch = 0; ch < 3; ch++) {
        o[x][ch] = cv::saturate_cast<uchar>(o[x][ch] + a[x] * (f[x][ch] - o[x][ch]));
      }
    }
  }
  return out;
}

}  // namespace deskscope
