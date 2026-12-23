// Shape features. Why these features and not others is documented in
// shape.h.

#include "deskscope/shape.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include <opencv2/imgproc.hpp>

#include "checks.h"

namespace deskscope {

namespace {

// Compresses a Hu moment onto a scale a distance can use.
//
// Raw Hu moments span several orders of magnitude and the later ones are
// minute, so an untransformed one adds essentially nothing to a Euclidean
// distance however much shape information it carries. A signed logarithm
// brings them into the same range while keeping order and sign.
double logScaleHu(double h) {
  if (h == 0.0) return 0.0;
  return (h < 0.0 ? -1.0 : 1.0) * std::log10(std::fabs(h));
}

}  // namespace

CentralMoments computeCentralMoments(const cv::Mat& labels, int regionId) {
  detail::requireType(labels, CV_32SC1, "computeCentralMoments", "labels");
  detail::require(regionId > 0, "computeCentralMoments", "regionId must be positive");

  // first pass: area and centroid, which the central moments are taken about
  double sumX = 0.0, sumY = 0.0;
  long area = 0;
  for (int y = 0; y < labels.rows; y++) {
    const int* lrow = labels.ptr<int>(y);
    for (int x = 0; x < labels.cols; x++) {
      if (lrow[x] != regionId) continue;
      sumX += x;
      sumY += y;
      area++;
    }
  }
  detail::require(area > 0, "computeCentralMoments",
                  "region " + std::to_string(regionId) + " has no pixels");

  const double cx = sumX / static_cast<double>(area);
  const double cy = sumY / static_cast<double>(area);

  // second pass: the second-order moments about that centroid
  double mu20 = 0.0, mu11 = 0.0, mu02 = 0.0;
  for (int y = 0; y < labels.rows; y++) {
    const int* lrow = labels.ptr<int>(y);
    const double dy = y - cy;
    for (int x = 0; x < labels.cols; x++) {
      if (lrow[x] != regionId) continue;
      const double dx = x - cx;
      mu20 += dx * dx;
      mu11 += dx * dy;
      mu02 += dy * dy;
    }
  }

  CentralMoments m;
  m.m00 = static_cast<double>(area);
  m.centroid = cv::Point2d(cx, cy);
  m.mu20 = mu20;
  m.mu11 = mu11;
  m.mu02 = mu02;
  return m;
}

RegionFeatures computeRegionFeatures(const cv::Mat& labels, int regionId) {
  const CentralMoments m = computeCentralMoments(labels, regionId);
  const double cx = m.centroid.x, cy = m.centroid.y;

  // Axis of least central moment. atan2 rather than atan because either
  // difference can be negative and the quadrant matters; halving puts the
  // angle in the right range for an axis, which is defined only up to 180
  // degrees.
  const double theta = 0.5 * std::atan2(2.0 * m.mu11, m.mu20 - m.mu02);
  const double ct = std::cos(theta), st = std::sin(theta);

  // Project every pixel onto the axis and its perpendicular to find how far
  // the region reaches each way. This is what makes the box oriented.
  double minAlong = std::numeric_limits<double>::max();
  double maxAlong = -std::numeric_limits<double>::max();
  double minAcross = std::numeric_limits<double>::max();
  double maxAcross = -std::numeric_limits<double>::max();

  for (int y = 0; y < labels.rows; y++) {
    const int* lrow = labels.ptr<int>(y);
    const double dy = y - cy;
    for (int x = 0; x < labels.cols; x++) {
      if (lrow[x] != regionId) continue;
      const double dx = x - cx;
      const double along = dx * ct + dy * st;
      const double across = -dx * st + dy * ct;
      minAlong = std::min(minAlong, along);
      maxAlong = std::max(maxAlong, along);
      minAcross = std::min(minAcross, across);
      maxAcross = std::max(maxAcross, across);
    }
  }

  // Each pixel is a unit square, so the box reaches half a pixel beyond the
  // outermost pixel centres. Measured between centres instead, a filled 10x10
  // square would fill 123% of its box and a 100x100 one 102%: a dependence on
  // size that the features exist to avoid.
  minAlong -= 0.5;
  maxAlong += 0.5;
  minAcross -= 0.5;
  maxAcross += 0.5;

  const double lenAlong = maxAlong - minAlong;
  const double lenAcross = maxAcross - minAcross;
  const double boxArea = lenAlong * lenAcross;

  RegionFeatures f;
  f.centroid = m.centroid;
  f.theta = theta;
  f.lengthAlong = lenAlong;
  f.lengthAcross = lenAcross;
  f.minAlong = minAlong;
  f.maxAlong = maxAlong;
  f.minAcross = minAcross;
  f.maxAcross = maxAcross;

  // How much of its own box the shape occupies. A filled rectangle gives 1, a
  // diagonal line approaches 0. Both lengths scale with the object, so the
  // ratio does not.
  f.percentFilled = boxArea > 0.0 ? m.m00 / boxArea : 0.0;

  // Shorter over longer, so the value stays in (0, 1] and does not invert
  // when the object turns through a right angle.
  const double lo = std::min(lenAlong, lenAcross);
  const double hi = std::max(lenAlong, lenAcross);
  f.aspectRatio = hi > 0.0 ? lo / hi : 0.0;

  // Hu moments one and two, from the normalised central moments. Dividing by
  // a power of the area is what removes the dependence on scale:
  // eta_pq = mu_pq / mu00^(1 + (p+q)/2), which for p+q = 2 is mu00^2.
  const double n = m.m00 * m.m00;
  const double eta20 = m.mu20 / n;
  const double eta11 = m.mu11 / n;
  const double eta02 = m.mu02 / n;

  const double hu1 = eta20 + eta02;
  const double hu2 = (eta20 - eta02) * (eta20 - eta02) + 4.0 * eta11 * eta11;
  f.hu1 = logScaleHu(hu1);
  f.hu2 = logScaleHu(hu2);

  // corners of the oriented box, walked round in order so that consecutive
  // pairs trace the rectangle
  const double cornersAlong[4] = {minAlong, maxAlong, maxAlong, minAlong};
  const double cornersAcross[4] = {minAcross, minAcross, maxAcross, maxAcross};
  for (int i = 0; i < 4; i++) {
    const double a = cornersAlong[i], b = cornersAcross[i];
    f.corners[i] = cv::Point2f(static_cast<float>(cx + a * ct - b * st),
                               static_cast<float>(cy + a * st + b * ct));
  }

  return f;
}

std::vector<float> shapeFeatureVector(const RegionFeatures& features) {
  return {static_cast<float>(features.percentFilled), static_cast<float>(features.aspectRatio),
          static_cast<float>(features.hu1), static_cast<float>(features.hu2)};
}

const std::vector<std::string>& shapeFeatureNames() {
  static const std::vector<std::string> names = {"pctFilled", "aspect", "logHu1", "logHu2"};
  return names;
}

void drawRegionFeatures(cv::Mat& img, const RegionFeatures& features, const cv::Scalar& colour) {
  detail::requireType(img, CV_8UC3, "drawRegionFeatures");

  for (int i = 0; i < 4; i++) {
    cv::line(img, features.corners[i], features.corners[(i + 1) % 4], colour, 2, cv::LINE_AA);
  }

  // end to end along the box: the centroid is not midway on an asymmetric
  // object, so half the length either side of it would overshoot one end
  const double ct = std::cos(features.theta), st = std::sin(features.theta);
  const cv::Point2d c = features.centroid;
  cv::line(img, cv::Point2d(c.x + features.minAlong * ct, c.y + features.minAlong * st),
           cv::Point2d(c.x + features.maxAlong * ct, c.y + features.maxAlong * st), colour, 2,
           cv::LINE_AA);

  cv::circle(img, cv::Point(static_cast<int>(c.x), static_cast<int>(c.y)), 4, colour, -1,
             cv::LINE_AA);
}

}  // namespace deskscope
