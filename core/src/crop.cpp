// Upright object crops. Why they are cut this way is in crop.h.

#include "deskscope/crop.h"

#include <algorithm>
#include <cmath>

#include <opencv2/imgproc.hpp>

#include "checks.h"

namespace deskscope {

using detail::require;

cv::Mat uprightCrop(const cv::Mat& frame, const RegionFeatures& features,
                    const CropSettings& settings) {
  const char* where = "uprightCrop";
  detail::requireGreyOrBgr8(frame, where, "frame");
  require(settings.size >= 1, where, "size must be at least 1");
  require(std::isfinite(settings.margin) && settings.margin >= 0.0, where,
          "margin must not be negative");
  double theta = features.theta;
  double minAlong = features.minAlong, maxAlong = features.maxAlong;
  double minAcross = features.minAcross, maxAcross = features.maxAcross;
  require(std::isfinite(theta) && std::isfinite(features.centroid.x) &&
              std::isfinite(features.centroid.y) && maxAlong > minAlong && maxAcross > minAcross,
          where, "the object's box has no extent");

  // The longer reach goes on the right: turning the axis through 180 degrees
  // negates both offsets and swaps their ends.
  if (-minAlong > maxAlong) {
    theta += CV_PI;
    const double a = minAlong, c = minAcross;
    minAlong = -maxAlong;
    maxAlong = -a;
    minAcross = -maxAcross;
    maxAcross = -c;
  }
  const double ct = std::cos(theta), st = std::sin(theta);

  const double lenAlong = maxAlong - minAlong, lenAcross = maxAcross - minAcross;
  const double pad = settings.margin * std::max(lenAlong, lenAcross);
  const int w = std::max(1, static_cast<int>(std::lround(lenAlong + 2.0 * pad)));
  const int h = std::max(1, static_cast<int>(std::lround(lenAcross + 2.0 * pad)));

  // The middle of the box, which is not the centroid on an asymmetric object.
  const double midAlong = 0.5 * (minAlong + maxAlong), midAcross = 0.5 * (minAcross + maxAcross);
  const double cx = features.centroid.x + midAlong * ct - midAcross * st;
  const double cy = features.centroid.y + midAlong * st + midAcross * ct;

  // Pixel (u, v) of the upright picture samples the frame u - (w-1)/2 along
  // the axis and v - (h-1)/2 across it from the middle of the box: the
  // inverse map, which warpAffine applies directly with WARP_INVERSE_MAP.
  const double u0 = 0.5 * (w - 1), v0 = 0.5 * (h - 1);
  const cv::Matx23d toFrame(ct, -st, cx - ct * u0 + st * v0,  //
                            st, ct, cy - st * u0 - ct * v0);
  cv::Mat upright;
  cv::warpAffine(frame, upright, toFrame, cv::Size(w, h), cv::INTER_LINEAR | cv::WARP_INVERSE_MAP,
                 cv::BORDER_REPLICATE);

  const int side = std::max(w, h);
  const int top = (side - h) / 2, left = (side - w) / 2;
  cv::Mat square;
  cv::copyMakeBorder(upright, square, top, side - h - top, left, side - w - left,
                     cv::BORDER_REPLICATE);
  if (side == settings.size) return square;

  // Rotated at full resolution first and scaled after, so a large object
  // shrinks by averaging; warpAffine alone would only sample it, and alias.
  cv::Mat out;
  cv::resize(square, out, cv::Size(settings.size, settings.size), 0, 0,
             side > settings.size ? cv::INTER_AREA : cv::INTER_LINEAR);
  return out;
}

}  // namespace deskscope
