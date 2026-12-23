// Shape features of one region: moments, an oriented bounding box, and the
// features derived from them.
//
// Everything here answers one question: what can be said about a shape that
// stays true when it is moved, turned, or seen from closer up? That rules out
// most obvious descriptions. Where the object is, how large it is in pixels
// and which way it points are all unusable as features, even though all
// three are computed along the way.
//
// Central moments are taken about the region's own centroid, which removes
// position. The axis of least central moment gives the shape its own frame of
// reference, which removes orientation. Ratios of quantities that scale
// together remove size.
//
// The analysis is region-based rather than boundary-based: every sum runs
// over the filled area of the region, never its outline, so a ragged
// boundary pixel moves the result by one pixel's worth out of thousands.
//
// Why not cv::minAreaRect for the box: it returns the smallest enclosing
// rectangle at any angle, which is not generally aligned with the axis of
// least central moment. For a nearly symmetric object the two can disagree by
// a large angle and minAreaRect's answer can jump between frames. The box
// here is tied to the moment axis instead, so it turns with the object the
// way a person expects.
//
// Invalid input throws std::invalid_argument naming the function.
#pragma once

#include <array>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace deskscope {

// Second-order central moments of a region in OpenCV's convention: plain sums
// over the region's pixels, not divided by the area.
struct CentralMoments {
  double m00 = 0.0;      // area
  cv::Point2d centroid;  // first moments over the area
  double mu20 = 0.0, mu11 = 0.0, mu02 = 0.0;
};

// The features of one region, and the geometry needed to draw it.
//
// Only the first four members are invariant, and only those go into the
// feature vector. The rest are for display and cropping; classifying on any
// of them would defeat the point.
struct RegionFeatures {
  // invariant: the features
  double percentFilled = 0.0;  // area over the oriented bounding box's area
  double aspectRatio = 0.0;    // shorter side of that box over the longer
  double hu1 = 0.0, hu2 = 0.0; // first two Hu moments, log-scaled

  // not invariant: for drawing
  cv::Point2d centroid;
  double theta = 0.0;          // axis of least central moment, radians
  double lengthAlong = 0.0;    // extent along the axis
  double lengthAcross = 0.0;   // extent perpendicular to it
  std::array<cv::Point2f, 4> corners{};  // oriented box, in order around it

  // The box as signed offsets from the centroid, along the axis and across
  // it. The box encloses every pixel of the region taken as a unit square, so
  // it reaches half a pixel beyond the outermost pixel centres, and a filled
  // axis-aligned rectangle fills exactly 100% of it at any size.
  //
  // The offsets are what the box is built from, and they are not symmetric: the
  // centroid is the centre of mass, not the centre of the box, so a spoon
  // reaches further on its bowl side. Cropping the object for a network
  // (rotate the frame to level the axis, then cut a rectangle around the
  // centroid) needs these real offsets; half the lengths would let the crop
  // drift off anything asymmetric.
  double minAlong = 0.0, maxAlong = 0.0;
  double minAcross = 0.0, maxAcross = 0.0;
};

// The central moments of one region.
//
// labels:   CV_32SC1 region map, as from labelRegions.
// regionId: the label to measure; must be present in labels.
CentralMoments computeCentralMoments(const cv::Mat& labels, int regionId);

// The full feature set of one region.
//
// After the moments, runs over the region's pixels once more to project each
// onto the moment axis and its perpendicular, which gives the oriented box
// its extent. The axis is not known until the moments are, so this cannot be
// folded into the same pass.
//
// Arguments are as for computeCentralMoments.
RegionFeatures computeRegionFeatures(const cv::Mat& labels, int regionId);

// The invariant features as the vector the object database stores: percent
// filled, aspect ratio, then the two log-scaled Hu moments. The order is
// fixed; stored vectors are compared element by element.
std::vector<float> shapeFeatureVector(const RegionFeatures& features);

// Names of the entries of shapeFeatureVector, in order, for display.
const std::vector<std::string>& shapeFeatureNames();

// Draws the oriented bounding box, the primary axis and the centroid, in
// place. The axis runs the full length of the box so its rotation with the
// object is obvious at a glance.
//
// img: 8UC3, drawn on in place.
void drawRegionFeatures(cv::Mat& img, const RegionFeatures& features, const cv::Scalar& colour);

}  // namespace deskscope
