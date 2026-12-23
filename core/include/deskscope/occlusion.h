// Occlusion: hiding the virtual scene behind real things in front of it,
// using monocular depth.
//
// The depth network returns relative inverse depth (see depth.h): larger is
// nearer, in units of its own that change from frame to frame. Up to noise
// it is an affine function of the true inverse depth, d = s / Z + t, with a
// scale s and a shift t that are unknown and differ from frame to frame.
// Three facts make that enough:
//
//   1. On a plane, 1/Z is an affine function of the pixel position. So the
//      target's plane in the depth map is d = a x + b y + c, whatever s and t
//      are. Fitting it robustly over the pixels inside the target's outline
//      gives the plane's inverse depth everywhere in the frame, in the
//      network's own units. A hand over part of the target is left out of
//      the fit as outliers. A median would not do: the target is usually
//      tilted, so its depth changes across it.
//
//   2. Anything whose inverse depth is larger than the plane's, by a margin
//      above the noise, is in front of the target.
//
//   3. The pose gives the true 1/Z of the plane at every pixel. Matching the
//      fitted plane against it gives the scale s, whenever the target is
//      tilted enough for 1/Z to change across it. With s, the virtual scene's
//      own depth can be put in the network's units: a virtual surface at true
//      depth Zv in front of the plane at Zp lies at d_plane + s (1/Zv - 1/Zp).
//      A real thing then hides the scene only where it is nearer than the
//      scene's surface, not merely nearer than the target. The difference is
//      large here: the windmill stands five units out of a screen twenty-five
//      units away, and the keyboard and a vase beside the laptop are nearer
//      than the screen but behind the windmill.
//
// When the target faces the camera too squarely to measure s, the scene is
// treated as lying on the target, and anything in front of the target hides
// it. On video a caller can instead keep the last scale it measured.
//
// Invalid input throws std::invalid_argument naming the function.
#pragma once

#include <opencv2/core.hpp>

#include "deskscope/geometry.h"

namespace deskscope {

struct OcclusionSettings {
  // How much nearer than the virtual surface (or the target, where nothing
  // is drawn) a real surface must be to count as in front, as a fraction of
  // the frame's spread of inverse depth, from its 2nd to its 98th
  // percentile. Relative because the network's units change from frame to
  // frame; a few percent because monocular depth is smooth and imprecise
  // near edges.
  double margin = 0.04;
  // The margin is also at least this many times the robust standard
  // deviation of the target's own pixels about the fitted plane, so the
  // target's noise never counts as being in front of it.
  double noiseMultiple = 4.0;
  // The plane is fitted to every n-th pixel in each direction: depth maps
  // are smooth, so sampling loses nothing but time.
  int sampleStep = 4;
  // The least variation of the target's true inverse depth across it, as a
  // fraction of its mean (from the 5th to the 95th percentile), for the
  // scale to be measured. Below it the target faces the camera too squarely
  // and the scale is left at 0.
  double minSpan = 0.05;
  // Radius in pixels of the opening, then closing, that clean the mask:
  // opening removes specks of noise, closing fills pinholes.
  int cleanRadius = 3;
};

// The target's plane as the depth network sees it.
struct PlaneDepth {
  // The plane's inverse depth at pixel (x, y): c[0] x + c[1] y + c[2], in the
  // network's units.
  cv::Vec3d coefficients;
  // Robust standard deviation of the target's pixels about the plane, in the
  // network's units: how flat the network sees the target.
  double spread = 0.0;
  // The share of the sampled target pixels that fit the plane; the rest are
  // whatever covers the target, or noise.
  double inlierShare = 0.0;
  // Target pixels sampled; 0 when the target showed too few pixels to fit,
  // and then nothing counts as in front of it.
  int samples = 0;
  // How much the target's true inverse depth varies across it, as in
  // OcclusionSettings::minSpan; 0 when no true inverse depth was given.
  double span = 0.0;
  // Network units per unit of true inverse depth (1 / world units): s in
  // d = s / Z + t. 0 when it could not be measured.
  double scale = 0.0;

  double at(double x, double y) const {
    return coefficients[0] * x + coefficients[1] * y + coefficients[2];
  }
};

// The true inverse depth 1/Z of the target's plane (z = 0 in its world) at
// every pixel, Z in world units along the camera's axis. Pinhole projection;
// lens distortion is ignored, as in drawMesh's depth layer, so the two agree.
// Pixels whose ray never meets the plane in front of the camera are 0.
//
// Returns CV_32FC1 of the given size. Throws std::invalid_argument for a
// size that is not positive or a calibration without a focal length.
cv::Mat planeInverseDepth(cv::Size size, const Pose& pose, const CameraCalibration& calibration);

// How far the virtual scene stands out of its target toward the camera, at
// every pixel: 1/Z of the scene's surface minus 1/Z of the plane behind it.
// Positive for anything standing on the target; 0 where nothing was drawn.
//
// sceneInverseDepth: CV_32FC1, as drawMesh writes it for the same pose.
cv::Mat sceneLift(const cv::Mat& sceneInverseDepth, const Pose& pose,
                  const CameraCalibration& calibration);

// Fits the target's plane in a depth map, robustly: a least-median-of-
// squares search over random triples of pixels, which tolerates almost half
// of the target being covered, then iteratively reweighted least squares
// with Tukey's biweight. The random choices are seeded, so a replay gives
// the same plane every time.
//
// inverseDepth:      CV_32FC1, as DepthEstimator::estimate returns or
//                    DepthStabiliser::smoothed holds.
// targetMask:        CV_8UC1 of the same size, non-zero on the target's
//                    pixels (its projected outline, filled).
// trueInverseDepth:  optional, CV_32FC1 of the same size, the true inverse
//                    depth of the target's plane, from planeInverseDepth.
//                    With it the scale is measured, when the target is
//                    tilted enough; without it the scale is 0.
PlaneDepth fitPlaneDepth(const cv::Mat& inverseDepth, const cv::Mat& targetMask,
                         const cv::Mat& trueInverseDepth = cv::Mat(),
                         const OcclusionSettings& settings = {});

// Where a real surface is in front of the virtual scene: nearer than the
// scene's surface by the margin where the scene is drawn, and nearer than
// the target's plane elsewhere. Cleaned by an opening and a closing.
//
// inverseDepth: CV_32FC1, the map the plane was fitted to.
// lift:         optional, CV_32FC1 of the same size, from sceneLift; empty
//               treats the whole scene as lying on the target.
// scale:        network units per unit of true inverse depth, usually
//               plane.scale; 0 also treats the scene as lying on the target.
// Returns CV_8UC1, 255 in front and 0 elsewhere; all 0 for a plane with no
// samples.
cv::Mat occlusionMask(const cv::Mat& inverseDepth, const PlaneDepth& plane,
                      const cv::Mat& lift = cv::Mat(), double scale = 0.0,
                      const OcclusionSettings& settings = {});

// The virtual layer over the frame, except where something real hides it.
//
// The layer is the frame with the scene drawn on it, rather than the scene
// on an empty background: drawMesh blends its anti-aliased edges and darkens
// the target for shadows, and both are kept exactly as drawn. The layer's
// coverage is wherever it differs from the frame; elsewhere the two agree
// and the mask changes nothing. Shadows are hidden too, as they should be: a
// shadow lies on the target, behind whatever is in front of it.
//
// frame, layer: 8UC3, the same size.
// hidden:       CV_8UC1 of the same size, non-zero where the frame shows
//               through, as occlusionMask returns.
// feather:      standard deviation in pixels of the blur that softens the
//               mask's edges, whose position the upsampled depth map knows
//               only to a few pixels; 0 for hard edges.
// Returns a new 8UC3 image.
cv::Mat compositeOccluded(const cv::Mat& frame, const cv::Mat& layer, const cv::Mat& hidden,
                          double feather = 1.5);

}  // namespace deskscope
