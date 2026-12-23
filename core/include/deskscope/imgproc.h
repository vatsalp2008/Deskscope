// Image filters written on raw pixels: a blur, gradients, and colour and
// depth effects.
//
// Every function takes its input by const reference and returns a new image,
// so nothing modifies its source and the result can be assigned back to the
// same variable. Invalid input (an empty image, the wrong type, a parameter
// out of range) throws std::invalid_argument naming the function.
//
// Images are OpenCV's BGR channel order throughout.
#pragma once

#include <opencv2/core.hpp>

namespace deskscope {

// ---------------------------------------------------------------------------
// Smoothing and gradients
// ---------------------------------------------------------------------------

// Separable 5x5 binomial blur.
//
// The kernel [1 4 6 4 1] / 16 is applied horizontally then vertically: two
// passes of five multiplies per pixel instead of one pass of twenty-five.
// Pixels beyond the border repeat the edge pixel, so the output is the same
// size as the input and its edge rows are still usable.
//
// The horizontal pass keeps its full sum and the result is rounded once at
// the end, so it stays within a grey level of an exact float convolution.
//
// src: 8-bit, one or three channels. Returns an image of the same type.
cv::Mat blur5x5(const cv::Mat& src);

// 3x3 Sobel X filter, positive to the right: [-1 0 1] horizontally, then
// [1 2 1] / 4 vertically. Responds to vertical edges.
//
// Dividing the smoothing pass by 4 keeps every value inside [-255, 255], so
// the result is OpenCV's unscaled Sobel divided by four (rounded toward
// zero). The one-pixel frame around the image is 0 rather than a guess at
// what lies beyond the border.
//
// src: 8-bit, one or three channels, at least 3x3.
// Returns CV_16S with the same number of channels.
cv::Mat sobelX3x3(const cv::Mat& src);

// 3x3 Sobel Y filter, positive up: [1 2 1] / 4 horizontally, then [1 0 -1]
// vertically. Responds to horizontal edges. Positive up means a pixel that is
// brighter above than below gives a positive value, the opposite sign to
// OpenCV's Sobel, whose y axis points down the image.
//
// Here the smoothing pass comes first and is divided (rounding down) before
// the difference, so the result is within one level of OpenCV's unscaled
// Sobel divided by minus four rather than exactly equal to it.
//
// Arguments, range and border are as for sobelX3x3.
cv::Mat sobelY3x3(const cv::Mat& src);

// Gradient magnitude from a pair of Sobel images, per channel:
// sqrt(sx*sx + sy*sy), truncated and clamped to 255. A full-strength edge in
// both directions reaches sqrt(2) * 255, about 360, so the clamp does real
// work.
//
// sx, sy: CV_16S with one or three channels, the same size and type.
// Returns CV_8U with the same number of channels.
cv::Mat gradientMagnitude(const cv::Mat& sx, const cv::Mat& sy);

// ---------------------------------------------------------------------------
// Colour effects (8UC3 in, 8UC3 out)
// ---------------------------------------------------------------------------

// A stylised greyscale: 255 minus the red channel, copied into all three
// channels. Deliberately unlike a luminance conversion: bright reds come out
// dark and the tones are reversed, much like a negative.
cv::Mat invertedGreyscale(const cv::Mat& src);

// Sepia tone. Each output channel is a weighted sum of all three input
// channels, using the standard sepia matrix. All three source values are read
// before any output channel is written, so a newly computed channel can never
// feed the next. Results are clamped to 255 because the green and red rows of
// the matrix sum to more than 1.
//
// vignette: when true, darkens the result toward the corners, with a
//           quadratic falloff down to 30% brightness.
cv::Mat sepia(const cv::Mat& src, bool vignette = false);

// Blurs, then quantises each channel into `levels` buckets, a posterised
// result with levels^3 possible colours. Blurring first puts the band edges on
// smooth regions rather than on sensor noise, which would dither them.
//
// Bucket size is b = 255 / levels, and a value x maps to (x / b) * b in
// integer arithmetic. More levels than distinct values returns the blur.
//
// levels: at least 1.
cv::Mat blurQuantize(const cv::Mat& src, int levels = 10);

// Colour pop: pixels whose hue lies within a band around a target hue keep
// their colour; everything else becomes luminance grey.
//
// True luminance is used for the grey, not invertedGreyscale: inverting
// crushes red-heavy regions to near-black, so the desaturated areas read as
// dark blotches and the kept colour stops standing out. Washed-out and very
// dark pixels have a meaningless hue, so a pixel also needs some saturation
// and brightness to keep its colour.
//
// hueTarget:    centre of the kept band in OpenCV's hue range, [0, 180).
// hueTolerance: half-width of the band, in the same units, at least 0. Hue
//               wraps, so a band near 0 spans both ends of the range.
cv::Mat colourPop(const cv::Mat& src, int hueTarget, int hueTolerance = 15);

// Cartoon effect, after Winnemoller, Olsen and Gooch, "Real-Time Video
// Abstraction" (ACM TOG, 2006). The pipeline follows Figure 2 of the paper:
//
//   BGR -> Lab, iterated bilateral filtering, soft luminance quantisation,
//   difference-of-Gaussians edges, combine, Lab -> BGR
//
// Working in Lab matters: only luminance is abstracted and quantised, so
// colours stay put while shading flattens. Quantisation uses the paper's
// Equation 6, whose tanh transition keeps the result temporally stable; hard
// bucketing makes a noisy pixel flip between bins and flicker in video.
//
// bins:                luminance quantisation bins, at least 2; the paper
//                      uses 8 to 10.
// sigmaE:              spatial scale of the DoG edge detector, above 0.
//                      Larger values give coarser, thicker edges.
// bilateralIterations: bilateral filter passes; the paper uses 3 or 4. More
//                      is smoother and proportionally slower.
cv::Mat cartoonise(const cv::Mat& src, int bins = 10, float sigmaE = 2.0f,
                   int bilateralIterations = 3);

// ---------------------------------------------------------------------------
// Depth effects. Depth maps are 8UC1 with near surfaces bright and far ones
// dark, as monocular depth networks report relative inverse depth.
// ---------------------------------------------------------------------------

// A mask of depth discontinuities: the silhouettes where one object ends and
// what lies behind it begins. Computed with sobelX3x3, sobelY3x3 and
// gradientMagnitude on the depth map itself.
//
// depth:     8UC1 depth map.
// threshold: gradient magnitude above which a pixel counts as a depth edge.
// Returns 8UC1: 255 on a depth edge, 0 elsewhere.
cv::Mat depthEdgeMask(const cv::Mat& depth, int threshold = 40);

// Atmospheric fog driven by depth. Light surviving haze falls off
// exponentially with distance (Beer-Lambert), so the blend uses transmittance
// t = exp(-density * distance), giving out = src*t + fogColour*(1-t). Near
// pixels keep their colour and far ones fade into the fog. Distance is taken
// as (255 - depth) / 255, because the depth map is bright when near.
//
// src:       8UC3 image.
// depth:     8UC1 depth map, the same size as src.
// density:   fog thickness. 0 leaves the image untouched; 3 to 5 is a strong
//            haze.
// fogColour: BGR colour the distance fades toward.
cv::Mat depthFog(const cv::Mat& src, const cv::Mat& depth, float density = 3.0f,
                 const cv::Scalar& fogColour = cv::Scalar(210, 200, 190));

// ---------------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------------

// Draws one four-pointed sparkle with an additive glow, in place.
//
// The star is an eight-vertex polygon alternating four long points on its
// axes with four short vertices on the diagonals. That ratio is what makes it
// read as a sparkle: push the inner vertices outward and the same polygon
// degenerates into a plus sign.
//
// The glow is added rather than painted over, on a small region around the
// star, so a bright background stays bright instead of turning into a grey
// patch.
//
// img:        8UC3 image, drawn on in place.
// centre:     centre of the sparkle.
// radius:     distance from the centre to the tip of a long point.
// angle:      rotation in radians, so a field of sparkles is not all aligned.
// brightness: 0 to 1, scaling both the glow and the core. A radius or
//             brightness of 0 or below draws nothing.
void drawSparkleStar(cv::Mat& img, cv::Point centre, float radius, float angle,
                     float brightness);

}  // namespace deskscope
