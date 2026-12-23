// Whole-image feature vectors for retrieval: colour histograms and texture
// descriptors.
//
// Every extractor turns an 8UC3 BGR image into a flat vector of floats, so
// one ranking routine (retrieval.h) serves all of them and a vector can be
// stored without the reader knowing which feature it holds. Histograms are
// written as explicit loops over pixels, not cv::calcHist, and are normalised
// so their bins sum to 1, which keeps images of different sizes comparable
// and is what histogram intersection assumes.
//
// The shape features of a single segmented region are in shape.h.
//
// Invalid input (an empty image, the wrong type, a bin count out of range)
// throws std::invalid_argument naming the function.
#pragma once

#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace deskscope {

// Default bin counts. FeatureKind and featureSegments use these, so the
// extractor and the distance that has to know the layout cannot disagree.
inline constexpr int kRgBins = 16;            // per axis: 16 x 16 bins
inline constexpr int kRgbBins = 8;            // per channel: 8 x 8 x 8 bins
inline constexpr int kTextureBins = 16;       // gradient magnitude bins
inline constexpr int kSignatureHueBins = 16;
inline constexpr int kSignatureSatBins = 4;

// ---------------------------------------------------------------------------
// Extractors
// ---------------------------------------------------------------------------

// The 7x7 square of pixels at the centre of the image, row by row with the
// three channels interleaved: 147 raw values, not normalised, because this is
// compared by sum of squared differences, which needs the original scale. The
// window starts at ((rows - 7) / 2, (cols - 7) / 2), an equal margin on both
// sides when a dimension is even.
//
// bgr: 8UC3, at least 7x7.
std::vector<float> centrePatch7x7(const cv::Mat& bgr);

// A 2D histogram over rg chromaticity, r = R/(R+G+B) and g = G/(R+G+B).
// Dividing by the total intensity removes brightness, so this matches on the
// colour of a surface rather than on how brightly it is lit. A pixel that is
// exactly black has no chromaticity and goes in the (0, 0) bin, which keeps
// the total equal to the pixel count.
//
// bins: bins along each of r and g, at least 1. Returns bins*bins values,
//       r-major, summing to 1.
std::vector<float> rgChromaticityHistogram(const cv::Mat& bgr, int bins = kRgBins);

// A 3D histogram over raw B, G and R. Unlike chromaticity it responds to
// brightness, so a dark red and a bright red land in different bins.
//
// bins: bins per channel, 1 to 256. Returns bins^3 values, indexed
//       (b * bins + g) * bins + r, summing to 1.
std::vector<float> rgbHistogram(const cv::Mat& bgr, int bins = kRgbBins);

// Two RGB histograms, over the top half of the image and the bottom half,
// concatenated. Each half is normalised on its own, so the two carry equal
// weight whatever their pixel counts. Splitting horizontally records coarse
// layout that a single histogram loses: sky above ground and ground above sky
// have the same overall colours.
//
// bgr:  8UC3, at least two rows.
// bins: bins per channel, per half, 1 to 256. Returns 2 * bins^3 values.
std::vector<float> topBottomHistogram(const cv::Mat& bgr, int bins = kRgbBins);

// A whole-image RGB histogram followed by a histogram of gradient magnitude,
// each normalised separately so a distance can weight them equally.
//
// The gradient is taken on luminance (sobelX3x3, sobelY3x3 and
// gradientMagnitude from imgproc.h) so this half describes structure and
// leaves colour to the other.
//
// colourBins:  bins per colour channel, 1 to 256.
// textureBins: gradient magnitude bins, 1 to 256.
// logScale:    compresses the magnitude axis logarithmically before binning.
//              This matters more than it sounds. Gradient magnitudes in
//              natural images are heavy-tailed and crowd toward zero, so with
//              linear bins most of the mass lands in the first one or two and
//              the rest are nearly empty. The texture half then barely varies
//              between images while still taking half the distance weight,
//              diluting the colour half instead of adding to it. Log spacing
//              puts the bin boundaries where the data is.
// Returns colourBins^3 + textureBins values.
std::vector<float> colourTextureHistogram(const cv::Mat& bgr, int colourBins = kRgbBins,
                                          int textureBins = kTextureBins, bool logScale = false);

// A hue-saturation histogram built only from pixels that carry real colour.
//
// Nearly grey and nearly black pixels (OpenCV saturation below 60 or value
// below 50) are skipped rather than binned. Their hue is numerically
// unstable, and they are usually the background (paper, desk, concrete,
// overcast sky) rather than the object. Saturation is kept as a second axis
// so a strong yellow object is not confused with a pale yellow wall.
//
// Normalised over the colourful pixels only, so two images are compared on
// which colours they contain, not on how much of the frame is colourful. An
// image with no colourful pixels gives all zeros, a meaningful answer rather
// than an error.
//
// hueBins, satBins: at least 1. Returns hueBins * satBins values, hue-major.
std::vector<float> colourSignatureHistogram(const cv::Mat& bgr, int hueBins = kSignatureHueBins,
                                            int satBins = kSignatureSatBins);

// Laws texture energy. The greyscale image is convolved with the outer
// products of the five 1D Laws kernels (L5 level, E5 edge, S5 spot, W5 wave,
// R5 ripple), and the mean absolute response of each filter is one value.
//
// Every response is divided by the L5L5 response first. L5L5 is the only one
// of the twenty-five kernels that does not sum to zero, so its response is
// the local brightness; the others are difference filters that scale with
// illumination. Dividing by it makes the descriptor depend on texture rather
// than on how brightly the surface was lit.
//
// Returns 24 values (every pair but L5L5 itself), summing to 1.
std::vector<float> lawsTextureEnergy(const cv::Mat& bgr);

// Gabor filter bank responses: 4 orientations by 3 wavelengths (4, 8 and 16
// pixels), with the mean absolute response pooled over a 3x3 grid of cells.
//
// A Gabor filter is a sinusoid under a Gaussian envelope, the best available
// compromise between locating a signal in space and in frequency. Pooling per
// cell rather than over the whole frame keeps a coarse record of where each
// frequency and orientation occurs: a single average cannot tell strong
// vertical structure at the top of a picture from the same structure along
// its bottom edge, and for retrieval that difference is most of the
// information.
//
// Not normalised: these are heterogeneous statistics, to be standardised
// against the gallery before ranking (featureNeedsStandardisation).
//
// bgr: 8UC3, at least 3x3. Returns 108 values.
std::vector<float> gaborResponses(const cv::Mat& bgr);

// Grey-level co-occurrence features. A co-occurrence matrix counts how often
// each pair of grey levels appears at a fixed offset from one another; five
// standard statistics are taken from it: energy, entropy, contrast,
// homogeneity and maximum probability.
//
// Unlike a histogram of gradient magnitudes, which records only how much edge
// strength is present, this records how intensities are arranged relative to
// one another, so it separates a fine regular pattern from a coarse one with
// the same contrast.
//
// Grey levels are quantised to 16 (256 would leave the matrix mostly zeros),
// the matrix is built at four offsets (right, down-right, down, down-left) so
// the descriptor is not tied to one direction, and everything is pooled over
// a 2x2 grid, for the same reason as the Gabor descriptor. Stored raw, to be
// standardised against the gallery.
//
// bgr: 8UC3, at least 2x2. Returns 80 values: per cell, per offset, the five
// statistics.
std::vector<float> glcmFeatures(const cv::Mat& bgr);

// Spatial spread of colour. For each of 8 coarse hue bins: the fraction of
// the frame that colour covers, and the standard deviation of its pixels'
// positions horizontally and vertically (positions scaled to [0, 1], so the
// result does not depend on image size). Pixels without usable colour are
// skipped, as in colourSignatureHistogram.
//
// A compact blob and a scattering of the same colour cover the same fraction
// of the frame and give identical colour histograms, but very different
// spreads. That is the distinction a plain histogram cannot make, and the one
// that matters when looking for a single object of a given colour.
//
// Returns 24 values. Stored raw, to be standardised against the gallery.
std::vector<float> colourSpatialVariance(const cv::Mat& bgr);

// ---------------------------------------------------------------------------
// Feature kinds: one name per extractor at its default settings, so a program
// can choose a feature by name and the retrieval code can pick the distance
// that goes with it.
// ---------------------------------------------------------------------------

enum class FeatureKind {
  CentrePatch,       // centrePatch7x7
  RgChromaticity,    // rgChromaticityHistogram
  RgbHistogram,      // rgbHistogram
  TopBottom,         // topBottomHistogram
  ColourTexture,     // colourTextureHistogram, linear magnitude bins
  ColourTextureLog,  // colourTextureHistogram, log magnitude bins
  ColourSignature,   // colourSignatureHistogram
  LawsEnergy,        // lawsTextureEnergy
  Gabor,             // gaborResponses
  Glcm,              // glcmFeatures
  ColourSpread,      // colourSpatialVariance
};

// Every kind, in declaration order.
const std::vector<FeatureKind>& allFeatureKinds();

// The command-line name of a kind: "centre-patch", "rg", "rgb", "top-bottom",
// "texture", "texture-log", "signature", "laws", "gabor", "glcm",
// "colour-spread".
std::string featureKindName(FeatureKind kind);

// The kind with the given name, or nothing if the name is not known.
std::optional<FeatureKind> featureKindFromName(const std::string& name);

// Computes a feature at its default settings.
std::vector<float> computeFeature(const cv::Mat& bgr, FeatureKind kind);

// How a vector divides into independently comparable histograms: the
// top-bottom feature is two halves, the texture features a colour histogram
// followed by a gradient histogram. Returns the length of each part in order,
// or an empty vector when the feature is compared as one piece.
std::vector<int> featureSegments(FeatureKind kind);

// Whether a feature is a set of heterogeneous statistics rather than a
// distribution, and so has to be standardised before distances mean anything.
//
// A histogram's bins all share a unit, a fraction of the pixels, so they
// compare directly. The filter-bank and co-occurrence descriptors do not: one
// dimension might be a mean filter response in the hundredths, the next an
// entropy in single digits. Compared raw, whichever dimension has the largest
// numbers dominates the distance whether or not it carries information.
// Normalising them to sum to one and using histogram intersection is worse
// still, because intersection assumes a distribution. The fix is to rescale
// each dimension by its spread across the gallery (standardiseFeatureSet in
// retrieval.h) and use a Euclidean distance.
bool featureNeedsStandardisation(FeatureKind kind);

}  // namespace deskscope
