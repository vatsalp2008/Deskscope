// Segmentation: separating objects from the background, cleaning up the
// result, and splitting it into connected regions.
//
// Every stage is written on raw pixels; OpenCV only carries the images. The
// unit tests check each stage against OpenCV's equivalent (cv::threshold,
// cv::erode and cv::dilate, cv::connectedComponentsWithStats).
//
// The scene this is built for is objects on a light, unsaturated surface such
// as white paper, so foreground is whatever is darker or more strongly
// coloured than the background. Binary images use 255 for foreground and 0
// for background.
//
// Invalid input throws std::invalid_argument naming the function.
#pragma once

#include <cstddef>
#include <optional>
#include <vector>

#include <opencv2/core.hpp>

namespace deskscope {

// ---------------------------------------------------------------------------
// Thresholding
//
// Three ideas, in the order thresholdFrame applies them.
//
// A light blur first (blur5x5, in imgproc.h), because single noisy pixels
// otherwise survive thresholding as specks that morphology then has to
// remove. It is cheaper not to create them.
//
// Saturation darkening second. The background is unsaturated, and a strongly
// coloured object can be as bright as the paper and so survive an
// intensity-only threshold. Scaling each pixel's intensity down in proportion
// to its saturation pushes coloured pixels away from the paper without
// touching the paper itself, which has no saturation to scale by.
//
// A threshold computed per frame third. A constant is tuned to one room and
// fails in the next. ISODATA finds the two dominant intensities in the image
// itself and cuts between them, so the threshold follows the lighting.
// ---------------------------------------------------------------------------

// Converts BGR to one channel, darkening saturated pixels as it goes.
//
// Luminance is the usual weighted sum 0.114 B + 0.587 G + 0.299 R.
// Saturation is (max - min) / max, the HSV definition, computed straight from
// the pixel. The result is luminance * (1 - alpha * saturation), rounded.
//
// With alpha 0 this is a plain greyscale conversion. At 1 a fully saturated
// pixel goes to black however bright it was.
//
// bgr:   8UC3.
// alpha: strength of the darkening, clamped to [0, 1].
// Returns 8UC1.
cv::Mat saturationWeightedGrey(const cv::Mat& bgr, float alpha);

// Finds a threshold by one-dimensional k-means with K = 2 (ISODATA).
//
// Samples every stride-th pixel along each axis rather than all of them,
// which matters at video rate: a sixteenth of the pixels gives essentially the
// same two means at a sixteenth of the cost. The two means start at the
// darkest and brightest sampled values; then each sample is assigned to the
// nearer mean and each mean recomputed, until neither moves by a grey level.
//
// grey:   8UC1.
// stride: sample spacing in both directions; values below 1 are treated as 1.
// Returns the midpoint of the two converged means, rounded. A uniform image
// has nothing to separate and returns its single value.
int isodataThreshold(const cv::Mat& grey, int stride = 4);

// Applies a threshold. Objects are darker than the background, so pixels at
// or below the threshold become 255 (foreground) and the rest 0. Foreground is
// white because every later stage, and anyone looking at the mask, expects the
// object to be the bright thing.
//
// grey: 8UC1. Returns 8UC1, 0 or 255.
cv::Mat applyThreshold(const cv::Mat& grey, int threshold);

// The result of thresholdFrame: the mask and the threshold that made it.
struct ThresholdResult {
  cv::Mat binary;     // 8UC1, object 255
  int threshold = 0;  // the cut ISODATA chose, for display
};

// The whole thresholding stage: blur5x5, saturationWeightedGrey,
// isodataThreshold, applyThreshold.
//
// bgr:              8UC3 frame.
// saturationWeight: alpha for saturationWeightedGrey.
// sampleStride:     stride for isodataThreshold.
ThresholdResult thresholdFrame(const cv::Mat& bgr, float saturationWeight = 0.6f,
                               int sampleStride = 4);

// ---------------------------------------------------------------------------
// Morphology
//
// Thresholding produces two kinds of defect, and they need opposite
// treatments. Inside an object there are pinholes, where a highlight or a
// pale marking was bright enough to read as background. Outside it there is
// speckle, where paper texture, a shadow edge or sensor noise was dark enough
// to read as object.
//
// Closing, a dilation followed by an erosion, fills pinholes: the dilation
// swallows them and the erosion puts the outer boundary back. Opening, the
// same two the other way round, deletes speckle: the erosion wipes out
// anything thinner than the structuring element and the dilation restores
// what survived. Both leave anything larger than the element with
// essentially its original area, which is what lets the shape features trust
// the percentage of the bounding box a region fills.
//
// Pixels beyond the border repeat the nearest edge pixel, the same convention
// as the blur. The operations are max and min filters, so they work on any
// 8UC1 image, though they are meant for 0/255 masks.
// ---------------------------------------------------------------------------

// Which neighbours the structuring element covers.
//
// Cross4 is the centre and its four edge-sharing neighbours, a plus sign.
// Square8 is the full 3x3 block. The cross is gentler: it does not grow
// diagonally, so it rounds corners less, while the square closes diagonal
// gaps the cross leaves open.
enum class StructuringElement { Cross4, Square8 };

// Dilation: a pixel becomes foreground if any pixel under the element is, so
// shapes grow by one pixel per iteration. Iterations below 1 count as 1.
cv::Mat dilateBinary(const cv::Mat& binary, StructuringElement element, int iterations = 1);

// Erosion: a pixel stays foreground only if every pixel under the element
// is, so shapes shrink by one pixel per iteration and anything thinner than
// the element disappears. Iterations below 1 count as 1.
cv::Mat erodeBinary(const cv::Mat& binary, StructuringElement element, int iterations = 1);

// Closing: dilate then erode, with the same element and count for both.
// Fills holes and gaps smaller than the element without moving the outer
// boundary.
cv::Mat closeBinary(const cv::Mat& binary, StructuringElement element, int iterations = 1);

// Opening: erode then dilate. Removes specks and thin bridges smaller than the
// element without shrinking what remains.
cv::Mat openBinary(const cv::Mat& binary, StructuringElement element, int iterations = 1);

// The whole cleanup stage: close twice with the square, to fill pinholes
// whether they are diagonal or not, then open once with the cross, the gentler
// element on corners, which is enough to clear single-pixel speckle.
//
// Closing comes first. Opening first would be wrong: a pinhole that reaches
// the object's edge becomes a notch, and opening deepens notches rather than
// filling them. The counts are kept small, because each extra iteration costs
// a pixel of real detail, such as the gap between the blades of a pair of
// scissors, and that detail is what the shape features read.
cv::Mat cleanBinary(const cv::Mat& binary);

// ---------------------------------------------------------------------------
// Connected regions
//
// Classical two-pass labelling with union-find. The first pass sweeps the
// image once, giving each foreground pixel the smallest label among its
// already-visited neighbours, inventing a new label where there is none, and
// recording that two labels are the same region whenever a pixel touches
// both. The second pass replaces every label with the representative of its
// set and renumbers the survivors 1..N.
//
// Union-find is what makes one sweep enough. A U-shaped object is reached
// down both arms before the sweep sees that they join, so the arms get
// different labels; the union records the equivalence the moment the bottom
// of the U is crossed, and the second pass merges them. Without it the image
// would have to be swept repeatedly until nothing changed.
// ---------------------------------------------------------------------------

// What is known about one region after labelling. The statistics are the
// ones cv::connectedComponentsWithStats returns, so the two can be compared
// directly.
//
// The box is axis-aligned, unlike the oriented box in shape.h. It answers
// cheap questions, chiefly whether the region runs into the edge of the
// frame.
struct RegionStats {
  int id = 0;                    // label in the region map, 1..N
  int area = 0;                  // pixel count
  cv::Point2d centroid;          // mean pixel position
  cv::Rect box;                  // axis-aligned bounding box
  bool touchesBorder = false;    // reaches the first or last row or column
};

// A labelled image and the statistics of each region in it.
struct RegionMap {
  cv::Mat labels;                  // CV_32SC1: 0 background, 1..N regions
  std::vector<RegionStats> stats;  // one entry per region, in label order
};

// Labels the foreground of a binary image.
//
// Connectivity is eight-way, OpenCV's default, so a thin object's diagonal
// strands stay one region rather than breaking into a dotted line. Labels
// are deterministic: regions are numbered in the order a raster scan first
// meets them.
//
// binary:  8UC1, foreground non-zero.
// minArea: regions smaller than this are erased to background before
//          renumbering. 0 keeps everything.
RegionMap labelRegions(const cv::Mat& binary, int minArea = 0);

// Picks the region most likely to be the object placed under the camera.
//
// Regions touching the frame edge are ruled out first: they are cut off, so
// their area, centroid and every shape feature describe the visible fragment
// rather than the object, and learning from that would poison the database.
//
// Of the rest, the largest wins, with closeness to the frame centre as the
// tiebreak among regions within 80% of the largest area. Centrality alone is
// wrong: anything printed on the face of an object, such as a logo seen
// through a transparent case, sits nearer the centre than the object's own
// outline, so a rule that only minimises distance to the centre picks the
// logo. Area is the robust signal for which blob is the object. Centrality
// still earns its place as the tiebreak: with two comparable objects in view,
// the one deliberately placed under the camera is the one meant, and area
// cannot tell them apart. The 80% bar is set high so that the choice is
// between two genuine objects, not a marking competing with its object.
//
// If every region touches the border, the largest is returned anyway, so
// that someone filling the frame with an object still sees something and can
// tell from the display that they are too close.
//
// Returns the index into stats, or nothing if stats is empty.
std::optional<std::size_t> selectPrimaryRegion(const std::vector<RegionStats>& stats,
                                               cv::Size frameSize);

// Draws a region map in colour.
//
// Region ids are small consecutive integers, so the map displayed directly is
// almost uniformly black. Each region is drawn in a colour from a fixed
// palette instead, chosen to stay distinguishable from each other and from
// the black background, which random colours do not reliably manage.
//
// Colours are held steady between frames by matching each region to the
// nearest centroid of the previous frame. Without that, a region's colour
// changes whenever the sweep order does, and the display strobes while the
// object sits still, which looks like a bug and hides real ones. Keeping that
// memory is why this is a class rather than a function.
class RegionPalette {
 public:
  RegionPalette();

  // labels: CV_32SC1 map from labelRegions; stats: its statistics.
  // Returns an 8UC3 image, background black.
  cv::Mat colourise(const cv::Mat& labels, const std::vector<RegionStats>& stats);

  // Forgets the previous frame. Call when the video source changes.
  void reset();

 private:
  struct Tracked {
    cv::Point2d centroid;
    int colour = 0;
  };

  std::vector<cv::Vec3b> palette_;  // fixed colour table, BGR
  std::vector<Tracked> previous_;   // last frame's regions
  int nextColour_ = 0;
};

}  // namespace deskscope
