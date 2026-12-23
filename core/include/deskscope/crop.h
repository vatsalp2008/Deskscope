// Cutting one object out of a frame for a network: turned upright, with a
// margin, square, at the network's input size.
//
// The embedding and the CNN look at pixels, not at a region, so each object
// needs a picture of its own. Taking the axis-aligned box around it would
// leave the network to cope with every rotation the object can lie at on the
// desk, from a handful of training photos. The moment axis that shape.h
// already measures removes that: the crop is rotated so the axis is
// horizontal, and the same object gives nearly the same picture however it
// lies.
//
// The axis says nothing about which end is which, so a crop and its turn
// through 180 degrees are equally upright. The end the box reaches further
// from the centroid goes on the right. Mass gathers at the bulky end, which
// pulls the centroid towards it, so on any object that is not symmetric end
// to end this picks the same way round every time.
//
// The crop is the oriented box grown by the margin on every side, padded to
// a square by repeating its outermost rows or columns, then scaled. Padding
// rather than cutting a larger square from the frame keeps neighbouring
// objects and hands out; repeating the edge rather than filling a colour
// keeps the padding the colour of the desk around the object, so a band of
// black or grey is not there for the network to read as part of it.
//
// Training crops (deskscope-crops) and the crops the recognisers take live
// are made by this one function with the same settings, so the networks see
// at run time exactly what they were trained and indexed on.
//
// Invalid input throws std::invalid_argument naming the function.
#pragma once

#include <opencv2/core.hpp>

#include "deskscope/shape.h"

namespace deskscope {

struct CropSettings {
  // Side of the square crop, in pixels: the networks' input size, so the
  // crop reaches them without another resize.
  int size = 224;
  // Added on every side of the oriented box, as a fraction of its longer
  // side. Some desk around the object gives the network its outline; a
  // fraction of the longer side rather than of each side, so a pen gets
  // room across its width too.
  double margin = 0.1;
};

// Cuts one object out of a frame, upright.
//
// The frame is rotated about the box at its own resolution, sampled
// bilinearly, then scaled to the final size, averaging pixels when it
// shrinks. Where the margin reaches past the edge of the frame, the frame's
// edge is repeated. Nothing is random, so the same frame and features always
// give the same crop, to the bit.
//
// frame:    8UC3 or 8UC1, the frame the features were measured in.
// features: the object's RegionFeatures, in that frame's coordinates. Only
//           the centroid, the axis angle and the box offsets are used.
// Returns a settings.size square of the frame's type.
// Throws std::invalid_argument for an empty or wrongly typed frame, a size
// below 1, a negative margin, or a box with no extent.
cv::Mat uprightCrop(const cv::Mat& frame, const RegionFeatures& features,
                    const CropSettings& settings = {});

}  // namespace deskscope
