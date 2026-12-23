// Drawing what the pipeline found onto a frame: each object's oriented box
// and axis, its name, and a mark on anything unknown or cut off.
//
// Drawing only. Nothing here keeps state or opens a window, so a test, a
// tool writing figures and the live app all draw the same picture.
//
// Invalid input throws std::invalid_argument naming the function.
#pragma once

#include <string>

#include <opencv2/core.hpp>

#include "deskscope/pipeline.h"

namespace deskscope {

// The colour each status is drawn in, BGR: green for known, orange for
// unknown, red for cut off. One place, so a legend cannot disagree with the
// boxes.
cv::Scalar statusColour(DetectionStatus status);

// Text with a dark outline, readable over both white paper and a dark
// object. origin is the left end of the baseline, as for cv::putText.
//
// img: 8UC3, drawn on in place.
void drawOutlinedText(cv::Mat& img, const std::string& text, cv::Point origin, double scale,
                      const cv::Scalar& colour, int thickness = 1);

// One detection: its oriented box, axis and centroid in the colour of its
// status, its name above the box, and a question-mark badge if it is
// unknown. The primary object is drawn heavier, with a second line giving
// the numbers that decide what it is called (the distance to its match and
// its novelty, or the CNN's probability); the others get only their name, to
// keep a busy desk readable.
//
// img: 8UC3, drawn on in place.
void drawDetection(cv::Mat& img, const Detection& detection, bool primary);

// Every detection of a frame, the primary last so it sits on top. A cut-off
// region is drawn only if it is the primary: the others are nearly always
// background running off the frame.
//
// img: 8UC3 of the size of the frame the result came from; positions are in
// that frame's pixels, so any other size throws.
void drawDetections(cv::Mat& img, const FrameResult& result);

}  // namespace deskscope
