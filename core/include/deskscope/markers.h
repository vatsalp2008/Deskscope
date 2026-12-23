// ArUco markers: finding them, the pose of each, and drawing a marker to show
// or print.
//
// An ArUco marker is a black square with a grid of white cells inside that
// encodes its id, so every marker found also says which one it is. Its four
// corners are enough for a pose, so each marker in view gets its own, and
// markers can move independently of each other, each carrying its own
// virtual object.
//
// Each marker has its own world, as the checkerboard does: the origin at its
// centre, x to the right, y up and z out of it, measured in marker sides. The
// size of a marker on a screen is not known and does not need to be.
//
// The markers come from the 4 x 4 dictionary of 50: small cells read well
// from a distance and at an angle.
//
// OpenCV moved ArUco from its contrib modules into objdetect in version 4.7,
// with a different API. Deskscope uses objdetect where it has the markers
// (4.7 and later), the contrib aruco module on older versions if it is
// installed, and otherwise builds without marker support: markersAvailable()
// then returns false and the functions below throw std::runtime_error.
#pragma once

#include <vector>

#include <opencv2/core.hpp>

#include "deskscope/geometry.h"

namespace deskscope {

// Whether this build can find markers.
bool markersAvailable();

// Which implementation the build uses: "objdetect", "contrib aruco" or
// "none", for messages.
const char* markerBackend();

// One marker found in an image.
struct MarkerDetection {
  int id = -1;
  std::vector<cv::Point2f> corners;  // top-left, top-right, bottom-right, bottom-left
  Pose pose;                         // the marker's own world, in marker sides
  double error = 0.0;                // RMS reprojection of the four corners, pixels
};

// The marker's corners in its own world, in the order the detector returns
// them: (-1/2, 1/2, 0), (1/2, 1/2, 0), (1/2, -1/2, 0), (-1/2, -1/2, 0).
std::vector<cv::Point3f> markerCorners();

// Every marker in the image with an id below idCount, each with its pose,
// farthest first, so that drawing them in order lets nearer objects cover
// farther ones.
//
// Ids at or above idCount are dropped: they are almost always a patch of the
// scene that happened to decode as a marker. In the marker recording, with
// two markers in view, such a false marker turned up in two to three percent
// of the frames.
//
// image:   8UC1 or 8UC3.
// idCount: 1 to 50.
std::vector<MarkerDetection> detectMarkers(const cv::Mat& image,
                                           const CameraCalibration& calibration,
                                           int idCount = 4);

// The marker with the given id as an 8UC1 image, sidePixels square, black
// border included and no white margin. The detector needs a white margin
// around the border, so add one before showing it.
cv::Mat markerImage(int id, int sidePixels);

}  // namespace deskscope
