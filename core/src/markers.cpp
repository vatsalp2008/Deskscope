// ArUco markers. Which OpenCV API is used is decided at configure time and
// passed in as DESKSCOPE_ARUCO: 2 for objdetect (OpenCV 4.7 and later), 1 for
// the contrib aruco module (earlier versions), 0 for none. See markers.h.

#include "deskscope/markers.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include <opencv2/calib3d.hpp>

#include "checks.h"
#include "geometry_detail.h"

#if DESKSCOPE_ARUCO == 2
#include <opencv2/objdetect/aruco_detector.hpp>
#elif DESKSCOPE_ARUCO == 1
#include <opencv2/aruco.hpp>
#endif

namespace deskscope {

namespace {

#if DESKSCOPE_ARUCO == 0
[[noreturn]] void unavailable(const char* where) {
  throw std::runtime_error(std::string("deskscope::") + where +
                           ": this build has no ArUco support; it needs OpenCV 4.7 or later, "
                           "or the contrib aruco module");
}
#endif

// The image corners of every marker in view and their ids, by whichever API
// this build has.
void findMarkerCorners(const cv::Mat& image, std::vector<std::vector<cv::Point2f>>& corners,
                       std::vector<int>& ids) {
#if DESKSCOPE_ARUCO == 2
  // The corners decide the pose, so they are refined to sub-pixel accuracy.
  cv::aruco::DetectorParameters params;
  params.cornerRefinementMethod = cv::aruco::CORNER_REFINE_SUBPIX;
  const cv::aruco::ArucoDetector detector(
      cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_50), params);
  detector.detectMarkers(image, corners, ids);
#elif DESKSCOPE_ARUCO == 1
  const cv::Ptr<cv::aruco::DetectorParameters> params = cv::aruco::DetectorParameters::create();
  params->cornerRefinementMethod = cv::aruco::CORNER_REFINE_SUBPIX;
  cv::aruco::detectMarkers(image, cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_50),
                           corners, ids, params);
#else
  (void)image;
  (void)corners;
  (void)ids;
  unavailable("detectMarkers");
#endif
}

}  // namespace

bool markersAvailable() { return DESKSCOPE_ARUCO != 0; }

const char* markerBackend() {
#if DESKSCOPE_ARUCO == 2
  return "objdetect";
#elif DESKSCOPE_ARUCO == 1
  return "contrib aruco";
#else
  return "none";
#endif
}

std::vector<cv::Point3f> markerCorners() {
  return {{-0.5f, 0.5f, 0.0f}, {0.5f, 0.5f, 0.0f}, {0.5f, -0.5f, 0.0f}, {-0.5f, -0.5f, 0.0f}};
}

std::vector<MarkerDetection> detectMarkers(const cv::Mat& image,
                                           const CameraCalibration& calibration, int idCount) {
  detail::requireGreyOrBgr8(image, "detectMarkers");
  detail::requireCalibration(calibration, "detectMarkers");
  detail::require(idCount >= 1 && idCount <= 50, "detectMarkers",
                  "idCount must be 1 to 50, the size of the dictionary");

  std::vector<std::vector<cv::Point2f>> corners;
  std::vector<int> ids;
  findMarkerCorners(image, corners, ids);

  const std::vector<cv::Point3f> object = markerCorners();
  std::vector<MarkerDetection> found;
  for (std::size_t i = 0; i < ids.size(); i++) {
    if (ids[i] < 0 || ids[i] >= idCount || corners[i].size() != 4) continue;
    // IPPE_SQUARE is solvePnP's method made for exactly this: four corners of
    // a square, in this order. It is exact for noise-free corners, where the
    // general methods need an iterative fit to four points.
    cv::Vec3d rvec, tvec;
    if (!cv::solvePnP(object, corners[i], calibration.cameraMatrix, calibration.distortion, rvec,
                      tvec, false, cv::SOLVEPNP_IPPE_SQUARE)) {
      continue;
    }
    MarkerDetection m;
    m.id = ids[i];
    m.corners = corners[i];
    m.pose = Pose{rvec, tvec};
    m.error = reprojectionError(object, m.corners, m.pose, calibration);
    found.push_back(m);
  }
  std::sort(found.begin(), found.end(), [](const MarkerDetection& a, const MarkerDetection& b) {
    return cv::norm(a.pose.tvec) > cv::norm(b.pose.tvec);
  });
  return found;
}

cv::Mat markerImage(int id, int sidePixels) {
  detail::require(id >= 0 && id < 50, "markerImage", "id must be 0 to 49");
  // Six cells across (four of pattern, one of border either side), each at
  // least a pixel.
  detail::require(sidePixels >= 6, "markerImage", "sidePixels must be at least 6");
  cv::Mat img;
#if DESKSCOPE_ARUCO == 2
  cv::aruco::generateImageMarker(cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_50), id,
                                 sidePixels, img, 1);
#elif DESKSCOPE_ARUCO == 1
  cv::aruco::drawMarker(cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_50), id,
                        sidePixels, img, 1);
#else
  unavailable("markerImage");
#endif
  return img;
}

}  // namespace deskscope
