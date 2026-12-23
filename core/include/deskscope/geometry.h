// Camera geometry: calibration, the checkerboard target, pose, and drawing
// 3D things where the camera would see them.
//
// The world is attached to the target and measured in target units. For the
// checkerboard, one unit is one square: the first inner corner is the origin,
// x runs along the rows to the right, y runs up the board, and z comes out of
// the board toward the camera. The corner below the origin is therefore
// (0, -1, 0), and anything standing on the board has positive z. Because the
// unit is the square, nothing here needs to know how large the squares really
// are. The board in the recordings was shown on a laptop screen where one
// square measured one inch, so distances there come out in inches.
//
// A pose carries points from world to camera coordinates, as OpenCV's rvec
// and tvec. With a calibration, projecting through it puts any point on or
// above the target at the pixel where the camera sees it, lens distortion
// included, which is all augmented reality needs.
//
// Invalid input throws std::invalid_argument naming the function; a file
// that cannot be read or written throws std::runtime_error.
#pragma once

#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace deskscope {

// ---------------------------------------------------------------------------
// Calibration
// ---------------------------------------------------------------------------

// A camera's own numbers. They do not depend on where the target is, so they
// are found once and reused by everything that draws on the camera's frames.
struct CameraCalibration {
  cv::Matx33d cameraMatrix = cv::Matx33d::eye();  // focal lengths and principal point, pixels
  std::vector<double> distortion;  // k1 k2 p1 p2 k3; empty means a perfect pinhole
  cv::Size imageSize;              // the calibration holds at this frame size only
  double reprojectionError = 0.0;  // RMS pixels over the views it was fitted to
  int views = 0;                   // how many views that was
};

// Reads a calibration from an OpenCV YAML or XML file with camera_matrix,
// distortion_coefficients, image_width and image_height, as saveCalibration
// writes. reprojection_error and views are read when present; anything else
// in the file, such as the pose of each calibration view, is ignored.
//
// Throws std::runtime_error if the file cannot be read or lacks the camera
// matrix or the image size.
CameraCalibration loadCalibration(const std::string& path);

// Writes the calibration in the layout loadCalibration reads. An empty
// distortion vector is written as five zeros. Throws std::runtime_error if
// the file cannot be written.
void saveCalibration(const std::string& path, const CameraCalibration& calibration);

// The same camera at another frame size of the same shape: a phone calibrated
// at 1280 x 720 also films at 1920 x 1080, and the camera matrix scales with
// the image. The distortion coefficients act on normalised coordinates and do
// not change. A different shape (4:3 against 16:9) is a different crop of the
// sensor, which no scaling can fix, so that throws std::invalid_argument.
CameraCalibration scaleCalibration(const CameraCalibration& calibration, cv::Size frameSize);

// Horizontal and vertical field of view in degrees. The focal length alone
// hides how much the camera sees: the same camera zoomed in has a longer
// focal length and a narrower view.
cv::Vec2d fieldOfView(const CameraCalibration& calibration);

// ---------------------------------------------------------------------------
// Pose and projection
// ---------------------------------------------------------------------------

// Where the target is relative to the camera.
struct Pose {
  cv::Vec3d rvec;  // rotation from world to camera, as a Rodrigues vector
  cv::Vec3d tvec;  // the world origin in camera coordinates
};

// The pose that best explains image points of known world points, by
// solvePnP's iterative method. For points on a plane it starts from the
// plane's homography, so no initial guess is needed.
//
// world, image: corresponding points, at least four, same count.
// Returns nothing if solvePnP fails.
std::optional<Pose> solvePose(const std::vector<cv::Point3f>& world,
                              const std::vector<cv::Point2f>& image,
                              const CameraCalibration& calibration);

// Where world points land in the image.
std::vector<cv::Point2f> projectPoints(const std::vector<cv::Point3f>& world, const Pose& pose,
                                       const CameraCalibration& calibration);

// Root-mean-square distance in pixels between image points and the
// projections of their world points. The standard measure of how well a pose
// and a calibration together explain what the camera saw.
double reprojectionError(const std::vector<cv::Point3f>& world,
                         const std::vector<cv::Point2f>& image, const Pose& pose,
                         const CameraCalibration& calibration);

// The camera's position in world coordinates, -R^T t. Easier to read than
// tvec, which is the world seen from the camera: for a board lying flat, z
// here is simply the camera's height above it.
cv::Vec3d cameraPosition(const Pose& pose);

// ---------------------------------------------------------------------------
// The checkerboard
// ---------------------------------------------------------------------------

// A checkerboard by its inner corners: where two black squares meet two
// white ones. The board in the recordings has 10 x 7 squares, so 9 x 6 inner
// corners. Getting these the wrong way round is the most common mistake with
// a checkerboard, so the size lives in one place.
struct BoardSpec {
  cv::Size innerCorners{9, 6};  // across, down
  double squareSize = 1.0;      // world units per square
};

// The world position of every inner corner, in the order findBoardCorners
// returns them: row by row from the origin, (0, 0, 0), (1, 0, 0) ... then
// (0, -1, 0) and so on down, times the square size.
std::vector<cv::Point3f> boardPoints(const BoardSpec& board);

// The four outer corners of the squares, one square beyond the outermost
// inner corners, in order top-left, top-right, bottom-right, bottom-left.
std::vector<cv::Point3f> boardOutline(const BoardSpec& board);

// Finds the checkerboard and returns its inner corners to sub-pixel accuracy,
// in OpenCV's order: row by row, left to right, from the corner that appears
// first. A board with an odd number of squares one way and an even number the
// other looks different turned half round, so that corner is always the same
// physical corner.
//
// image: 8UC1 or 8UC3.
// Returns nothing if the board is not found.
std::optional<std::vector<cv::Point2f>> findBoardCorners(const cv::Mat& image,
                                                         cv::Size innerCorners);

// What calibrating from views of a board gives.
struct BoardCalibration {
  CameraCalibration camera;
  std::vector<Pose> poses;         // the board's pose in each view, in order
  std::vector<double> viewErrors;  // each view's RMS reprojection error, pixels
};

// Calibrates a camera from the corners of the board in several views, with
// square pixels and five distortion coefficients (k1 k2 p1 p2 k3).
//
// Square pixels hold on every phone and webcam sensor, and fixing the aspect
// ratio removes a parameter that views of a flat board pin down poorly.
//
// views:     corners from findBoardCorners, at least three views.
// imageSize: the size of the frames they came from.
BoardCalibration calibrateFromBoards(const std::vector<std::vector<cv::Point2f>>& views,
                                     const BoardSpec& board, cv::Size imageSize);

// ---------------------------------------------------------------------------
// The target image on screen
// ---------------------------------------------------------------------------

// A rectangle on the target's plane, z = 0, in world units, y up.
struct PlaneRect {
  double left = 0.0, top = 0.0, right = 0.0, bottom = 0.0;  // top > bottom

  // Top-left, top-right, bottom-right, bottom-left, as 3D points.
  std::vector<cv::Point3f> corners() const;
};

// The checkerboard image shown full screen in the recordings: 1830 x 1330
// pixels, squares of 166.25 pixels, the first inner corner at pixel (184, 184).
cv::Size boardImageSize();

// The whole of that image, white margin included, in board units. A picture
// laid out on a canvas of boardImageSize() and shown on the same screen in
// the same viewer (the painting target) covers exactly this rectangle, so it
// shares the checkerboard's world coordinates and the same virtual scene
// stands on either.
PlaneRect boardImageSheet();

// ---------------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------------

// Arrows along the world x (red), y (green) and z (blue) axes from the
// origin, each `length` world units long, labelled at the tips. Nothing is
// drawn if any of them would be behind the camera.
//
// img: 8UC3, drawn on in place.
void drawAxes(cv::Mat& img, const Pose& pose, const CameraCalibration& calibration,
              double length);

// The twelve edges of an axis-aligned box between two opposite corners, in
// world units. Edges with an end behind the camera are skipped.
void drawWireBox(cv::Mat& img, const Pose& pose, const CameraCalibration& calibration,
                 const cv::Point3d& low, const cv::Point3d& high, const cv::Scalar& colour,
                 int thickness = 2);

// A closed outline through world points, such as boardOutline or a marker's
// corners.
void drawOutline(cv::Mat& img, const Pose& pose, const CameraCalibration& calibration,
                 const std::vector<cv::Point3f>& corners, const cv::Scalar& colour,
                 int thickness = 2);

}  // namespace deskscope
