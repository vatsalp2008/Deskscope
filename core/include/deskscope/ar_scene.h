// The virtual scene drawn on a target: a small countryside with a windmill
// whose sails turn, a house, three trees, and a hot-air balloon that drifts
// above the board. Drawn without any 3D graphics library.
//
// Everything is made of flat polygons in world coordinates (board squares, z
// up out of the board) and drawn one of two ways:
//
//   wireframe  every edge projected and drawn; hidden edges show too.
//   solid      the faces filled, farthest first so nearer ones paint over
//              them (the painter's algorithm); faces turned away from the
//              camera skipped; each face shaded by how squarely it faces a
//              fixed light; and shadows from the same light cast onto the
//              board.
//
// projectPoints does the projection, lens distortion included, and OpenCV's
// polygon filling does the rest. The painter's algorithm sorts whole faces by
// the distance of their centres, not pixels, so a large face next to a small
// one can occasionally be drawn in the wrong order; the scene is made of
// small, separate parts, which keeps that rare.
#pragma once

#include <vector>

#include <opencv2/core.hpp>

#include "deskscope/geometry.h"

namespace deskscope {

// A flat polygon of a mesh.
struct MeshFace {
  std::vector<int> v;      // vertex indices, anticlockwise seen from outside
  cv::Scalar colour;       // BGR
  bool twoSided = false;   // thin parts, such as sails, seen from both sides
  int onFace = -1;         // the face this one is painted on (a door on a wall), or -1
  int part = 0;            // which solid part it belongs to; each casts its own shadow
};

// A line drawn in the scene, such as a sail's wooden arm.
struct MeshSegment {
  int a = 0, b = 0;        // vertex indices
  cv::Scalar colour;
  int thickness = 1;
  int onFace = -1;         // the face it is drawn on, or -1
};

// Polygons and lines in world coordinates.
class Mesh {
 public:
  std::vector<cv::Vec3d> vertices;
  std::vector<MeshFace> faces;
  std::vector<MeshSegment> segments;

  // Starts a new solid part; faces added after this share its shadow.
  void newPart() { part_++; }

  // Adds a polygon, corners anticlockwise seen from outside. Returns its index.
  int face(const std::vector<cv::Vec3d>& corners, const cv::Scalar& colour,
           bool twoSided = false);

  // Paints a rectangle on a four-sided face, such as a door on a wall. u runs
  // from the face's first corner to its second, v from the first to its
  // fourth, both 0 to 1. Returns the new face's index.
  int decal(int onFace, double u0, double v0, double u1, double v1, const cv::Scalar& colour);

  void segment(const cv::Vec3d& a, const cv::Vec3d& b, const cv::Scalar& colour, int thickness,
               int onFace = -1);

  // The point at (u, v) on a four-sided face, as in decal.
  cv::Vec3d facePoint(int face, double u, double v) const;

 private:
  int part_ = 0;
};

// The whole scene at a given time, laid out on a 9 x 6 board in squares.
// seconds drives the animation: the sails turn and the balloon drifts. On a
// recording it is the frame number over the frame rate, so a replay looks the
// same every time.
Mesh buildScene(double seconds);

// One piece of the scene on its own, centred on the origin and sized for a
// marker one unit across: 0 the windmill, 1 the house, 2 a tree, 3 the
// balloon, which floats above its marker. Other numbers wrap round.
Mesh buildPiece(int piece, double seconds);

enum class RenderStyle { Solid, Wireframe };

// Draws the mesh into img as the camera sees it from pose.
//
// img:          8UC3, drawn on in place. Faces with a corner behind the
//               camera are skipped rather than drawn wrapped round.
// inverseDepth: optional. When given, the scene's depth is drawn into it as
//               well, in the same order, so each pixel ends up holding 1/Z
//               of the surface visible there (Z in world units along the
//               camera's axis): what occlusion compares with the real scene.
//               Inverse depth because it is what the depth network returns,
//               and because 0 then means nothing drawn. It must be CV_32FC1
//               the size of img, or empty, when it is allocated and zeroed;
//               pixels nothing is drawn on keep their value. Shadows are not
//               written: they lie on the target. Each face's outline is
//               filled as well as its inside, so the layer also covers the
//               anti-aliased rim the picture has around every face.
void drawMesh(cv::Mat& img, const Mesh& mesh, const Pose& pose,
              const CameraCalibration& calibration, RenderStyle style = RenderStyle::Solid,
              cv::Mat* inverseDepth = nullptr);

}  // namespace deskscope
