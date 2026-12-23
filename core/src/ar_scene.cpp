// The virtual scene: building it, and drawing it as lines or as shaded,
// shadowed solids. What it is and how it is drawn is described in ar_scene.h.

#include "deskscope/ar_scene.h"

#include <algorithm>
#include <cmath>
#include <map>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include "checks.h"
#include "geometry_detail.h"

namespace deskscope {

namespace {

// ---------------------------------------------------------------------------
// Layout, in squares of a 9 x 6 board
// ---------------------------------------------------------------------------

const cv::Vec3d kMill(2.6, -2.5, 0.0);   // centre of the windmill's base
const cv::Vec3d kHouse(6.9, -1.1, 0.0);  // centre of the house's footprint
const double kTrees[3][3] = {{0.0, -4.8, 1.0}, {8.4, -4.9, 0.85}, {8.6, 0.4, 0.9}};  // x, y, size

// Light from the front right and above, as a unit vector toward the light.
// Faces turned to it are brighter, and shadows fall to the back left.
const cv::Vec3d kLight = cv::normalize(cv::Vec3d(0.45, -0.55, 1.0));

// Colours, BGR.
const cv::Scalar kTowerWall(175, 210, 230), kCap(45, 55, 140), kDoor(40, 60, 95),
    kWindow(120, 90, 50), kWood(40, 60, 90), kSail(215, 228, 235), kHouseWall(160, 215, 240),
    kRoof(45, 85, 185), kChimney(60, 70, 120), kTrunk(35, 65, 100), kLeafDark(50, 135, 60),
    kLeafLight(60, 165, 75), kStripeA(50, 50, 210), kStripeB(60, 200, 240), kBasket(40, 80, 130);

cv::Vec3d V(double x, double y, double z) { return {x, y, z}; }

// ---------------------------------------------------------------------------
// Building blocks
// ---------------------------------------------------------------------------

// A box from lo to hi with no bottom, which would sit on the board. Faces in
// order front (-y), right (+x), back (+y), left (-x), top. Returns the front
// face's index.
int addBox(Mesh& m, const cv::Vec3d& lo, const cv::Vec3d& hi, const cv::Scalar& colour) {
  m.newPart();
  const double x0 = lo[0], y0 = lo[1], z0 = lo[2], x1 = hi[0], y1 = hi[1], z1 = hi[2];
  const int front =
      m.face({V(x0, y0, z0), V(x1, y0, z0), V(x1, y0, z1), V(x0, y0, z1)}, colour);
  m.face({V(x1, y0, z0), V(x1, y1, z0), V(x1, y1, z1), V(x1, y0, z1)}, colour);
  m.face({V(x1, y1, z0), V(x0, y1, z0), V(x0, y1, z1), V(x1, y1, z1)}, colour);
  m.face({V(x0, y1, z0), V(x0, y0, z0), V(x0, y0, z1), V(x0, y1, z1)}, colour);
  m.face({V(x0, y0, z1), V(x1, y0, z1), V(x1, y1, z1), V(x0, y1, z1)}, colour);
  return front;
}

// An upright tower narrowing from radius r0 at height z0 to r1 at z1, with
// `sides` flat sides; r1 = 0 gives a pointed roof. The corners start at angle
// turnDeg, so side k faces the direction turnDeg + (k + 0.5) * 360 / sides.
// Returns the index of side 0.
int addPrism(Mesh& m, double cx, double cy, double z0, double z1, double r0, double r1, int sides,
             double turnDeg, const cv::Scalar& colour) {
  m.newPart();
  std::vector<cv::Vec3d> lo(sides), hi(sides);
  for (int k = 0; k < sides; k++) {
    const double a = (turnDeg + 360.0 * k / sides) * CV_PI / 180.0;
    lo[k] = V(cx + r0 * std::cos(a), cy + r0 * std::sin(a), z0);
    hi[k] = V(cx + r1 * std::cos(a), cy + r1 * std::sin(a), z1);
  }
  const int first = static_cast<int>(m.faces.size());
  for (int k = 0; k < sides; k++) {
    const int n = (k + 1) % sides;
    if (r1 > 0.0) {
      m.face({lo[k], lo[n], hi[n], hi[k]}, colour);
    } else {
      m.face({lo[k], lo[n], hi[k]}, colour);
    }
  }
  return first;
}

// ---------------------------------------------------------------------------
// The scene
// ---------------------------------------------------------------------------

void addWindmill(Mesh& m, double seconds) {
  const double cx = kMill[0], cy = kMill[1];

  // Eight-sided tower. With the corners turned 22.5 degrees, side 5 faces
  // straight down the board, toward a viewer at its near edge.
  const int tower = addPrism(m, cx, cy, 0.0, 4.0, 1.25, 0.8, 8, 22.5, kTowerWall);
  const int front = tower + 5;
  m.decal(front, 0.33, 0.0, 0.67, 0.33, kDoor);
  m.decal(front, 0.38, 0.55, 0.62, 0.68, kWindow);
  for (int side : {1, 3, 7}) m.decal(tower + side, 0.38, 0.45, 0.62, 0.58, kWindow);
  addPrism(m, cx, cy, 4.0, 5.3, 1.0, 0.0, 8, 22.5, kCap);

  // Axle and hub, sticking out of the cap toward the viewer.
  const double hz = 4.5;
  addBox(m, V(cx - 0.09, cy - 1.2, hz - 0.09), V(cx + 0.09, cy - 0.4, hz + 0.09), kWood);
  addBox(m, V(cx - 0.18, cy - 1.45, hz - 0.18), V(cx + 0.18, cy - 1.1, hz + 0.18), kWood);

  // Four sails turning anticlockwise seen from the front, about one turn
  // every six seconds. Each is a wooden arm with a cloth beside it.
  const cv::Vec3d hub(cx, cy - 1.5, hz);
  const double r0 = 0.45, r1 = 2.85, w0 = 0.06, w1 = 0.62;
  for (int i = 0; i < 4; i++) {
    const double a = 1.05 * seconds + i * CV_PI / 2.0 + 0.3;
    const cv::Vec3d along(std::cos(a), 0.0, std::sin(a));
    const cv::Vec3d across(std::sin(a), 0.0, -std::cos(a));  // the trailing side
    m.newPart();
    const int sail = m.face({hub + along * r0 + across * w0, hub + along * r1 + across * w0,
                             hub + along * r1 + across * w1, hub + along * r0 + across * w1},
                            kSail, true);
    for (int k = 1; k <= 4; k++) {
      const double r = r0 + k * (r1 - r0) / 5.0;
      m.segment(hub + along * r + across * w0, hub + along * r + across * w1, kWood, 1, sail);
    }
    m.segment(hub + along * r0 + across * 0.34, hub + along * r1 + across * 0.34, kWood, 1, sail);
    m.segment(hub, hub + along * (r1 + 0.1), kWood, 3);
  }
}

void addHouse(Mesh& m) {
  const double x0 = kHouse[0] - 1.0, x1 = kHouse[0] + 1.0;
  const double y0 = kHouse[1] - 0.8, y1 = kHouse[1] + 0.8, ym = kHouse[1];
  const double h = 1.3;

  const int front = addBox(m, V(x0, y0, 0.0), V(x1, y1, h), kHouseWall);
  m.decal(front, 0.42, 0.0, 0.58, 0.62, kDoor);
  m.decal(front, 0.12, 0.38, 0.30, 0.72, kWindow);
  m.decal(front, 0.70, 0.38, 0.88, 0.72, kWindow);
  m.decal(front + 1, 0.35, 0.40, 0.65, 0.72, kWindow);
  m.decal(front + 3, 0.35, 0.40, 0.65, 0.72, kWindow);

  // Pitched roof, the ridge along x, overhanging the walls a little.
  m.newPart();
  const double ridge = 2.1, eave = 1.22, o = 0.15;
  m.face({V(x0, y1, h), V(x0, y0, h), V(x0, ym, ridge - 0.05)}, kHouseWall);
  m.face({V(x1, y0, h), V(x1, y1, h), V(x1, ym, ridge - 0.05)}, kHouseWall);
  m.face({V(x0 - o, y0 - o, eave), V(x1 + o, y0 - o, eave), V(x1 + o, ym, ridge),
          V(x0 - o, ym, ridge)},
         kRoof, true);
  m.face({V(x1 + o, y1 + o, eave), V(x0 - o, y1 + o, eave), V(x0 - o, ym, ridge),
          V(x1 + o, ym, ridge)},
         kRoof, true);
  addBox(m, V(kHouse[0] + 0.4, ym + 0.25, 1.5), V(kHouse[0] + 0.65, ym + 0.5, 2.4), kChimney);
}

void addTree(Mesh& m, double x, double y, double s) {
  addBox(m, V(x - 0.12 * s, y - 0.12 * s, 0.0), V(x + 0.12 * s, y + 0.12 * s, 0.55 * s), kTrunk);
  addPrism(m, x, y, 0.40 * s, 1.6 * s, 0.75 * s, 0.0, 7, 10.0, kLeafDark);
  addPrism(m, x, y, 1.05 * s, 2.2 * s, 0.55 * s, 0.0, 7, 35.0, kLeafLight);
}

// The balloon's resting position; it drifts about this.
const cv::Vec3d kBalloon(6.8, -4.2, 6.0);

// A striped balloon with a basket, floating well above the board and drifting
// slowly up, down and sideways.
void addBalloon(Mesh& m, double seconds) {
  const cv::Vec3d c =
      kBalloon + V(0.4 * std::sin(0.37 * seconds), 0.0, 0.4 * std::sin(0.9 * seconds));
  const double radius = 0.95;
  const int slices = 16, stacks = 6;
  const double lat0 = -55.0 * CV_PI / 180.0, lat1 = CV_PI / 2.0;

  // A point on the envelope; the lower half is stretched into a teardrop.
  auto at = [&](int i, int j) {
    const double lon = 2.0 * CV_PI * i / slices;
    const double lat = lat0 + (lat1 - lat0) * j / stacks;
    const double z = radius * std::sin(lat) * (lat < 0.0 ? 1.5 : 1.0);
    return c + V(radius * std::cos(lat) * std::cos(lon), radius * std::cos(lat) * std::sin(lon), z);
  };

  m.newPart();
  for (int j = 0; j < stacks; j++) {
    for (int i = 0; i < slices; i++) {
      m.face({at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)}, i % 2 ? kStripeA : kStripeB);
    }
  }
  // The opening at the bottom, seen from underneath.
  std::vector<cv::Vec3d> mouth;
  for (int i = slices - 1; i >= 0; i--) mouth.push_back(at(i, 0));
  m.face(mouth, cv::Scalar(30, 30, 90));

  addBox(m, c + V(-0.2, -0.2, -2.0), c + V(0.2, 0.2, -1.65), kBasket);
  for (int k = 0; k < 4; k++) {
    const double a = (45.0 + 90.0 * k) * CV_PI / 180.0;
    const cv::Vec3d corner =
        c + V(0.2 * std::sqrt(2.0) * std::cos(a), 0.2 * std::sqrt(2.0) * std::sin(a), -1.65);
    m.segment(corner, at(2 + 4 * k, 0), cv::Scalar(40, 50, 60), 1);
  }
}

// ---------------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------------

// Sub-pixel drawing: OpenCV's polygon functions take fixed-point corners with
// this many fractional bits, which keeps slow motion smooth instead of
// stepping a whole pixel at a time.
constexpr int kShift = 4;

bool toFixed(const cv::Point2d& p, cv::Point& q) {
  if (std::fabs(p.x) > 1e5 || std::fabs(p.y) > 1e5) return false;
  q = cv::Point(cvRound(p.x * (1 << kShift)), cvRound(p.y * (1 << kShift)));
  return true;
}

// Fills a polygon of the depth layer with the inverse depth of the plane it
// lies on, pixel by pixel. pts are fixed-point corners, as drawn; abc is the
// plane's 1/Z = a x + b y + c. The polygon's outline is filled too, two
// pixels wide, so the layer covers the anti-aliased rim the colour drawing
// leaves around every face.
void fillInverseDepth(cv::Mat& layer, const std::vector<cv::Point>& pts, const cv::Vec3d& abc) {
  constexpr double kOne = 1 << kShift;
  std::vector<cv::Point> whole;
  whole.reserve(pts.size());
  for (const cv::Point& p : pts) whole.emplace_back(cvFloor(p.x / kOne), cvFloor(p.y / kOne));
  const cv::Rect box = (cv::boundingRect(whole) + cv::Size(5, 5) - cv::Point(2, 2)) &
                       cv::Rect(0, 0, layer.cols, layer.rows);
  if (box.area() <= 0) return;

  std::vector<cv::Point> local;
  local.reserve(pts.size());
  for (const cv::Point& p : pts) {
    local.emplace_back(p.x - (box.x << kShift), p.y - (box.y << kShift));
  }
  const std::vector<std::vector<cv::Point>> poly{local};
  cv::Mat inside = cv::Mat::zeros(box.size(), CV_8U);
  cv::fillPoly(inside, poly, cv::Scalar(255), cv::LINE_8, kShift);
  cv::polylines(inside, poly, true, cv::Scalar(255), 2, cv::LINE_8, kShift);

  for (int y = 0; y < box.height; y++) {
    const uchar* in = inside.ptr<uchar>(y);
    float* out = layer.ptr<float>(box.y + y) + box.x;
    const double row = abc[1] * (box.y + y) + abc[2];
    for (int x = 0; x < box.width; x++) {
      if (in[x]) out[x] = static_cast<float>(std::max(0.0, abc[0] * (box.x + x) + row));
    }
  }
}

// Newell's method: a polygon's normal, robust when corners repeat (a pointed
// roof's triangles share the apex).
cv::Vec3d faceNormal(const Mesh& m, const MeshFace& f) {
  cv::Vec3d n(0, 0, 0);
  for (std::size_t i = 0; i < f.v.size(); i++) {
    const cv::Vec3d& a = m.vertices[f.v[i]];
    const cv::Vec3d& b = m.vertices[f.v[(i + 1) % f.v.size()]];
    n[0] += (a[1] - b[1]) * (a[2] + b[2]);
    n[1] += (a[2] - b[2]) * (a[0] + b[0]);
    n[2] += (a[0] - b[0]) * (a[1] + b[1]);
  }
  const double len = cv::norm(n);
  return len > 0.0 ? n / len : n;
}

cv::Vec3d faceCentre(const Mesh& m, const MeshFace& f) {
  cv::Vec3d c(0, 0, 0);
  for (int i : f.v) c += m.vertices[i];
  return c / static_cast<double>(f.v.size());
}

// Shadows on the board. Every point of a part is slid along the light
// direction down to z = 0; the outline of those points in the image is the
// part's shadow. The shadows are gathered in one mask first, so that where
// two overlap the ground is not darkened twice, and the mask is blurred so
// the edges are soft.
void castShadows(cv::Mat& img, const Mesh& mesh, const Pose& pose,
                 const CameraCalibration& calibration, const cv::Matx33d& r) {
  std::map<int, std::vector<cv::Vec3d>> parts;
  for (const MeshFace& f : mesh.faces) {
    if (f.onFace >= 0) continue;
    for (int i : f.v) {
      const cv::Vec3d& p = mesh.vertices[i];
      parts[f.part].push_back(p - kLight * (p[2] / kLight[2]));
    }
  }

  cv::Mat mask = cv::Mat::zeros(img.size(), CV_8U);
  cv::Rect box;
  for (const auto& [part, points] : parts) {
    (void)part;
    bool inFront = true;
    for (const cv::Vec3d& p : points) {
      if (detail::cameraDepth(r, pose.tvec, cv::Point3d(p)) < detail::kNearPlane) inFront = false;
    }
    if (!inFront) continue;
    std::vector<cv::Point2d> q;
    cv::projectPoints(points, pose.rvec, pose.tvec, calibration.cameraMatrix,
                      calibration.distortion, q);
    std::vector<cv::Point2f> qf(q.begin(), q.end()), hull;
    cv::convexHull(qf, hull);
    std::vector<cv::Point> fixed;
    for (const cv::Point2f& h : hull) {
      cv::Point p;
      if (toFixed(h, p)) fixed.push_back(p);
    }
    if (fixed.size() < 3) continue;
    cv::fillConvexPoly(mask, fixed, cv::Scalar(255), cv::LINE_AA, kShift);
    box |= cv::boundingRect(hull);
  }
  box = (box + cv::Size(24, 24) - cv::Point(12, 12)) & cv::Rect(0, 0, img.cols, img.rows);
  if (box.area() <= 0) return;

  cv::Mat m = mask(box);
  cv::GaussianBlur(m, m, cv::Size(0, 0), 2.5);
  for (int y = 0; y < box.height; y++) {
    const uchar* a = m.ptr<uchar>(y);
    cv::Vec3b* p = img.ptr<cv::Vec3b>(box.y + y) + box.x;
    for (int x = 0; x < box.width; x++) {
      if (a[x] == 0) continue;
      const int keep = 255 - (115 * a[x]) / 255;  // up to 45% darker
      for (int c = 0; c < 3; c++) p[x][c] = static_cast<uchar>(p[x][c] * keep / 255);
    }
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Mesh
// ---------------------------------------------------------------------------

int Mesh::face(const std::vector<cv::Vec3d>& corners, const cv::Scalar& colour, bool twoSided) {
  MeshFace f;
  for (const cv::Vec3d& c : corners) {
    f.v.push_back(static_cast<int>(vertices.size()));
    vertices.push_back(c);
  }
  f.colour = colour;
  f.twoSided = twoSided;
  f.part = part_;
  faces.push_back(f);
  return static_cast<int>(faces.size()) - 1;
}

cv::Vec3d Mesh::facePoint(int fi, double u, double v) const {
  const MeshFace& f = faces.at(static_cast<std::size_t>(fi));
  const cv::Vec3d &a = vertices[f.v[0]], &b = vertices[f.v[1]];
  const cv::Vec3d &c = vertices[f.v[2]], &d = vertices[f.v[3]];
  return (1 - u) * (1 - v) * a + u * (1 - v) * b + u * v * c + (1 - u) * v * d;
}

int Mesh::decal(int onFace, double u0, double v0, double u1, double v1, const cv::Scalar& colour) {
  const int i = face({facePoint(onFace, u0, v0), facePoint(onFace, u1, v0),
                      facePoint(onFace, u1, v1), facePoint(onFace, u0, v1)},
                     colour, faces[onFace].twoSided);
  faces[i].onFace = onFace;
  faces[i].part = faces[onFace].part;
  return i;
}

void Mesh::segment(const cv::Vec3d& a, const cv::Vec3d& b, const cv::Scalar& colour,
                   int thickness, int onFace) {
  MeshSegment s;
  s.a = static_cast<int>(vertices.size());
  vertices.push_back(a);
  s.b = static_cast<int>(vertices.size());
  vertices.push_back(b);
  s.colour = colour;
  s.thickness = thickness;
  s.onFace = onFace;
  segments.push_back(s);
}

// ---------------------------------------------------------------------------
// The scene
// ---------------------------------------------------------------------------

Mesh buildScene(double seconds) {
  Mesh m;
  addWindmill(m, seconds);
  addHouse(m);
  for (const auto& t : kTrees) addTree(m, t[0], t[1], t[2]);
  addBalloon(m, seconds);
  return m;
}

Mesh buildPiece(int piece, double seconds) {
  Mesh m;
  cv::Vec3d centre;
  double scale = 1.0;
  switch (((piece % 4) + 4) % 4) {
    case 0:
      addWindmill(m, seconds);
      centre = kMill;
      scale = 0.25;
      break;
    case 1:
      addHouse(m);
      centre = kHouse;
      scale = 0.42;
      break;
    case 2:
      addTree(m, 0.0, 0.0, 1.6);
      centre = V(0.0, 0.0, 0.0);
      scale = 0.3;
      break;
    default:
      addBalloon(m, seconds);
      centre = V(kBalloon[0], kBalloon[1], 0.0);
      scale = 0.3;
      break;
  }
  for (cv::Vec3d& v : m.vertices) v = (v - centre) * scale;
  return m;
}

// ---------------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------------

void drawMesh(cv::Mat& img, const Mesh& mesh, const Pose& pose,
              const CameraCalibration& calibration, RenderStyle style, cv::Mat* inverseDepth) {
  detail::requireType(img, CV_8UC3, "drawMesh");
  detail::requireCalibration(calibration, "drawMesh");
  if (inverseDepth) {
    if (inverseDepth->empty()) *inverseDepth = cv::Mat::zeros(img.size(), CV_32FC1);
    detail::require(inverseDepth->type() == CV_32FC1 && inverseDepth->size() == img.size(),
                    "drawMesh", "inverseDepth must be empty or CV_32FC1 the size of the image");
  }
  if (mesh.vertices.empty()) return;

  cv::Matx33d r;
  cv::Rodrigues(pose.rvec, r);
  const cv::Vec3d eye = cameraPosition(pose);
  const cv::Vec3d t(pose.tvec);

  // 1/Z of a point, for lines in the depth layer, which take one value along
  // their length: they are short and thin.
  auto inverseDepthAt = [&](const cv::Vec3d& p) {
    const double z = detail::cameraDepth(r, t, cv::Point3d(p));
    return z > 0.0 ? 1.0 / z : 0.0;
  };
  // A face's plane in camera coordinates, as 1/Z = a x + b y + c.
  auto facePlane = [&](const MeshFace& f, const cv::Vec3d& worldNormal, cv::Vec3d& abc) {
    return detail::planeInverseDepthCoefficients(calibration.cameraMatrix, r * worldNormal,
                                                 r * mesh.vertices[f.v[0]] + t, abc);
  };

  std::vector<cv::Point2d> px;
  cv::projectPoints(mesh.vertices, pose.rvec, pose.tvec, calibration.cameraMatrix,
                    calibration.distortion, px);
  std::vector<double> depth(mesh.vertices.size());
  for (std::size_t i = 0; i < mesh.vertices.size(); i++) {
    depth[i] = detail::cameraDepth(r, pose.tvec, cv::Point3d(mesh.vertices[i]));
  }

  // A polygon in fixed-point image coordinates, or false if any corner is
  // behind the camera or absurdly far outside the image.
  auto polygon = [&](const std::vector<int>& idx, std::vector<cv::Point>& out) {
    out.clear();
    for (int i : idx) {
      cv::Point q;
      if (depth[i] < detail::kNearPlane || !toFixed(px[i], q)) return false;
      out.push_back(q);
    }
    return true;
  };

  // A line in the depth layer, a pixel wider than its anti-aliased drawing.
  auto lineDepth = [&](cv::Point a, cv::Point b, const cv::Vec3d& at, int thickness) {
    if (!inverseDepth) return;
    cv::line(*inverseDepth, a, b, cv::Scalar(inverseDepthAt(at)), thickness + 1, cv::LINE_8,
             kShift);
  };

  std::vector<cv::Point> pts;
  if (style == RenderStyle::Wireframe) {
    for (const MeshFace& f : mesh.faces) {
      if (polygon(f.v, pts)) {
        const std::vector<std::vector<cv::Point>> poly{pts};
        cv::polylines(img, poly, true, f.colour, 1, cv::LINE_AA, kShift);
        if (inverseDepth) {
          cv::polylines(*inverseDepth, poly, true,
                        cv::Scalar(inverseDepthAt(faceCentre(mesh, f))), 2, cv::LINE_8, kShift);
        }
      }
    }
    for (const MeshSegment& s : mesh.segments) {
      if (polygon({s.a, s.b}, pts)) {
        cv::line(img, pts[0], pts[1], s.colour, s.thickness, cv::LINE_AA, kShift);
        lineDepth(pts[0], pts[1], 0.5 * (mesh.vertices[s.a] + mesh.vertices[s.b]), s.thickness);
      }
    }
    return;
  }

  castShadows(img, mesh, pose, calibration, r);

  // Painter's algorithm. Everything goes in one list with its distance from
  // the camera and is drawn farthest first. Anything painted on a face, a
  // door or the lattice on a sail, takes its face's distance less a hair, so
  // it always lands on top of that face and is hidden whenever the face is.
  struct Item {
    double dist;
    int face;
    int segment;
  };
  std::vector<Item> items;
  std::vector<double> dist(mesh.faces.size(), 0.0);
  std::vector<char> seen(mesh.faces.size(), 0);
  std::vector<cv::Vec3d> normal(mesh.faces.size());
  for (std::size_t i = 0; i < mesh.faces.size(); i++) {
    const MeshFace& f = mesh.faces[i];
    const cv::Vec3d centre = faceCentre(mesh, f);
    normal[i] = faceNormal(mesh, f);
    const bool facing = normal[i].dot(eye - centre) > 0.0;
    if (!facing) normal[i] = -normal[i];  // for a two-sided face, light the side in view
    if (f.onFace >= 0) {
      seen[i] = seen[f.onFace];
      dist[i] = dist[f.onFace] - 1e-4;
    } else {
      seen[i] = facing || f.twoSided;
      dist[i] = cv::norm(eye - centre);
    }
    if (seen[i]) items.push_back({dist[i], static_cast<int>(i), -1});
  }
  for (std::size_t i = 0; i < mesh.segments.size(); i++) {
    const MeshSegment& s = mesh.segments[i];
    if (s.onFace >= 0) {
      if (seen[s.onFace]) items.push_back({dist[s.onFace] - 2e-4, -1, static_cast<int>(i)});
    } else {
      const cv::Vec3d mid = 0.5 * (mesh.vertices[s.a] + mesh.vertices[s.b]);
      items.push_back({cv::norm(eye - mid), -1, static_cast<int>(i)});
    }
  }
  std::stable_sort(items.begin(), items.end(),
                   [](const Item& a, const Item& b) { return a.dist > b.dist; });

  for (const Item& it : items) {
    if (it.face >= 0) {
      const MeshFace& f = mesh.faces[it.face];
      if (!polygon(f.v, pts)) continue;
      const double bright = 0.5 + 0.5 * std::max(0.0, normal[it.face].dot(kLight));
      const cv::Scalar fill = f.colour * bright, edge = f.colour * (bright * 0.6);
      const std::vector<std::vector<cv::Point>> poly{pts};
      cv::fillPoly(img, poly, fill, cv::LINE_AA, kShift);
      cv::polylines(img, poly, true, edge, 1, cv::LINE_AA, kShift);
      cv::Vec3d abc;
      if (inverseDepth && facePlane(f, normal[it.face], abc)) {
        fillInverseDepth(*inverseDepth, pts, abc);
      }
    } else {
      const MeshSegment& s = mesh.segments[it.segment];
      if (polygon({s.a, s.b}, pts)) {
        cv::line(img, pts[0], pts[1], s.colour, s.thickness, cv::LINE_AA, kShift);
        lineDepth(pts[0], pts[1], 0.5 * (mesh.vertices[s.a] + mesh.vertices[s.b]), s.thickness);
      }
    }
  }
}

}  // namespace deskscope
