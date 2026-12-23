// Replays a recording offline and draws augmented reality on it: the target's
// axes and the animated scene, standing on a checkerboard, a painting or
// ArUco markers. Writes the result as a video, and optionally a few stills,
// and prints how often the target was found and how well its pose fits.
//
// Usage:
//   deskscope-ar <video> --calib <yml> --target checkerboard|markers|painting
//                [--reference img] --out <out.mp4> [--frames dir] [--stills N]
//                [--width W] [--orb] [--wireframe] [--no-hud] [--from F] [--to L]
//                [--occlusion] [--depth-model onnx] [--coreml] [--show-depth]
//
// --reference   the painting, for --target painting. It is laid out as it was
//               shown: scaled to cover a canvas the shape of the checkerboard
//               image and cropped evenly, so it shares the board's world.
// --frames      also write N stills (default 3) to this folder, spread over
//               the frames replayed, each from a frame where the target was
//               found
// --width       scale the output video to this width (the stills keep the
//               full size)
// --orb         find the painting by ORB instead of SIFT features
// --from, --to  replay only frames F to L, counted from 0; the animation
//               keeps the recording's clock, so a clip matches the full replay
// --occlusion   hide the scene behind real things in front of it, using
//               monocular depth (needs ONNX Runtime and the depth network)
// --depth-model the depth network; default
//               models/depth_anything_v2_small_fp16.onnx
// --coreml      run the depth network on Core ML; the first run converts it,
//               which takes about half a minute, and later runs reuse that
// --show-depth  put the depth map beside the picture, with what is in front
//               of the scene marked; implies --occlusion
//
// The animation runs on the recording's own clock, frame number over its
// frame rate, so a replay is identical every time.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "deskscope/ar_scene.h"
#include "deskscope/depth.h"
#include "deskscope/feature_target.h"
#include "deskscope/geometry.h"
#include "deskscope/markers.h"
#include "deskscope/occlusion.h"
#include "frame_source.h"

namespace ds = deskscope;
namespace fs = std::filesystem;

namespace {

enum class TargetKind { Checkerboard, Markers, Painting };

struct Options {
  std::string video, calib, reference, out, framesDir;
  std::string depthModel = "models/depth_anything_v2_small_fp16.onnx";
  TargetKind target = TargetKind::Checkerboard;
  bool targetGiven = false;
  int stills = 3;
  int width = 0;
  int from = 0, to = -1;  // -1: to the end
  bool orb = false;
  bool wireframe = false;
  bool hud = true;
  bool occlusion = false;
  bool coreMl = false;
  bool showDepth = false;
};

void usage() {
  std::fprintf(stderr,
               "Usage: deskscope-ar <video> --calib <yml> --target checkerboard|markers|painting\n"
               "                    [--reference img] --out <out.mp4> [--frames dir] [--stills N]\n"
               "                    [--width W] [--orb] [--wireframe] [--no-hud] [--from F] [--to L]\n"
               "                    [--occlusion] [--depth-model onnx] [--coreml] [--show-depth]\n");
}

std::optional<Options> parse(int argc, char** argv) {
  if (argc < 2) return std::nullopt;
  Options o;
  o.video = argv[1];
  for (int i = 2; i < argc; i++) {
    const std::string a = argv[i];
    const bool hasValue = i + 1 < argc;
    if (a == "--calib" && hasValue) {
      o.calib = argv[++i];
    } else if (a == "--target" && hasValue) {
      const std::string t = argv[++i];
      if (t == "checkerboard") {
        o.target = TargetKind::Checkerboard;
      } else if (t == "markers") {
        o.target = TargetKind::Markers;
      } else if (t == "painting") {
        o.target = TargetKind::Painting;
      } else {
        std::fprintf(stderr, "--target is checkerboard, markers or painting, not %s\n", t.c_str());
        return std::nullopt;
      }
      o.targetGiven = true;
    } else if (a == "--reference" && hasValue) {
      o.reference = argv[++i];
    } else if (a == "--out" && hasValue) {
      o.out = argv[++i];
    } else if (a == "--frames" && hasValue) {
      o.framesDir = argv[++i];
    } else if (a == "--stills" && hasValue) {
      o.stills = std::max(1, std::atoi(argv[++i]));
    } else if (a == "--width" && hasValue) {
      o.width = std::max(0, std::atoi(argv[++i]));
    } else if (a == "--from" && hasValue) {
      o.from = std::max(0, std::atoi(argv[++i]));
    } else if (a == "--to" && hasValue) {
      o.to = std::max(0, std::atoi(argv[++i]));
    } else if (a == "--orb") {
      o.orb = true;
    } else if (a == "--wireframe") {
      o.wireframe = true;
    } else if (a == "--no-hud") {
      o.hud = false;
    } else if (a == "--occlusion") {
      o.occlusion = true;
    } else if (a == "--depth-model" && hasValue) {
      o.depthModel = argv[++i];
    } else if (a == "--coreml") {
      o.coreMl = true;
    } else if (a == "--show-depth") {
      o.showDepth = true;
      o.occlusion = true;
    } else {
      std::fprintf(stderr, "Unknown or incomplete option %s\n", a.c_str());
      return std::nullopt;
    }
  }
  if (o.calib.empty() || o.out.empty() || !o.targetGiven) {
    std::fprintf(stderr, "--calib, --target and --out are required\n");
    return std::nullopt;
  }
  if (o.target == TargetKind::Painting && o.reference.empty()) {
    std::fprintf(stderr, "--target painting needs --reference <image of the painting>\n");
    return std::nullopt;
  }
  if (o.to >= 0 && o.to < o.from) {
    std::fprintf(stderr, "--to %d comes before --from %d\n", o.to, o.from);
    return std::nullopt;
  }
  return o;
}

const char* targetName(TargetKind t) {
  switch (t) {
    case TargetKind::Checkerboard: return "checkerboard";
    case TargetKind::Markers: return "markers";
    case TargetKind::Painting: return "painting";
  }
  return "?";
}

// H.264 where the system's video writer has it, MPEG-4 Part 2 otherwise.
std::string openWriter(cv::VideoWriter& writer, const std::string& path, double fps,
                       cv::Size size) {
  if (writer.open(path, cv::VideoWriter::fourcc('a', 'v', 'c', '1'), fps, size)) return "H.264";
  if (writer.open(path, cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps, size)) return "MPEG-4";
  throw std::runtime_error("cannot write a video to " + path);
}

// A line of white text with a dark outline, readable on any background.
void drawLabel(cv::Mat& img, const std::string& text, cv::Point at, double scale = 0.6) {
  cv::putText(img, text, at, cv::FONT_HERSHEY_SIMPLEX, scale, cv::Scalar(0, 0, 0), 4,
              cv::LINE_AA);
  cv::putText(img, text, at, cv::FONT_HERSHEY_SIMPLEX, scale, cv::Scalar(255, 255, 255), 1,
              cv::LINE_AA);
}

// What one frame gave.
struct FrameResult {
  bool found = false;
  double error = 0.0;  // RMS reprojection of the target's points, pixels
  std::string status;  // for the overlay
};

// Milliseconds since a moment on the steady clock.
double msSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
      .count();
}

std::string format(const char* fmt, double a) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), fmt, a);
  return buf;
}

// Where Core ML keeps the converted depth network between runs: the user's
// cache folder, so only the first run on a machine pays for the conversion.
std::string coreMlCacheDir() {
  if (const char* home = std::getenv("HOME")) {
    return (fs::path(home) / "Library" / "Caches" / "deskscope" / "coreml").string();
  }
  return (fs::temp_directory_path() / "deskscope-coreml").string();
}

// Image points as whole pixels, for filling an outline.
std::vector<cv::Point> toPixels(const std::vector<cv::Point2f>& points) {
  std::vector<cv::Point> out;
  for (const cv::Point2f& p : points) out.emplace_back(cvRound(p.x), cvRound(p.y));
  return out;
}

// Runs of frame numbers, as "4-12, 250-335".
std::string runs(const std::vector<int>& frames) {
  std::string out;
  for (std::size_t i = 0; i < frames.size();) {
    std::size_t j = i;
    while (j + 1 < frames.size() && frames[j + 1] == frames[j] + 1) j++;
    if (!out.empty()) out += ", ";
    out += std::to_string(frames[i]);
    if (j > i) out += "-" + std::to_string(frames[j]);
    i = j + 1;
  }
  return out;
}

// Depth, and hiding the scene behind what is in front of it. Owns the
// network and the state carried from frame to frame.
class Occluder {
 public:
  Occluder(const std::string& model, cv::Size frameSize, bool coreMl) {
    ds::OnnxOptions options;
    if (coreMl) {
      options.provider = ds::ExecutionProvider::CoreMl;
      options.coreMlCacheDir = coreMlCacheDir();
      std::printf("Depth on Core ML: the first run converts the network (about half a minute), "
                  "kept in %s\n",
                  options.coreMlCacheDir.c_str());
    }
    const auto start = std::chrono::steady_clock::now();
    depth_ = std::make_unique<ds::DepthEstimator>(model, ds::depthInputSize(frameSize), options);
    const cv::Size in = depth_->inputSize();
    std::printf("Depth: %s, %dx%d input, on %s, loaded in %.1f s\n", model.c_str(), in.width,
                in.height, ds::executionProviderName(depth_->provider()), msSince(start) / 1000.0);
  }

  // Estimates depth for the frame. Every frame goes through, found target or
  // not, so the stabiliser's history stays continuous.
  void estimate(const cv::Mat& frame) {
    const auto start = std::chrono::steady_clock::now();
    const cv::Mat raw = depth_->estimate(frame);
    depthMs_ += msSince(start);
    const auto step = std::chrono::steady_clock::now();
    // The stabiliser steadies the plane and the edges of the mask, which
    // otherwise flicker with the network's frame-to-frame noise, and follows
    // real motion such as a hand without lag.
    view_ = stabiliser_.process(raw);
    stepMs_ += msSince(step);
    frames_++;
  }

  // Composites the scene over the frame except where something real is in
  // front of it, and returns the share of the scene hidden.
  //
  // layer:     the frame with the scene drawn on it
  // outlines:  the target's outline in the image, one per marker
  // planePose: the pose of the target's plane
  // lift:      sceneLift of what was drawn
  // coverage:  where the scene was drawn, CV_8UC1
  double composite(const cv::Mat& frame, const cv::Mat& layer,
                   const std::vector<std::vector<cv::Point>>& outlines, const ds::Pose& planePose,
                   const ds::CameraCalibration& calibration, const cv::Mat& lift,
                   const cv::Mat& coverage, cv::Mat& out) {
    const auto start = std::chrono::steady_clock::now();
    const cv::Mat& inverse = stabiliser_.smoothed();
    targetMask_ = cv::Mat::zeros(frame.size(), CV_8U);
    cv::fillPoly(targetMask_, outlines, cv::Scalar(255));
    plane_ = ds::fitPlaneDepth(inverse, targetMask_,
                               ds::planeInverseDepth(frame.size(), planePose, calibration));
    // The scale wobbles from frame to frame with the network's own, and
    // cannot be measured at all while the target faces the camera squarely.
    // A running average of the measured values covers both.
    measured_ = plane_.scale > 0.0;
    if (measured_) {
      scale_ = scale_ > 0.0 ? 0.8 * scale_ + 0.2 * plane_.scale : plane_.scale;
      measuredFrames_++;
    }
    hidden_ = ds::occlusionMask(inverse, plane_, lift, scale_);
    out = ds::compositeOccluded(frame, layer, hidden_);
    stepMs_ += msSince(start);
    fitted_++;
    inlierShare_ += plane_.inlierShare;

    const int drawn = cv::countNonZero(coverage);
    if (drawn == 0) return 0.0;
    cv::Mat hiddenScene;
    cv::bitwise_and(hidden_, coverage, hiddenScene);
    return static_cast<double>(cv::countNonZero(hiddenScene)) / drawn;
  }

  // The depth map, coloured, with what is in front of the scene shaded in
  // cyan, the target's outline in yellow and the scene's in white.
  cv::Mat depthView(const std::vector<std::vector<cv::Point>>& outlines, const cv::Mat& coverage,
                    bool found, double hiddenShare) const {
    cv::Mat view;
    cv::applyColorMap(view_, view, cv::COLORMAP_INFERNO);
    if (found) {
      const cv::Vec3b cyan(255, 230, 0);
      for (int y = 0; y < view.rows; y++) {
        const uchar* h = hidden_.ptr<uchar>(y);
        cv::Vec3b* v = view.ptr<cv::Vec3b>(y);
        for (int x = 0; x < view.cols; x++) {
          if (h[x]) v[x] = 0.45 * v[x] + 0.55 * cyan;
        }
      }
      std::vector<std::vector<cv::Point>> contours;
      cv::findContours(coverage.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
      cv::drawContours(view, contours, -1, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
      cv::polylines(view, outlines, true, cv::Scalar(0, 220, 255), 2, cv::LINE_AA);
    }
    drawLabel(view, "depth, nearer is brighter", cv::Point(14, 28));
    drawLabel(view, "cyan: in front of the scene, or of the target", cv::Point(14, 52));
    drawLabel(view, "yellow: the target, white: the scene", cv::Point(14, 76));
    if (found) {
      std::string fit = "plane fits " + format("%.0f%% of the target", 100.0 * plane_.inlierShare);
      if (scale_ > 0.0) {
        fit += ", scale " + format("%.0f", scale_) + (measured_ ? "" : " (kept)");
      } else {
        fit += ", scale unknown: scene taken as flat";
      }
      drawLabel(view, fit, cv::Point(14, view.rows - 40));
      drawLabel(view, format("%.0f%% of the scene hidden", 100.0 * hiddenShare),
                cv::Point(14, view.rows - 16));
    } else {
      drawLabel(view, "no target", cv::Point(14, view.rows - 16));
    }
    return view;
  }

  // Counts time spent on occlusion outside this class: the scene's lift.
  void addTime(double ms) { stepMs_ += ms; }

  void report() const {
    if (frames_ == 0) return;
    std::printf("Depth took %.1f ms per frame on %s; stabilising, fitting the plane, masking "
                "and compositing %.1f ms\n",
                depthMs_ / frames_, ds::executionProviderName(depth_->provider()),
                stepMs_ / frames_);
    if (fitted_ > 0) {
      std::printf("  the target's plane fitted %.0f%% of its pixels on average; its scale was "
                  "measured in %d of %d frames\n",
                  100.0 * inlierShare_ / fitted_, measuredFrames_, fitted_);
    }
  }

 private:
  std::unique_ptr<ds::DepthEstimator> depth_;
  ds::DepthStabiliser stabiliser_;
  cv::Mat view_;  // the stabilised depth, 8-bit
  cv::Mat targetMask_, hidden_;
  ds::PlaneDepth plane_;
  double scale_ = 0.0;
  bool measured_ = false;
  int frames_ = 0, fitted_ = 0, measuredFrames_ = 0;
  double depthMs_ = 0.0, stepMs_ = 0.0, inlierShare_ = 0.0;
};

// The occluder, or nothing with the reason printed: occlusion is an extra,
// and the replay goes on without it.
std::unique_ptr<Occluder> makeOccluder(const Options& opt, cv::Size frameSize) {
  if (!ds::DepthEstimator::available()) {
    std::fprintf(stderr, "deskscope-ar: this build has no ONNX Runtime, so there is no depth; "
                         "continuing without occlusion\n");
    return nullptr;
  }
  try {
    return std::make_unique<Occluder>(opt.depthModel, frameSize, opt.coreMl);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "deskscope-ar: no depth (%s); continuing without occlusion\n", e.what());
    return nullptr;
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
    usage();
    return 0;
  }
  const std::optional<Options> parsed = parse(argc, argv);
  if (!parsed) {
    usage();
    return 2;
  }
  const Options& opt = *parsed;

  try {
    ds::tools::FrameSource source(opt.video);
    const double fps = source.fps();
    const int total = source.frameCount();
    cv::Mat frame;
    if (!source.read(frame)) throw std::runtime_error(opt.video + " has no frames");

    ds::CameraCalibration calibration = ds::loadCalibration(opt.calib);
    std::printf("Calibration %s: %dx%d, focal length %.1f px, error %.3f px\n",
                opt.calib.c_str(), calibration.imageSize.width, calibration.imageSize.height,
                calibration.cameraMatrix(0, 0), calibration.reprojectionError);
    if (frame.size() != calibration.imageSize) {
      calibration = ds::scaleCalibration(calibration, frame.size());
      std::printf("  scaled to the video's %dx%d: focal length %.1f px\n", frame.cols, frame.rows,
                  calibration.cameraMatrix(0, 0));
    }
    std::printf("Reading %s: %d frames of %dx%d at %.2f fps\n", opt.video.c_str(), total,
                frame.cols, frame.rows, fps);
    const int first = opt.from;
    const int last = opt.to >= 0 ? opt.to : std::max(total - 1, first);
    if (first > 0 || opt.to >= 0) std::printf("  replaying frames %d to %d\n", first, last);

    // The target.
    const ds::BoardSpec board;
    const std::vector<cv::Point3f> boardWorld = ds::boardPoints(board);
    std::unique_ptr<ds::FeatureTarget> painting;
    const ds::FeatureType featureType = opt.orb ? ds::FeatureType::Orb : ds::FeatureType::Sift;
    if (opt.target == TargetKind::Markers && !ds::markersAvailable()) {
      throw std::runtime_error("this build has no ArUco support, so --target markers is "
                               "unavailable; it needs OpenCV 4.7 or later, or the contrib "
                               "aruco module");
    }
    if (opt.target == TargetKind::Painting) {
      const cv::Mat picture = cv::imread(opt.reference, cv::IMREAD_COLOR);
      if (picture.empty()) throw std::runtime_error("cannot read " + opt.reference);
      painting = std::make_unique<ds::FeatureTarget>(
          ds::coverCanvas(picture, ds::boardImageSize()), ds::boardImageSheet(), featureType);
      std::printf("Target: painting %s, %d %s features in the reference\n",
                  opt.reference.c_str(), painting->referenceFeatures(),
                  opt.orb ? "ORB" : "SIFT");
    } else if (opt.target == TargetKind::Markers) {
      std::printf("Target: ArUco markers 0 to 3 (4x4 dictionary, %s), each with its own piece\n",
                  ds::markerBackend());
    } else {
      std::printf("Target: %dx%d checkerboard\n", board.innerCorners.width,
                  board.innerCorners.height);
    }
    const ds::RenderStyle style =
        opt.wireframe ? ds::RenderStyle::Wireframe : ds::RenderStyle::Solid;
    // The checkerboard and the painting were both shown full screen, so the
    // whole sheet is the target's plane: the most pixels to fit it to.
    const std::vector<cv::Point3f> sheet = ds::boardImageSheet().corners();

    std::unique_ptr<Occluder> occluder =
        opt.occlusion ? makeOccluder(opt, frame.size()) : nullptr;
    const bool sideBySide = opt.showDepth && occluder;

    // Output.
    if (fs::path(opt.out).has_parent_path()) {
      fs::create_directories(fs::path(opt.out).parent_path());
    }
    if (!opt.framesDir.empty()) fs::create_directories(opt.framesDir);
    const cv::Size full(frame.cols * (sideBySide ? 2 : 1), frame.rows);
    cv::Size outSize = full;
    if (opt.width > 0 && opt.width != full.width) {
      // Even dimensions: H.264 encoders refuse odd ones.
      const int h = cvRound(static_cast<double>(full.height) * opt.width / full.width);
      outSize = cv::Size(opt.width & ~1, h & ~1);
    }
    cv::VideoWriter writer;
    const std::string codec = openWriter(writer, opt.out, fps, outSize);

    // Stills: aim for frames spread evenly through the replay, each the
    // first frame at or after its mark in which the target was found.
    std::vector<int> stillMarks;
    if (!opt.framesDir.empty()) {
      const int span = last - first + 1;
      for (int k = 0; k < opt.stills; k++) {
        stillMarks.push_back(first + static_cast<int>((k + 0.5) * span / opt.stills));
      }
    }
    std::size_t nextStill = 0;
    std::vector<std::string> stillPaths;
    const std::string stem = fs::path(opt.out).stem().string();

    int frames = 0, found = 0, tracked = 0;
    long matchedPoints = 0, ratioMatches = 0;
    double sumError = 0.0, worstError = 0.0, findMs = 0.0;
    std::vector<int> markerCounts(4, 0);
    std::vector<int> hiddenFrames;  // frames where something real hid part of the scene
    cv::Mat layer, display, scaled, sceneDepth, pieceDepth, lift, coverage;
    int index = -1;
    do {
      index++;
      if (index < first) continue;
      if (index > last) break;
      frames++;
      const double seconds = index / fps;
      frame.copyTo(layer);
      FrameResult r;

      // What occlusion needs: where the target is, its plane, and the
      // scene's depth.
      std::vector<std::vector<cv::Point>> outlines;
      ds::Pose planePose;
      cv::Mat* depthLayer = occluder ? &sceneDepth : nullptr;
      if (occluder) {
        sceneDepth = cv::Mat::zeros(frame.size(), CV_32F);
        lift = cv::Mat::zeros(frame.size(), CV_32F);
      }

      const auto start = std::chrono::steady_clock::now();
      if (opt.target == TargetKind::Checkerboard) {
        const auto corners = ds::findBoardCorners(frame, board.innerCorners);
        const auto pose =
            corners ? ds::solvePose(boardWorld, *corners, calibration) : std::nullopt;
        findMs += msSince(start);
        if (pose) {
          r.found = true;
          r.error = ds::reprojectionError(boardWorld, *corners, *pose, calibration);
          ds::drawMesh(layer, ds::buildScene(seconds), *pose, calibration, style, depthLayer);
          ds::drawAxes(layer, *pose, calibration, 3.0);
          r.status = "checkerboard, reprojection " + format("%.2f px", r.error);
          planePose = *pose;
          outlines.push_back(toPixels(ds::projectPoints(sheet, *pose, calibration)));
        }
      } else if (opt.target == TargetKind::Painting) {
        const auto pose = painting->locate(frame, calibration);
        findMs += msSince(start);
        if (pose) {
          const ds::FeatureTargetStats& st = painting->lastStats();
          r.found = true;
          r.error = st.error;
          if (st.tracked) {
            tracked++;
          } else {
            matchedPoints += st.inliers;
            ratioMatches += st.matches;
          }
          ds::drawMesh(layer, ds::buildScene(seconds), *pose, calibration, style, depthLayer);
          ds::drawAxes(layer, *pose, calibration, 3.0);
          r.status = std::string("painting, ") + (st.tracked ? "tracking " : "matched ") +
                     std::to_string(st.inliers) + " points, " + format("%.2f px", r.error);
          planePose = *pose;
          outlines.push_back(toPixels(ds::projectPoints(sheet, *pose, calibration)));
        }
      } else {
        const std::vector<ds::MarkerDetection> markers = ds::detectMarkers(frame, calibration);
        findMs += msSince(start);
        if (!markers.empty()) {
          r.found = true;
          std::string ids;
          double largest = -1.0;
          for (const ds::MarkerDetection& m : markers) {
            r.error += m.error / static_cast<double>(markers.size());
            markerCounts[static_cast<std::size_t>(m.id)]++;
            ids += (ids.empty() ? "" : " ") + std::to_string(m.id);
            ds::drawOutline(layer, m.pose, calibration, ds::markerCorners(),
                            cv::Scalar(0, 220, 255), 2);
            pieceDepth.release();
            ds::drawMesh(layer, ds::buildPiece(m.id, seconds), m.pose, calibration, style,
                         occluder ? &pieceDepth : nullptr);
            ds::drawAxes(layer, m.pose, calibration, 0.6);
            if (occluder) {
              // Each piece stands on its own marker, so its lift is
              // measured from that marker's plane. All markers are taken
              // to lie on one plane, the screen or sheet they are shown
              // on, and the largest in view, whose pose is the most
              // certain, stands for it.
              const auto liftStart = std::chrono::steady_clock::now();
              const cv::Mat drawn = pieceDepth > 0.0f;
              ds::sceneLift(pieceDepth, m.pose, calibration).copyTo(lift, drawn);
              pieceDepth.copyTo(sceneDepth, drawn);
              occluder->addTime(msSince(liftStart));
              outlines.push_back(toPixels(m.corners));
              const double area = cv::contourArea(m.corners);
              if (area > largest) {
                largest = area;
                planePose = m.pose;
              }
            }
          }
          r.status = "markers " + ids + ", reprojection " + format("%.2f px", r.error);
        }
      }

      if (r.found) {
        found++;
        sumError += r.error;
        worstError = std::max(worstError, r.error);
      }

      double hiddenShare = 0.0;
      if (occluder) {
        occluder->estimate(frame);
        if (r.found) {
          if (opt.target != TargetKind::Markers) {
            const auto liftStart = std::chrono::steady_clock::now();
            lift = ds::sceneLift(sceneDepth, planePose, calibration);
            occluder->addTime(msSince(liftStart));
          }
          coverage = sceneDepth > 0.0f;
          hiddenShare = occluder->composite(frame, layer, outlines, planePose, calibration, lift,
                                            coverage, display);
          // A few hundred pixels: a hand, not a ragged edge.
          if (hiddenShare > 0.01) hiddenFrames.push_back(index);
        } else {
          layer.copyTo(display);
        }
      } else {
        layer.copyTo(display);
      }
      if (opt.hud) {
        drawLabel(display, r.found ? r.status : std::string(targetName(opt.target)) + ": searching",
                  cv::Point(14, display.rows - 16));
      }
      if (sideBySide) {
        cv::hconcat(display, occluder->depthView(outlines, coverage, r.found, hiddenShare),
                    display);
      }

      if (nextStill < stillMarks.size() && index >= stillMarks[nextStill] && r.found) {
        char name[64];
        std::snprintf(name, sizeof(name), "%s_%04d.png", stem.c_str(), index);
        const std::string path = (fs::path(opt.framesDir) / name).string();
        if (!cv::imwrite(path, display)) throw std::runtime_error("cannot write " + path);
        stillPaths.push_back(path);
        nextStill++;
      }

      if (outSize != display.size()) {
        cv::resize(display, scaled, outSize, 0, 0, cv::INTER_AREA);
        writer.write(scaled);
      } else {
        writer.write(display);
      }
    } while (source.read(frame));
    writer.release();

    std::printf("\n%s found in %d of %d frames (%.1f%%)\n", targetName(opt.target), found, frames,
                100.0 * found / std::max(frames, 1));
    if (found > 0) {
      std::printf("Reprojection error of the target's points: mean %.3f px, worst %.3f px\n",
                  sumError / found, worstError);
    }
    if (opt.target == TargetKind::Painting) {
      std::printf("  %d frames by feature matching, %d by tracking\n", found - tracked, tracked);
      if (found > tracked) {
        std::printf("  a matched frame had %.0f ratio-test matches on average, %.0f of them on "
                    "the painting's plane\n",
                    static_cast<double>(ratioMatches) / (found - tracked),
                    static_cast<double>(matchedPoints) / (found - tracked));
      }
    }
    if (opt.target == TargetKind::Markers) {
      std::printf("  frames showing each marker:");
      for (std::size_t id = 0; id < markerCounts.size(); id++) {
        std::printf(" %d: %d%s", static_cast<int>(id), markerCounts[id],
                    id + 1 < markerCounts.size() ? "," : "");
      }
      std::printf("\n");
    }
    std::printf("Finding the target took %.1f ms per frame on average\n",
                findMs / std::max(frames, 1));
    if (occluder) {
      occluder->report();
      std::printf("  part of the scene was hidden in %d frames%s%s\n",
                  static_cast<int>(hiddenFrames.size()), hiddenFrames.empty() ? "" : ": ",
                  runs(hiddenFrames).c_str());
    }
    std::printf("Wrote %s (%s, %dx%d, %.2f fps)\n", opt.out.c_str(), codec.c_str(), outSize.width,
                outSize.height, fps);
    for (const std::string& p : stillPaths) std::printf("Wrote %s\n", p.c_str());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "deskscope-ar: %s\n", e.what());
    return 1;
  }
  return 0;
}
