// Replays a recording offline and draws augmented reality on it: the target's
// axes and the animated scene, standing on a checkerboard, a painting or
// ArUco markers. Writes the result as a video, and optionally a few stills,
// and prints how often the target was found and how well its pose fits.
//
// Usage:
//   deskscope-ar <video> --calib <yml> --target checkerboard|markers|painting
//                [--reference img] --out <out.mp4> [--frames dir] [--stills N]
//                [--width W] [--orb] [--wireframe] [--no-hud]
//
// --reference  the painting, for --target painting. It is laid out as it was
//              shown: scaled to cover a canvas the shape of the checkerboard
//              image and cropped evenly, so it shares the board's world.
// --frames     also write N stills (default 3) to this folder, spread over
//              the recording, each from a frame where the target was found
// --width      scale the output video to this width (the stills keep the
//              full size)
// --orb        find the painting by ORB instead of SIFT features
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
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "deskscope/ar_scene.h"
#include "deskscope/feature_target.h"
#include "deskscope/geometry.h"
#include "deskscope/markers.h"
#include "frame_source.h"

namespace ds = deskscope;
namespace fs = std::filesystem;

namespace {

enum class TargetKind { Checkerboard, Markers, Painting };

struct Options {
  std::string video, calib, reference, out, framesDir;
  TargetKind target = TargetKind::Checkerboard;
  bool targetGiven = false;
  int stills = 3;
  int width = 0;
  bool orb = false;
  bool wireframe = false;
  bool hud = true;
};

void usage() {
  std::fprintf(stderr,
               "Usage: deskscope-ar <video> --calib <yml> --target checkerboard|markers|painting\n"
               "                    [--reference img] --out <out.mp4> [--frames dir] [--stills N]\n"
               "                    [--width W] [--orb] [--wireframe] [--no-hud]\n");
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
    } else if (a == "--orb") {
      o.orb = true;
    } else if (a == "--wireframe") {
      o.wireframe = true;
    } else if (a == "--no-hud") {
      o.hud = false;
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

}  // namespace

int main(int argc, char** argv) {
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

    // Output.
    if (fs::path(opt.out).has_parent_path()) {
      fs::create_directories(fs::path(opt.out).parent_path());
    }
    if (!opt.framesDir.empty()) fs::create_directories(opt.framesDir);
    cv::Size outSize = frame.size();
    if (opt.width > 0 && opt.width != frame.cols) {
      // Even dimensions: H.264 encoders refuse odd ones.
      const int h = cvRound(static_cast<double>(frame.rows) * opt.width / frame.cols);
      outSize = cv::Size(opt.width & ~1, h & ~1);
    }
    cv::VideoWriter writer;
    const std::string codec = openWriter(writer, opt.out, fps, outSize);

    // Stills: aim for frames spread evenly through the recording, each the
    // first frame at or after its mark in which the target was found.
    std::vector<int> stillMarks;
    if (!opt.framesDir.empty()) {
      for (int k = 0; k < opt.stills; k++) {
        stillMarks.push_back(static_cast<int>((k + 0.5) * std::max(total, 1) / opt.stills));
      }
    }
    std::size_t nextStill = 0;
    std::vector<std::string> stillPaths;
    const std::string stem = fs::path(opt.out).stem().string();

    int frames = 0, found = 0, tracked = 0;
    long matchedPoints = 0, ratioMatches = 0;
    double sumError = 0.0, worstError = 0.0, findMs = 0.0;
    std::vector<int> markerCounts(4, 0);
    cv::Mat display, scaled;
    do {
      const int index = frames++;
      const double seconds = index / fps;
      frame.copyTo(display);
      FrameResult r;

      const auto start = std::chrono::steady_clock::now();
      if (opt.target == TargetKind::Checkerboard) {
        const auto corners = ds::findBoardCorners(frame, board.innerCorners);
        const auto pose =
            corners ? ds::solvePose(boardWorld, *corners, calibration) : std::nullopt;
        findMs += msSince(start);
        if (pose) {
          r.found = true;
          r.error = ds::reprojectionError(boardWorld, *corners, *pose, calibration);
          ds::drawMesh(display, ds::buildScene(seconds), *pose, calibration, style);
          ds::drawAxes(display, *pose, calibration, 3.0);
          r.status = "checkerboard, reprojection " + format("%.2f px", r.error);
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
          ds::drawMesh(display, ds::buildScene(seconds), *pose, calibration, style);
          ds::drawAxes(display, *pose, calibration, 3.0);
          r.status = std::string("painting, ") + (st.tracked ? "tracking " : "matched ") +
                     std::to_string(st.inliers) + " points, " + format("%.2f px", r.error);
        }
      } else {
        const std::vector<ds::MarkerDetection> markers = ds::detectMarkers(frame, calibration);
        findMs += msSince(start);
        if (!markers.empty()) {
          r.found = true;
          std::string ids;
          for (const ds::MarkerDetection& m : markers) {
            r.error += m.error / static_cast<double>(markers.size());
            markerCounts[static_cast<std::size_t>(m.id)]++;
            ids += (ids.empty() ? "" : " ") + std::to_string(m.id);
            ds::drawOutline(display, m.pose, calibration, ds::markerCorners(),
                            cv::Scalar(0, 220, 255), 2);
            ds::drawMesh(display, ds::buildPiece(m.id, seconds), m.pose, calibration, style);
            ds::drawAxes(display, m.pose, calibration, 0.6);
          }
          r.status = "markers " + ids + ", reprojection " + format("%.2f px", r.error);
        }
      }

      if (r.found) {
        found++;
        sumError += r.error;
        worstError = std::max(worstError, r.error);
      }
      if (opt.hud) {
        drawLabel(display, r.found ? r.status : std::string(targetName(opt.target)) + ": searching",
                  cv::Point(14, display.rows - 16));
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
    std::printf("Wrote %s (%s, %dx%d, %.2f fps)\n", opt.out.c_str(), codec.c_str(), outSize.width,
                outSize.height, fps);
    for (const std::string& p : stillPaths) std::printf("Wrote %s\n", p.c_str());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "deskscope-ar: %s\n", e.what());
    return 1;
  }
  return 0;
}
