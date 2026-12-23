// Calibrates a camera from views of a checkerboard and writes the result.
//
// Usage: deskscope-calibrate <image folder | video> <out.yml> [--board WxH] [--square S]
//
// A folder is used image by image. A video is sampled: the board is looked
// for in about 150 frames spread over the clip, and a view is kept only if
// the board has moved at least 20 pixels on average since every view kept so
// far, since near-duplicates add nothing. At most 40 views are used.
//
// --board  inner corners across and down (default 9x6)
// --square world units per square (default 1); the calibration itself does
//          not depend on it, only the board poses would

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

#include "deskscope/geometry.h"
#include "frame_source.h"

namespace ds = deskscope;

namespace {

constexpr int kVideoSamples = 150;
constexpr double kDuplicatePixels = 20.0;
constexpr std::size_t kMaxViews = 40;

void usage() {
  std::fprintf(stderr,
               "Usage: deskscope-calibrate <image folder | video> <out.yml> [--board WxH] "
               "[--square S]\n");
}

double meanShift(const std::vector<cv::Point2f>& a, const std::vector<cv::Point2f>& b) {
  double sum = 0.0;
  for (std::size_t i = 0; i < a.size(); i++) sum += cv::norm(a[i] - b[i]);
  return sum / static_cast<double>(std::max<std::size_t>(1, a.size()));
}

struct View {
  std::string name;
  std::vector<cv::Point2f> corners;
};

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
    usage();
    return 0;
  }
  if (argc < 3) {
    usage();
    return 2;
  }
  const std::string input = argv[1], output = argv[2];
  ds::BoardSpec board;
  for (int i = 3; i < argc; i++) {
    const std::string a = argv[i];
    if (a == "--board" && i + 1 < argc) {
      int w = 0, h = 0;
      if (std::sscanf(argv[++i], "%dx%d", &w, &h) != 2 || w < 2 || h < 2) {
        std::fprintf(stderr, "--board takes inner corners as WxH, such as 9x6\n");
        return 2;
      }
      board.innerCorners = cv::Size(w, h);
    } else if (a == "--square" && i + 1 < argc) {
      board.squareSize = std::atof(argv[++i]);
      if (board.squareSize <= 0.0) {
        std::fprintf(stderr, "--square must be positive\n");
        return 2;
      }
    } else {
      usage();
      return 2;
    }
  }

  try {
    ds::tools::FrameSource source(input);
    const int total = source.frameCount();
    const int step = source.isFolder() ? 1 : std::max(1, total / kVideoSamples);
    std::printf("Reading %s: %d %s, looking for a %dx%d board\n", input.c_str(), total,
                source.isFolder() ? "images" : "frames", board.innerCorners.width,
                board.innerCorners.height);

    std::vector<View> views;
    std::vector<std::string> missed;
    cv::Size imageSize;
    cv::Mat frame;
    std::string name;
    int tried = 0, found = 0;
    for (int index = 0; source.read(frame, &name); index++) {
      if (index % step != 0) continue;
      if (imageSize.empty()) imageSize = frame.size();
      if (frame.size() != imageSize) {
        std::printf("  %s is %dx%d, not %dx%d: skipped\n", name.c_str(), frame.cols, frame.rows,
                    imageSize.width, imageSize.height);
        continue;
      }
      tried++;
      auto corners = ds::findBoardCorners(frame, board.innerCorners);
      if (!corners) {
        missed.push_back(name);
        continue;
      }
      found++;
      if (!source.isFolder()) {
        const bool duplicate = std::any_of(views.begin(), views.end(), [&](const View& v) {
          return meanShift(v.corners, *corners) < kDuplicatePixels;
        });
        if (duplicate) continue;
        name = "frame " + name;
      }
      views.push_back({name, std::move(*corners)});
    }
    std::printf("Board found in %d of %d %s\n", found, tried,
                source.isFolder() ? "images" : "sampled frames");
    if (!source.isFolder()) {
      std::printf("  %d of them distinct views\n", static_cast<int>(views.size()));
    }
    if (source.isFolder() && !missed.empty()) {
      std::printf("  not found in:");
      for (const std::string& m : missed) std::printf(" %s", m.c_str());
      std::printf("\n");
    }

    // Too many views of a video: keep an even spread of them.
    if (views.size() > kMaxViews) {
      std::vector<View> spread;
      for (std::size_t i = 0; i < kMaxViews; i++) {
        spread.push_back(views[i * views.size() / kMaxViews]);
      }
      views = std::move(spread);
      std::printf("Using an even spread of %d of those views\n", static_cast<int>(views.size()));
    }
    if (views.size() < 3) {
      std::fprintf(stderr, "Need at least 3 views of the board to calibrate, found %d\n",
                   static_cast<int>(views.size()));
      return 1;
    }
    if (views.size() < 10) {
      std::printf("Only %d views: the result may be poor; 15 or more, at varied tilts and "
                  "covering the frame, work best\n",
                  static_cast<int>(views.size()));
    }

    std::vector<std::vector<cv::Point2f>> corners;
    for (const View& v : views) corners.push_back(v.corners);
    const ds::BoardCalibration result = ds::calibrateFromBoards(corners, board, imageSize);
    const ds::CameraCalibration& cam = result.camera;
    const cv::Matx33d& k = cam.cameraMatrix;
    const cv::Vec2d fov = ds::fieldOfView(cam);

    std::printf("\nCalibrated on %d views of %dx%d\n", cam.views, imageSize.width,
                imageSize.height);
    std::printf("  focal length    %.2f px (square pixels)\n", k(0, 0));
    std::printf("  principal point (%.2f, %.2f)\n", k(0, 2), k(1, 2));
    std::printf("  distortion     ");
    const char* const names[] = {"k1", "k2", "p1", "p2", "k3"};
    for (std::size_t i = 0; i < cam.distortion.size() && i < 5; i++) {
      std::printf(" %s %.5f", names[i], cam.distortion[i]);
    }
    std::printf("\n  field of view   %.1f x %.1f degrees\n", fov[0], fov[1]);
    std::printf("  reprojection error %.4f px (RMS over every corner of every view)\n",
                cam.reprojectionError);

    // The views that fit worst, which is where a bad detection or a camera
    // that changed zoom part-way through would show.
    std::vector<std::size_t> order(views.size());
    for (std::size_t i = 0; i < order.size(); i++) order[i] = i;
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
      return result.viewErrors[a] > result.viewErrors[b];
    });
    std::printf("  worst views:");
    for (std::size_t i = 0; i < std::min<std::size_t>(3, order.size()); i++) {
      std::printf(" %s %.3f px%s", views[order[i]].name.c_str(), result.viewErrors[order[i]],
                  i + 1 < std::min<std::size_t>(3, order.size()) ? "," : "");
    }
    std::printf("\n");

    ds::saveCalibration(output, cam);
    std::printf("\nWrote %s\n", output.c_str());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "deskscope-calibrate: %s\n", e.what());
    return 1;
  }
  return 0;
}
