// Deskscope's live app. For now it shows a camera, a video or an image with a
// frame-rate readout; the vision pipeline plugs in between reading a frame
// and drawing it.
//
// Usage: deskscope [camera index | video file | image file]
//        deskscope --version
// Keys:  q or Esc quit, space pause, s save the current frame to captures/

#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <iostream>
#include <string>

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "deskscope/version.h"

namespace {

const char* kWindow = "Deskscope";

// Where frames come from: a camera or video file, or one still image that is
// shown on every pass.
struct Source {
  cv::VideoCapture capture;
  cv::Mat still;
  std::string description;

  bool read(cv::Mat& frame) {
    if (!still.empty()) {
      frame = still.clone();
      return true;
    }
    return capture.read(frame) && !frame.empty();
  }
};

bool isNumber(const std::string& s) {
  return !s.empty() && s.find_first_not_of("0123456789") == std::string::npos;
}

// Opens the argument as a camera index, an image or a video, in that order.
bool openSource(const std::string& arg, Source& source) {
  if (isNumber(arg)) {
    source.capture.open(std::stoi(arg));
    source.description = "camera " + arg;
    return source.capture.isOpened();
  }
  source.still = cv::imread(arg, cv::IMREAD_COLOR);
  if (!source.still.empty()) {
    source.description = "image " + arg;
    return true;
  }
  source.capture.open(arg);
  source.description = "video " + arg;
  return source.capture.isOpened();
}

// Writes the frame to captures/deskscope_<date>_<time>.png and returns the path.
std::string saveFrame(const cv::Mat& frame) {
  std::filesystem::create_directories("captures");
  std::time_t now = std::time(nullptr);
  char stamp[32];
  std::strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", std::localtime(&now));
  std::string path = std::string("captures/deskscope_") + stamp + ".png";
  cv::imwrite(path, frame);
  return path;
}

// Draws a line of white text with a dark outline, readable on any background.
void drawLabel(cv::Mat& image, const std::string& text, cv::Point origin) {
  cv::putText(image, text, origin, cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 0, 0), 4, cv::LINE_AA);
  cv::putText(image, text, origin, cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
}

void printUsage() {
  std::cout << "Usage: deskscope [camera index | video file | image file]\n"
               "       deskscope --version\n"
               "Keys:  q or Esc quit, space pause, s save the current frame to captures/\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::string arg = argc > 1 ? argv[1] : "0";
  if (arg == "--version") {
    std::cout << deskscope::buildSummary() << "\n";
    return 0;
  }
  if (arg == "--help" || arg == "-h") {
    printUsage();
    return 0;
  }

  Source source;
  if (!openSource(arg, source)) {
    std::cerr << "Could not open " << arg << " as a camera, image or video.\n";
    printUsage();
    return 1;
  }
  std::cout << deskscope::buildSummary() << "\nShowing " << source.description << "\n";

  cv::namedWindow(kWindow, cv::WINDOW_AUTOSIZE);
  cv::Mat frame;
  bool paused = false;
  double fps = 0.0;
  auto last = std::chrono::steady_clock::now();

  while (true) {
    if (!paused || frame.empty()) {
      if (!source.read(frame)) {
        std::cout << "End of " << source.description << "\n";
        break;
      }
    }

    auto now = std::chrono::steady_clock::now();
    double seconds = std::chrono::duration<double>(now - last).count();
    last = now;
    if (seconds > 0) {
      fps = fps == 0.0 ? 1.0 / seconds : 0.9 * fps + 0.1 / seconds;
    }

    cv::Mat shown = frame.clone();
    char status[64];
    std::snprintf(status, sizeof(status), "%.0f fps%s", fps, paused ? "  paused" : "");
    drawLabel(shown, status, cv::Point(10, 25));
    cv::imshow(kWindow, shown);

    int key = cv::waitKey(1) & 0xFF;
    if (key == 'q' || key == 27) {
      break;
    }
    if (key == ' ') {
      paused = !paused;
    }
    if (key == 's') {
      std::cout << "Saved " << saveFrame(frame) << "\n";
    }
  }
  return 0;
}
