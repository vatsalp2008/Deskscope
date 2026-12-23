// Deskscope's live app: frames from a camera, a video, an image or a folder
// of recorded frames go through the object pipeline, and every object on the
// desk is outlined and named, or marked unknown. Objects are named by shape,
// by an image embedding or by a CNN, switched with a key, and learned by name
// with a key press, or automatically when held still. A style effect can be
// drawn under the overlay, including two that use monocular depth.
//
// Usage: deskscope [camera index | video | image | folder] [--db <file>]
//                  [--embeddings <file>] [--models <dir>] [--coreml] [--fps <n>]
//                  [--depth-model <onnx>]
//        deskscope --version
// The keys are listed by printKeys in session.cpp, and on h.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <exception>
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>

#include "deskscope/segment.h"
#include "deskscope/version.h"
#include "display.h"
#include "effects.h"
#include "session.h"
#include "source.h"

namespace {

const char* const kWindow = "Deskscope";

struct Args {
  std::string source = "0";
  app::SessionOptions session;
  std::string depthModel;  // for the depth effects; empty: none
  double fps = 10.0;       // pace of a folder replay
};

void printUsage() {
  std::cout << "Usage: deskscope [source] [--db <file>] [--embeddings <file>] [--models <dir>]\n"
               "                 [--coreml] [--fps <n>] [--depth-model <onnx>]\n"
               "       deskscope --version\n"
               "\n"
               "source        a camera index (default 0), a video, an image, or a folder of\n"
               "              images to replay in order\n"
               "--db          shape database to load, and to save learned objects to\n"
               "--embeddings  the same for the embedding recogniser\n"
               "--models      folder holding the networks (default models)\n"
               "--coreml      run the networks on Core ML instead of the CPU\n"
               "--fps         frames a second when replaying a folder (default 10)\n"
               "--depth-model the depth network, for the depth effects (keys 5 and 6), such as\n"
               "              models/depth_anything_v2_small_fp16.onnx; it runs only while one is on\n";
}

// Saves the frame and the annotated view as captures/deskscope_<time>.png and
// ..._view.png, numbering the name if a capture from the same second exists.
std::string saveCapture(const cv::Mat& frame, const cv::Mat& view) {
  std::filesystem::create_directories("captures");
  const std::time_t now = std::time(nullptr);
  char stamp[32];
  std::strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", std::localtime(&now));
  std::string base = std::string("captures/deskscope_") + stamp;
  for (int i = 2; std::filesystem::exists(base + ".png"); i++) {
    base = std::string("captures/deskscope_") + stamp + "-" + std::to_string(i);
  }
  cv::imwrite(base + ".png", frame);
  cv::imwrite(base + "_view.png", view);
  return base + ".png";
}

}  // namespace

int main(int argc, char** argv) {
  Args args;
  try {
    for (int i = 1; i < argc; i++) {
      const std::string a = argv[i];
      if (a == "--version") {
        std::cout << deskscope::buildSummary() << "\n";
        return 0;
      }
      if (a == "--help" || a == "-h") {
        printUsage();
        return 0;
      }
      const bool takesValue =
          a == "--db" || a == "--embeddings" || a == "--models" || a == "--fps" || a == "--depth-model";
      if (takesValue && i + 1 >= argc) throw std::invalid_argument(a + " needs a value");
      if (a == "--db") {
        args.session.db = argv[++i];
      } else if (a == "--embeddings") {
        args.session.embeddings = argv[++i];
      } else if (a == "--models") {
        args.session.modelsDir = argv[++i];
      } else if (a == "--coreml") {
        args.session.coreMl = true;
      } else if (a == "--fps") {
        args.fps = std::stod(argv[++i]);
      } else if (a == "--depth-model") {
        args.depthModel = argv[++i];
      } else if (a.rfind("--", 0) == 0) {
        throw std::invalid_argument("unknown option " + a);
      } else {
        args.source = a;
      }
    }
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    printUsage();
    return 1;
  }

  std::cout << deskscope::buildSummary() << "\n";
  std::optional<app::FrameSource> opened;
  std::optional<app::LiveSession> session;
  try {
    opened.emplace(app::FrameSource::open(args.source, args.fps));
    session.emplace(args.session);
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
  app::FrameSource& source = *opened;
  std::cout << "Showing " << source.description() << "\n";
  app::printKeys();

  app::EffectOptions effectOptions;
  effectOptions.depthModel = args.depthModel;
  effectOptions.coreMl = args.session.coreMl;
  effectOptions.coreMlCacheDir = (std::filesystem::path(args.session.modelsDir) / ".coreml-cache").string();
  app::Effects effects(effectOptions);

  cv::namedWindow(kWindow, cv::WINDOW_AUTOSIZE);
  deskscope::RegionPalette palette;
  app::LoopStatus status;
  status.source = source.description();

  // styled: the frame with the effect applied, made again only when the
  // frame or a setting changes, so a paused frame does not rerun depth.
  cv::Mat frame, styled, view;
  bool redo = true;  // process the frame again: a key changed something
  auto lastFrame = std::chrono::steady_clock::now();

  while (true) {
    const auto loopStart = std::chrono::steady_clock::now();
    bool fresh = false;
    if (!status.paused || frame.empty()) {
      if (!source.read(frame)) {
        std::cout << "End of " << source.description() << "\n";
        break;
      }
      fresh = true;
      const double seconds = std::chrono::duration<double>(loopStart - lastFrame).count();
      lastFrame = loopStart;
      if (seconds > 0) status.fps = status.fps == 0.0 ? 1.0 / seconds : 0.9 * status.fps + 0.1 / seconds;
    }

    try {
      if (fresh || redo) {
        session->process(frame, fresh);
        styled = effects.apply(frame, session->result());
        const std::string note = effects.takeMessage();
        if (!note.empty()) session->say(note);
      }
    } catch (const std::exception& e) {
      // a frame the pipeline cannot take, such as a database of other features
      std::cerr << e.what() << "\n";
      break;
    }
    redo = false;
    status.effect = effects.describe();
    view = app::renderView(styled, *session, status, palette);
    cv::imshow(kWindow, view);

    // A replay keeps its recorded pace; a camera sets its own; a paused or
    // still frame need not be redrawn more than about 30 times a second.
    int wait = 1;
    if (status.paused || source.isStill()) {
      wait = 30;
    } else if (source.frameInterval() > 0) {
      const auto spent = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - loopStart)
                             .count();
      wait = std::max(1, source.frameInterval() - static_cast<int>(spent));
    }

    const int key = cv::waitKey(wait);
    if (key < 0) continue;
    const int k = key & 0xFF;
    if (k == 'q' || k == 27) break;
    if (k == ' ') {
      status.paused = !status.paused;
    } else if (k == 's') {
      std::cout << "Saved " << saveCapture(frame, view) << "\n";
    } else if (k == 'h') {
      app::printKeys();
    } else if (const auto note = effects.handleKey(k)) {
      session->say(*note);
      redo = true;
    } else {
      redo = session->handleKey(k);
    }
  }

  session->finish();
  return 0;
}
