// deskscope-render: the live app's view, written to a video file.
//
// Replays a folder of frames or a video through the same session, effects
// and drawing code the app runs (app/src), and writes what its window would
// show, status bar included, as an MP4, with a few stills if asked. Nothing
// opens on screen, so it runs anywhere, and a recording can be turned into a
// demonstration without a camera or a person at the keys.
//
// The status bar's frame rate is the rate this machine processed frames at
// (segmenting, recognising and the effect), as the app would show it.
//
// Usage: deskscope-render <video | folder> --out <file.mp4> [options]; --help
// lists them.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "deskscope/recogniser.h"
#include "deskscope/segment.h"
#include "display.h"
#include "effects.h"
#include "frame_source.h"
#include "session.h"

namespace ds = deskscope;
namespace fs = std::filesystem;

namespace {

using Clock = std::chrono::steady_clock;

struct Options {
  std::string input, out, framesDir, label;
  app::SessionOptions session;
  ds::RecogniserKind recogniser = ds::RecogniserKind::Shape;
  app::Effect effect = app::Effect::None;
  std::string depthModel;  // empty: <models>/depth_anything_v2_small_fp16.onnx
  app::InsetView inset = app::InsetView::Off;
  double fps = 0.0;        // 0: the recording's own, or 10 for a folder
  int from = 0, to = -1;   // -1: to the end
  int width = 0;
  int stills = 3;
};

void printUsage() {
  std::printf(
      "Usage: deskscope-render <video | folder> --out <file.mp4> [options]\n"
      "\n"
      "Replays frames through the app's pipeline and overlay and writes its view, status bar\n"
      "included, to a video: H.264 where the system's writer has it, MPEG-4 otherwise.\n"
      "\n"
      "What it recognises with:\n"
      "  --recogniser <r>     shape (default), embedding or cnn\n"
      "  --db <file>          the shape database\n"
      "  --embeddings <file>  the embedding database\n"
      "  --models <dir>       the networks (default models)\n"
      "  --coreml             run the networks on Core ML instead of the CPU\n"
      "\n"
      "What it draws:\n"
      "  --effect <e>         none (default), sepia, cartoon, quantise, colour-pop, fog or edges\n"
      "  --depth-model <onnx> for fog and edges (default <models>/depth_anything_v2_small_fp16.onnx)\n"
      "  --inset <v>          off (default), binary or regions, in the corner as the v key shows\n"
      "  --label <text>       the source's name in the status bar (default: the path given)\n"
      "\n"
      "What it writes:\n"
      "  --fps <n>            frame rate of the video (default: the recording's own; 10 for a folder)\n"
      "  --from <f>, --to <l> only frames f to l, counted from 0\n"
      "  --width <w>          scale the video to this width (stills keep the full size)\n"
      "  --frames <dir>       also write stills to this folder\n"
      "  --stills <n>         how many, spread evenly over the frames (default 3)\n");
}

std::optional<Options> parseArgs(int argc, char** argv) {
  Options o;
  std::vector<std::string> positional;
  for (int i = 1; i < argc; i++) {
    const std::string a = argv[i];
    const auto value = [&](const char* name) -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument(std::string(name) + " needs a value");
      return argv[++i];
    };
    if (a == "--help" || a == "-h") {
      return std::nullopt;
    } else if (a == "--out") {
      o.out = value("--out");
    } else if (a == "--recogniser") {
      const std::string name = value("--recogniser");
      const std::optional<ds::RecogniserKind> kind = ds::parseRecogniserKind(name);
      if (!kind) throw std::invalid_argument("--recogniser takes shape, embedding or cnn, not " + name);
      o.recogniser = *kind;
    } else if (a == "--db") {
      o.session.db = value("--db");
    } else if (a == "--embeddings") {
      o.session.embeddings = value("--embeddings");
    } else if (a == "--models") {
      o.session.modelsDir = value("--models");
    } else if (a == "--coreml") {
      o.session.coreMl = true;
    } else if (a == "--effect") {
      const std::string name = value("--effect");
      const std::optional<app::Effect> e = app::parseEffect(name);
      if (!e) {
        throw std::invalid_argument(
            "--effect takes none, sepia, cartoon, quantise, colour-pop, fog or edges, not " + name);
      }
      o.effect = *e;
    } else if (a == "--depth-model") {
      o.depthModel = value("--depth-model");
    } else if (a == "--inset") {
      const std::string v = value("--inset");
      if (v == "off") {
        o.inset = app::InsetView::Off;
      } else if (v == "binary") {
        o.inset = app::InsetView::Binary;
      } else if (v == "regions") {
        o.inset = app::InsetView::Regions;
      } else {
        throw std::invalid_argument("--inset takes off, binary or regions, not " + v);
      }
    } else if (a == "--label") {
      o.label = value("--label");
    } else if (a == "--fps") {
      o.fps = std::stod(value("--fps"));
      if (o.fps <= 0) throw std::invalid_argument("--fps needs a positive rate");
    } else if (a == "--from") {
      o.from = std::max(0, std::stoi(value("--from")));
    } else if (a == "--to") {
      o.to = std::max(0, std::stoi(value("--to")));
    } else if (a == "--width") {
      o.width = std::max(0, std::stoi(value("--width")));
    } else if (a == "--frames") {
      o.framesDir = value("--frames");
    } else if (a == "--stills") {
      o.stills = std::max(1, std::stoi(value("--stills")));
    } else if (a.rfind("--", 0) == 0) {
      throw std::invalid_argument("unknown option " + a);
    } else {
      positional.push_back(a);
    }
  }
  if (positional.size() != 1 || o.out.empty()) return std::nullopt;
  o.input = positional[0];
  if (o.to >= 0 && o.to < o.from) throw std::invalid_argument("--to comes before --from");
  if (o.label.empty()) o.label = o.input;
  if (o.depthModel.empty()) {
    o.depthModel = (fs::path(o.session.modelsDir) / "depth_anything_v2_small_fp16.onnx").string();
  }
  return o;
}

// H.264 where the system's video writer has it, MPEG-4 Part 2 otherwise.
std::string openWriter(cv::VideoWriter& writer, const std::string& path, double fps, cv::Size size) {
  if (writer.open(path, cv::VideoWriter::fourcc('a', 'v', 'c', '1'), fps, size)) return "H.264";
  if (writer.open(path, cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps, size)) return "MPEG-4";
  throw std::runtime_error("cannot write a video to " + path);
}

// The view grown to even sides in the status bar's colour: H.264 encoders
// refuse odd ones, and the app's 480-line frame with its bar is odd.
cv::Mat evenSides(const cv::Mat& view) {
  if (view.cols % 2 == 0 && view.rows % 2 == 0) return view;
  cv::Mat out;
  cv::copyMakeBorder(view, out, 0, view.rows % 2, 0, view.cols % 2, cv::BORDER_REPLICATE);
  return out;
}

int run(const Options& o) {
  ds::tools::FrameSource source(o.input);
  const double fps = o.fps > 0 ? o.fps : source.isFolder() ? 10.0 : source.fps();

  app::LiveSession session(o.session);
  if (!session.use(o.recogniser)) {
    throw std::runtime_error(std::string("the ") + ds::recogniserName(o.recogniser) +
                             " recogniser could not be loaded");
  }
  if (!session.recogniser().ready()) {
    std::printf("Warning: the %s recogniser knows no objects, so everything will be unknown\n",
                session.recogniser().name());
  }
  // The inset is a setting of the session, changed by the v key.
  const int presses = o.inset == app::InsetView::Binary ? 1 : o.inset == app::InsetView::Regions ? 2 : 0;
  for (int i = 0; i < presses; i++) session.handleKey('v');

  app::EffectOptions effectOptions;
  effectOptions.depthModel = o.depthModel;
  effectOptions.coreMl = o.session.coreMl;
  effectOptions.coreMlCacheDir = (fs::path(o.session.modelsDir) / ".coreml-cache").string();
  app::Effects effects(effectOptions);
  const std::string chosen = effects.select(o.effect);
  if (effects.current() != o.effect) throw std::runtime_error(chosen);

  if (fs::path(o.out).has_parent_path()) fs::create_directories(fs::path(o.out).parent_path());
  if (!o.framesDir.empty()) fs::create_directories(o.framesDir);

  const int total = source.frameCount();
  const int first = o.from;
  const int last = o.to >= 0 ? o.to : std::max(total - 1, first);
  std::vector<int> stillMarks;
  if (!o.framesDir.empty()) {
    const int span = last - first + 1;
    for (int k = 0; k < o.stills; k++) stillMarks.push_back(first + static_cast<int>((k + 0.5) * span / o.stills));
  }
  std::size_t nextStill = 0;
  const std::string stem = fs::path(o.out).stem().string();

  ds::RegionPalette palette;
  app::LoopStatus status;
  status.source = o.label;
  cv::VideoWriter writer;
  std::string codec;
  cv::Size outSize;
  cv::Mat frame, view, scaled;
  int written = 0, known = 0, unknown = 0;
  double processMs = 0.0;

  for (int index = 0; index <= last && source.read(frame); index++) {
    if (index < first) continue;
    const auto start = Clock::now();
    session.process(frame, true);
    const cv::Mat styled = effects.apply(frame, session.result());
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    processMs += ms;
    const std::string note = effects.takeMessage();
    if (!note.empty()) std::printf("%s\n", note.c_str());
    if (ms > 0) status.fps = status.fps == 0.0 ? 1000.0 / ms : 0.9 * status.fps + 0.1 * 1000.0 / ms;
    status.effect = effects.describe();
    view = evenSides(app::renderView(styled, session, status, palette));

    if (const ds::Detection* d = session.result().primaryDetection()) {
      if (d->status == ds::DetectionStatus::Known) known++;
      if (d->status == ds::DetectionStatus::Unknown) unknown++;
    }

    if (!writer.isOpened()) {
      outSize = view.size();
      if (o.width > 0 && o.width != view.cols) {
        const int h = cvRound(static_cast<double>(view.rows) * o.width / view.cols);
        outSize = cv::Size(o.width & ~1, h & ~1);
      }
      codec = openWriter(writer, o.out, fps, outSize);
    }
    if (outSize != view.size()) {
      cv::resize(view, scaled, outSize, 0, 0, cv::INTER_AREA);
      writer.write(scaled);
    } else {
      writer.write(view);
    }
    written++;

    if (nextStill < stillMarks.size() && index >= stillMarks[nextStill]) {
      char name[64];
      std::snprintf(name, sizeof(name), "%s_%04d.png", stem.c_str(), index);
      const std::string path = (fs::path(o.framesDir) / name).string();
      if (!cv::imwrite(path, view)) throw std::runtime_error("cannot write " + path);
      std::printf("Wrote %s\n", path.c_str());
      nextStill++;
    }
  }
  writer.release();
  if (written == 0) throw std::runtime_error("no frames to render in " + o.input);

  std::printf("Rendered %d frames by %s%s%s: the object under the camera named in %d, unknown in %d\n",
              written, session.recogniser().name(), o.effect == app::Effect::None ? "" : ", effect ",
              o.effect == app::Effect::None ? "" : app::effectName(o.effect), known, unknown);
  std::printf("Processing took %.1f ms a frame\n", processMs / written);
  std::printf("Wrote %s (%s, %dx%d, %.2f fps, %.1f s)\n", o.out.c_str(), codec.c_str(), outSize.width,
              outSize.height, fps, written / fps);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const std::optional<Options> o = parseArgs(argc, argv);
    if (!o) {
      printUsage();
      const bool help = argc > 1 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h");
      return help ? 0 : 1;
    }
    return run(*o);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "deskscope-render: %s\n", e.what());
    return 1;
  }
}
