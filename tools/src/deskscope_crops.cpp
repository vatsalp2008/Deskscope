// deskscope-crops: cuts the main object out of every labelled image, upright
// and square, for training and testing the networks.
//
// The crops are made by uprightCrop, the function the embedding and CNN
// recognisers call on live frames, through the same pipeline, so a network
// trained on these sees exactly what it will be shown.
//
// Labels carry over: a flat folder of stills named label_NN.png gives
// <out>/<label>/label_NN.png, and a folder of per-object sub-folders gives
// the same sub-folders. That is the layout training/train_classifier.py
// reads. Frames where the object runs off the edge, usually because a hand
// is still on it, and frames with no object are skipped and counted.
//
// Usage: deskscope-crops <image folder> <out folder> [--size N] [--margin F]

#include <cstdio>
#include <exception>
#include <filesystem>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>

#include "deskscope/crop.h"
#include "deskscope/dataset.h"
#include "deskscope/pipeline.h"
#include "measure.h"

namespace ds = deskscope;
namespace fs = std::filesystem;
namespace tools = deskscope::tools;

namespace {

struct Options {
  std::string in, out;
  ds::CropSettings crop;
};

void printUsage() {
  const ds::CropSettings defaults;
  std::printf(
      "Usage: deskscope-crops <image folder> <out folder> [options]\n"
      "\n"
      "Writes the main object of every labelled image as an upright square crop to\n"
      "<out folder>/<label>/<name>.png. Labels come from the file name (bell_13.png)\n"
      "or the sub-folder, as for deskscope-db.\n"
      "\n"
      "Options:\n"
      "  --size <n>     side of the crop in pixels (default %d)\n"
      "  --margin <f>   margin on every side, as a fraction of the longer side (default %.2f)\n",
      defaults.size, defaults.margin);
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
    } else if (a == "--size") {
      o.crop.size = std::stoi(value("--size"));
      if (o.crop.size < 1) throw std::invalid_argument("--size needs a positive size");
    } else if (a == "--margin") {
      o.crop.margin = std::stod(value("--margin"));
      if (o.crop.margin < 0) throw std::invalid_argument("--margin must not be negative");
    } else if (a.rfind("--", 0) == 0) {
      throw std::invalid_argument("unknown option " + a);
    } else {
      positional.push_back(a);
    }
  }
  if (positional.size() != 2) return std::nullopt;
  o.in = positional[0];
  o.out = positional[1];
  return o;
}

struct Counts {
  int images = 0, written = 0, cutOff = 0, noObject = 0, unreadable = 0;
};

int run(const Options& o) {
  const std::vector<ds::LabelledImage> images = ds::listLabelledImages(o.in);
  if (images.empty()) {
    std::fprintf(stderr, "No labelled images in %s\n", o.in.c_str());
    return 1;
  }

  const ds::ObjectPipeline pipeline;
  std::map<std::string, Counts> counts;
  for (const ds::LabelledImage& image : images) {
    Counts& c = counts[image.label];
    c.images++;
    const tools::PrimaryMeasurement m = tools::measurePrimary(pipeline, image.path);
    switch (m.outcome) {
      case tools::FrameOutcome::Unreadable: c.unreadable++; continue;
      case tools::FrameOutcome::NoObject: c.noObject++; continue;
      case tools::FrameOutcome::CutOff: c.cutOff++; continue;
      case tools::FrameOutcome::Measured: break;
    }
    const fs::path folder = fs::path(o.out) / image.label;
    fs::create_directories(folder);
    const fs::path target = folder / (fs::path(image.path).stem().string() + ".png");
    if (!cv::imwrite(target.string(), ds::uprightCrop(m.frame, m.detection.features, o.crop))) {
      throw std::runtime_error("cannot write " + target.string());
    }
    c.written++;
  }

  std::printf("Cropped %zu images from %s to %s, %dx%d with a %.0f%% margin\n\n", images.size(),
              o.in.c_str(), o.out.c_str(), o.crop.size, o.crop.size, 100.0 * o.crop.margin);
  std::printf("  %-18s %7s %8s %8s %10s %11s\n", "label", "images", "written", "cut off", "no object",
              "unreadable");
  Counts all;
  for (const auto& [label, c] : counts) {
    std::printf("  %-18s %7d %8d %8d %10d %11d\n", label.substr(0, 18).c_str(), c.images, c.written,
                c.cutOff, c.noObject, c.unreadable);
    all.images += c.images;
    all.written += c.written;
    all.cutOff += c.cutOff;
    all.noObject += c.noObject;
    all.unreadable += c.unreadable;
  }
  std::printf("  %-18s %7d %8d %8d %10d %11d\n", "all", all.images, all.written, all.cutOff,
              all.noObject, all.unreadable);
  return all.written > 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const std::optional<Options> o = parseArgs(argc, argv);
    if (!o) {
      printUsage();
      return argc > 1 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h") ? 0 : 1;
    }
    return run(*o);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "deskscope-crops: %s\n", e.what());
    return 1;
  }
}
