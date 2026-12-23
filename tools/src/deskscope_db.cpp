// deskscope-db: builds the object database from labelled images, and shows
// what a database holds.
//
// Building from image files, rather than only by pressing keys in front of
// the camera, means the database can be rebuilt from the same pictures after
// any change to the pipeline. The images are the record; the database is
// derived from them.
//
// Usage: deskscope-db build <image folder> <db.csv>
//        deskscope-db show <db.csv>

#include <cstdio>
#include <exception>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "deskscope/dataset.h"
#include "deskscope/pipeline.h"
#include "deskscope/recognise.h"
#include "deskscope/shape.h"
#include "measure.h"

namespace ds = deskscope;
namespace fs = std::filesystem;

namespace {

void printUsage() {
  std::printf(
      "Usage: deskscope-db build <image folder> <db.csv>\n"
      "       deskscope-db show <db.csv>\n"
      "\n"
      "build  measures the main object in every image and stores it under its label:\n"
      "       the file name without its trailing _NN index (bell_13.png is a bell),\n"
      "       or the name of the sub-folder the image is in. Replaces db.csv.\n"
      "show   lists the objects in a database and how many examples each has.\n");
}

int build(const std::string& folder, const std::string& dbPath) {
  const std::vector<ds::LabelledImage> images = ds::listLabelledImages(folder);
  if (images.empty()) {
    std::fprintf(stderr, "No labelled images in %s\n", folder.c_str());
    return 1;
  }

  // the database starts empty, so the pipeline only measures
  ds::ObjectPipeline pipeline;
  std::map<std::string, int> found, stored;
  std::vector<std::string> skipped;

  for (const ds::LabelledImage& image : images) {
    found[image.label]++;
    const ds::tools::PrimaryMeasurement m = ds::tools::measurePrimary(pipeline, image.path);
    const std::string name = fs::path(image.path).filename().string();
    if (m.outcome != ds::tools::FrameOutcome::Measured) {
      skipped.push_back(name + " (" + ds::tools::outcomeName(m.outcome) + ")");
      continue;
    }
    try {
      pipeline.learn(m.detection, image.label);
      stored[image.label]++;
    } catch (const std::invalid_argument& e) {
      skipped.push_back(name + " (" + e.what() + ")");
    }
  }

  std::printf("Measured %zu images from %s\n\n", images.size(), folder.c_str());
  std::printf("  %-16s %7s %7s\n", "object", "images", "stored");
  for (const auto& [label, n] : found) {
    std::printf("  %-16s %7d %7d\n", label.c_str(), n, stored[label]);
  }
  if (!skipped.empty()) {
    std::printf("\nSkipped %zu:\n", skipped.size());
    for (const std::string& s : skipped) std::printf("  %s\n", s.c_str());
  }

  const ds::ObjectDB& db = pipeline.database();
  if (db.empty()) {
    std::fprintf(stderr, "\nNothing measured, so %s was not written.\n", dbPath.c_str());
    return 1;
  }
  db.save(dbPath);
  std::printf("\nWrote %zu examples of %zu objects to %s\n", db.size(), db.labels().size(),
              dbPath.c_str());
  return 0;
}

int show(const std::string& dbPath) {
  const ds::ObjectDB db = ds::ObjectDB::load(dbPath);
  std::map<std::string, int> counts;
  for (const ds::ObjectEntry& e : db.entries()) counts[e.label]++;

  std::printf("%s: %zu examples of %zu objects, %zu features each\n\n", dbPath.c_str(), db.size(),
              counts.size(), db.dimension());
  std::printf("  %-16s %8s\n", "object", "examples");
  for (const auto& [label, n] : counts) std::printf("  %-16s %8d\n", label.c_str(), n);

  // The spread the scaled distance divides by. Only named when the vectors
  // are the shape features this program stores.
  const std::vector<std::string>& names = ds::shapeFeatureNames();
  if (db.dimension() == names.size()) {
    std::printf("\nSpread of each feature across the database (standard deviation)\n\n ");
    for (std::size_t i = 0; i < names.size(); i++) {
      std::printf("  %s %.4f", names[i].c_str(), static_cast<double>(db.deviations()[i]));
    }
    std::printf("\n");
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::vector<std::string> args(argv + 1, argv + argc);
  try {
    if (args.size() == 3 && args[0] == "build") return build(args[1], args[2]);
    if (args.size() == 2 && args[0] == "show") return show(args[1]);
    if (args.size() == 1 && (args[0] == "--help" || args[0] == "-h")) {
      printUsage();
      return 0;
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
  printUsage();
  return 1;
}
