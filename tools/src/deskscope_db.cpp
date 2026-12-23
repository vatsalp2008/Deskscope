// deskscope-db: builds an object database from labelled images, and shows
// what a database holds.
//
// Building from image files, rather than only by pressing keys in front of
// the camera, means the database can be rebuilt from the same pictures after
// any change to the pipeline. The images are the record; the database is
// derived from them.
//
// The shape database stores each object's shape features; the embedding
// database stores the embedding of its upright crop. Both are the same kind
// of CSV, one example per line.
//
// Usage: deskscope-db build <image folder> <db.csv> [--recogniser shape|embedding] [--model <onnx>]
//        deskscope-db show <db.csv>

#include <cstdio>
#include <exception>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "deskscope/dataset.h"
#include "deskscope/pipeline.h"
#include "deskscope/recognise.h"
#include "deskscope/recogniser.h"
#include "deskscope/shape.h"
#include "measure.h"

namespace ds = deskscope;

namespace {

const std::string kDefaultEmbeddingModel = std::string("models/") + ds::EmbeddingRecogniser::kModelFile;

void printUsage() {
  std::printf(
      "Usage: deskscope-db build <image folder> <db.csv> [--recogniser shape|embedding] [--model <onnx>]\n"
      "       deskscope-db show <db.csv>\n"
      "\n"
      "build  measures the main object in every image and stores it under its label:\n"
      "       the file name without its trailing _NN index (bell_13.png is a bell),\n"
      "       or the name of the sub-folder the image is in. Replaces db.csv.\n"
      "       --recogniser embedding stores the embedding of each object's crop\n"
      "       instead of its shape features, using --model (default %s).\n"
      "show   lists the objects in a database and how many examples each has.\n",
      kDefaultEmbeddingModel.c_str());
}

int build(const std::string& folder, const std::string& dbPath, ds::RecogniserKind kind,
          const std::string& modelPath) {
  const std::vector<ds::LabelledImage> images = ds::listLabelledImages(folder);
  if (images.empty()) {
    std::fprintf(stderr, "No labelled images in %s\n", folder.c_str());
    return 1;
  }

  // the database starts empty, so the pipeline only measures
  ds::ObjectPipeline pipeline;
  if (kind == ds::RecogniserKind::Embedding) {
    pipeline.setRecogniser(std::make_shared<ds::EmbeddingRecogniser>(modelPath));
  }
  const ds::tools::LearnSummary summary = ds::tools::learnImages(pipeline, images);

  std::printf("Measured %zu images from %s for the %s recogniser\n\n", images.size(), folder.c_str(),
              pipeline.recogniser().name());
  std::printf("  %-16s %7s %7s\n", "object", "images", "stored");
  for (const auto& [label, n] : summary.found) {
    const auto stored = summary.stored.find(label);
    std::printf("  %-16s %7d %7d\n", label.c_str(), n, stored == summary.stored.end() ? 0 : stored->second);
  }
  if (!summary.skipped.empty()) {
    std::printf("\nSkipped %zu:\n", summary.skipped.size());
    for (const std::string& s : summary.skipped) std::printf("  %s\n", s.c_str());
  }

  const ds::ObjectDB& db = *pipeline.recogniser().examples();
  if (db.empty()) {
    std::fprintf(stderr, "\nNothing measured, so %s was not written.\n", dbPath.c_str());
    return 1;
  }
  db.save(dbPath);
  std::printf("\nWrote %zu examples of %zu objects, %zu values each, to %s\n", db.size(),
              db.labels().size(), db.dimension(), dbPath.c_str());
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
    if (args.size() == 1 && (args[0] == "--help" || args[0] == "-h")) {
      printUsage();
      return 0;
    }
    if (args.size() == 2 && args[0] == "show") return show(args[1]);
    if (args.size() >= 3 && args[0] == "build") {
      ds::RecogniserKind kind = ds::RecogniserKind::Shape;
      std::string model = kDefaultEmbeddingModel;
      bool ok = true;
      for (std::size_t i = 3; i < args.size() && ok; i++) {
        const bool hasValue = i + 1 < args.size();
        if (args[i] == "--recogniser" && hasValue) {
          const std::optional<ds::RecogniserKind> k = ds::parseRecogniserKind(args[++i]);
          ok = k && *k != ds::RecogniserKind::Cnn;
          if (k) kind = *k;
          if (!ok) std::fprintf(stderr, "--recogniser takes shape or embedding; the CNN is trained in training/\n");
        } else if (args[i] == "--model" && hasValue) {
          model = args[++i];
        } else {
          std::fprintf(stderr, "Unexpected argument %s\n", args[i].c_str());
          ok = false;
        }
      }
      if (ok) return build(args[1], args[2], kind, model);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
  printUsage();
  return 1;
}
