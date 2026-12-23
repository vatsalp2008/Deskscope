// deskscope-search: "find similar" for an object. Ranks a gallery of object
// crops by how alike they are to a query, by one of the colour and texture
// features of features.h or by the image embedding, and writes the query
// and its nearest matches side by side as a picture.
//
// With --evaluate it measures how well each feature finds the same object:
// every query is a test crop of a known object, the gallery is the training
// crops, and a match counts if it is a crop of the same object. Precision at
// 1 is the share of queries whose nearest match is right; precision at 5,
// the share of right answers among the five nearest.
//
// The crops are the ones deskscope-crops writes: each object turned upright
// and squared, so the features compare objects, not where they lay.
//
// Usage: deskscope-search <query image> <gallery folder> [options]
//        deskscope-search --evaluate <test crops> <gallery folder> [options]

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "deskscope/crop.h"
#include "deskscope/dataset.h"
#include "deskscope/features.h"
#include "deskscope/onnx_model.h"
#include "deskscope/overlay.h"
#include "deskscope/pipeline.h"
#include "deskscope/recogniser.h"
#include "deskscope/retrieval.h"
#include "measure.h"

namespace ds = deskscope;
namespace fs = std::filesystem;
namespace tools = deskscope::tools;

namespace {

using Clock = std::chrono::steady_clock;

const char* const kEmbedding = "embedding";

struct Options {
  bool evaluate = false;
  std::string query, gallery;  // with --evaluate, query is the folder of test crops
  std::string feature = kEmbedding;
  std::vector<std::string> features;  // --evaluate: empty for all
  int top = 5;
  std::string out = "search.png";
  bool crop = false;
  std::string model = std::string("models/") + ds::EmbeddingRecogniser::kModelFile;
  bool coreMl = false;
  int perLabel = 20;
  std::string csv;
};

std::string featureNames() {
  std::string names = kEmbedding;
  for (const ds::FeatureKind k : ds::allFeatureKinds()) names += ", " + ds::featureKindName(k);
  return names;
}

void printUsage() {
  const Options d;
  std::printf(
      "Usage: deskscope-search <query image> <gallery folder> [options]\n"
      "       deskscope-search --evaluate <test crops> <gallery folder> [options]\n"
      "\n"
      "Ranks the gallery's images by how alike they are to the query and writes the query and\n"
      "its nearest matches as one picture. The gallery has one sub-folder of crops per object,\n"
      "as deskscope-crops writes; a match is outlined green when it is the query's object (the\n"
      "query's folder name), red when not.\n"
      "\n"
      "  --feature <f>      what to compare (default %s): %s\n"
      "  --top <n>          matches to show (default %d)\n"
      "  --out <png>        the picture (default %s)\n"
      "  --crop             the query is a whole frame: find its object and crop it first\n"
      "  --model <onnx>     the embedding network (default %s)\n"
      "  --coreml           run it on Core ML instead of the CPU\n"
      "\n"
      "--evaluate scores every feature: each test crop of an object the gallery holds is a query\n"
      "(folders of objects it does not hold are left out), and the table gives precision at 1 and\n"
      "at 5 and the time per query.\n"
      "  --features <list>  comma-separated, from the names above (default: all)\n"
      "  --per-label <n>    queries per object, evenly spaced through its crops; 0 for all\n"
      "                     (default %d)\n"
      "  --csv <file>       write the table as CSV\n",
      d.feature.c_str(), featureNames().c_str(), d.top, d.out.c_str(), d.model.c_str(), d.perLabel);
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
    } else if (a == "--evaluate") {
      o.evaluate = true;
    } else if (a == "--feature") {
      o.feature = value("--feature");
    } else if (a == "--features") {
      std::stringstream list(value("--features"));
      for (std::string f; std::getline(list, f, ',');) o.features.push_back(f);
    } else if (a == "--top") {
      o.top = std::stoi(value("--top"));
      if (o.top < 1) throw std::invalid_argument("--top needs at least 1");
    } else if (a == "--out") {
      o.out = value("--out");
    } else if (a == "--crop") {
      o.crop = true;
    } else if (a == "--model") {
      o.model = value("--model");
    } else if (a == "--coreml") {
      o.coreMl = true;
    } else if (a == "--per-label") {
      o.perLabel = std::stoi(value("--per-label"));
      if (o.perLabel < 0) throw std::invalid_argument("--per-label must not be negative");
    } else if (a == "--csv") {
      o.csv = value("--csv");
    } else if (a.rfind("--", 0) == 0) {
      throw std::invalid_argument("unknown option " + a);
    } else {
      positional.push_back(a);
    }
  }
  if (positional.size() != 2) return std::nullopt;
  o.query = positional[0];
  o.gallery = positional[1];
  const auto check = [](const std::string& f) {
    if (f != kEmbedding && !ds::featureKindFromName(f)) {
      throw std::invalid_argument("unknown feature " + f + "; the features are " + featureNames());
    }
  };
  check(o.feature);
  for (const std::string& f : o.features) check(f);
  return o;
}

std::string csvField(const std::string& s) {
  if (s.find_first_of(",\"\n") == std::string::npos) return s;
  std::string q = "\"";
  for (char c : s) q += c == '"' ? std::string("\"\"") : std::string(1, c);
  return q + "\"";
}

// ---------------------------------------------------------------------------
// Describing and ranking
// ---------------------------------------------------------------------------

// One way of describing an image, and the ranking that goes with it.
class Describer {
 public:
  Describer(const std::string& feature, const Options& o) : name_(feature) {
    if (feature == kEmbedding) {
      ds::OnnxOptions options;
      if (o.coreMl) {
        options.provider = ds::ExecutionProvider::CoreMl;
        options.coreMlCacheDir = (fs::path(o.model).parent_path() / ".coreml-cache").string();
      }
      // The same network and preprocessing as the embedding recogniser.
      model_ = std::make_unique<ds::OnnxImageModel>(o.model, ds::ImagePreprocessing{}, options);
    } else {
      kind_ = *ds::featureKindFromName(feature);
    }
  }

  const std::string& name() const { return name_; }

  std::vector<float> describe(const cv::Mat& bgr) const {
    return model_ ? model_->run(bgr) : ds::computeFeature(bgr, kind_);
  }

  // Cosine distance for the embedding, which only its direction carries; the
  // distance that belongs with a feature otherwise, standardising the
  // gallery first where the feature needs it.
  std::vector<ds::Match> rank(const std::vector<float>& query,
                              const std::vector<std::vector<float>>& gallery) const {
    return model_ ? ds::rankGallery(query, gallery, ds::Metric::Cosine)
                  : ds::rankGallery(query, gallery, kind_);
  }

 private:
  std::string name_;
  ds::FeatureKind kind_ = ds::FeatureKind::RgbHistogram;
  std::unique_ptr<ds::OnnxImageModel> model_;
};

struct Gallery {
  std::vector<ds::LabelledImage> images;
  std::vector<cv::Mat> pictures;
};

Gallery loadGallery(const std::string& folder) {
  Gallery g;
  for (const ds::LabelledImage& image : ds::listLabelledImages(folder)) {
    cv::Mat picture = cv::imread(image.path, cv::IMREAD_COLOR);
    if (picture.empty()) continue;
    g.images.push_back(image);
    g.pictures.push_back(picture);
  }
  if (g.images.empty()) throw std::runtime_error("no labelled images in " + folder);
  return g;
}

std::vector<std::vector<float>> describeAll(const Describer& d, const std::vector<cv::Mat>& pictures) {
  std::vector<std::vector<float>> out;
  out.reserve(pictures.size());
  for (const cv::Mat& p : pictures) out.push_back(d.describe(p));
  return out;
}

// ---------------------------------------------------------------------------
// One query: the picture
// ---------------------------------------------------------------------------

constexpr int kTile = 224;
constexpr int kGap = 12;
constexpr int kCaption = 46;
constexpr int kTitle = 40;
const cv::Scalar kBackground(28, 28, 28);
const cv::Scalar kWhite(255, 255, 255);
const cv::Scalar kRight(80, 200, 60);
const cv::Scalar kWrong(60, 60, 230);

// A picture scaled to fit a tile, centred on the background.
void placeTile(cv::Mat& canvas, const cv::Mat& picture, cv::Point at) {
  const double s = std::min(static_cast<double>(kTile) / picture.cols, static_cast<double>(kTile) / picture.rows);
  cv::Mat scaled;
  cv::resize(picture, scaled, cv::Size(cvRound(picture.cols * s), cvRound(picture.rows * s)), 0, 0,
             s < 1.0 ? cv::INTER_AREA : cv::INTER_LINEAR);
  const cv::Point offset(at.x + (kTile - scaled.cols) / 2, at.y + (kTile - scaled.rows) / 2);
  scaled.copyTo(canvas(cv::Rect(offset, scaled.size())));
}

cv::Mat montage(const cv::Mat& query, const std::string& queryLabel, const Gallery& gallery,
                const std::vector<ds::Match>& ranked, int top, const std::string& feature) {
  const int n = std::min(top, static_cast<int>(ranked.size()));
  const int width = kGap + (n + 1) * (kTile + kGap) + kGap;
  const int height = kTitle + kTile + kCaption + kGap;
  cv::Mat canvas(height, width, CV_8UC3, kBackground);

  char title[160];
  std::snprintf(title, sizeof(title), "Find similar by %s: the %d nearest of %zu gallery crops", feature.c_str(),
                n, gallery.images.size());
  ds::drawOutlinedText(canvas, title, cv::Point(kGap, 27), 0.65, kWhite, 1);

  // the query, a little apart from its matches
  cv::Point at(kGap, kTitle);
  placeTile(canvas, query, at);
  cv::rectangle(canvas, cv::Rect(at, cv::Size(kTile, kTile)), kWhite, 3);
  ds::drawOutlinedText(canvas, "query" + (queryLabel.empty() ? "" : ": " + queryLabel),
                       at + cv::Point(4, kTile + 20), 0.55, kWhite, 1);

  for (int i = 0; i < n; i++) {
    const ds::Match& m = ranked[static_cast<std::size_t>(i)];
    const std::string& label = gallery.images[m.index].label;
    at = cv::Point(kGap + (i + 1) * (kTile + kGap) + kGap, kTitle);
    placeTile(canvas, gallery.pictures[m.index], at);
    const bool same = !queryLabel.empty() && label == queryLabel;
    const cv::Scalar colour = queryLabel.empty() ? kWhite : same ? kRight : kWrong;
    cv::rectangle(canvas, cv::Rect(at, cv::Size(kTile, kTile)), colour, 3);
    ds::drawOutlinedText(canvas, std::to_string(i + 1) + ". " + label, at + cv::Point(4, kTile + 20), 0.55,
                         colour, 1);
    char d[48];
    std::snprintf(d, sizeof(d), "distance %.3f", m.distance);
    ds::drawOutlinedText(canvas, d, at + cv::Point(4, kTile + 40), 0.45, cv::Scalar(200, 200, 200), 1);
  }
  return canvas;
}

int searchOne(const Options& o) {
  cv::Mat query = cv::imread(o.query, cv::IMREAD_COLOR);
  if (query.empty()) throw std::runtime_error("cannot read " + o.query);
  if (o.crop) {
    const ds::ObjectPipeline pipeline;
    const tools::PrimaryMeasurement m = tools::measurePrimary(pipeline, query);
    if (m.outcome != tools::FrameOutcome::Measured) {
      throw std::runtime_error("no whole object to crop in " + o.query + " (" + tools::outcomeName(m.outcome) + ")");
    }
    query = ds::uprightCrop(query, m.detection.features);
  }
  // The query's object, if it sits in a folder named for one.
  const std::string queryLabel = fs::path(o.query).parent_path().filename().string();

  const Gallery gallery = loadGallery(o.gallery);
  const Describer d(o.feature, o);
  const std::vector<std::vector<float>> described = describeAll(d, gallery.pictures);
  const std::vector<ds::Match> ranked = d.rank(d.describe(query), described);

  bool known = false;
  for (const ds::LabelledImage& image : gallery.images) known = known || image.label == queryLabel;
  std::printf("Query %s%s; gallery %s, %zu images; by %s\n\n", o.query.c_str(),
              known ? (" (" + queryLabel + ")").c_str() : "", o.gallery.c_str(), gallery.images.size(),
              d.name().c_str());
  const int n = std::min(o.top, static_cast<int>(ranked.size()));
  for (int i = 0; i < n; i++) {
    const ds::Match& m = ranked[static_cast<std::size_t>(i)];
    std::printf("  %2d. %-16s %8.4f  %s\n", i + 1, gallery.images[m.index].label.c_str(), m.distance,
                gallery.images[m.index].path.c_str());
  }

  if (fs::path(o.out).has_parent_path()) fs::create_directories(fs::path(o.out).parent_path());
  if (!cv::imwrite(o.out, montage(query, known ? queryLabel : "", gallery, ranked, o.top, d.name()))) {
    throw std::runtime_error("cannot write " + o.out);
  }
  std::printf("\nWrote %s\n", o.out.c_str());
  return 0;
}

// ---------------------------------------------------------------------------
// --evaluate
// ---------------------------------------------------------------------------

struct Score {
  std::string feature;
  int queries = 0;
  double atOne = 0.0, atFive = 0.0;  // sums over the queries
  double ms = 0.0;                   // describing and ranking, over the queries
};

int evaluate(const Options& o) {
  const Gallery gallery = loadGallery(o.gallery);
  std::map<std::string, int> galleryCounts;
  for (const ds::LabelledImage& image : gallery.images) galleryCounts[image.label]++;

  // The queries: test crops of objects the gallery holds, evenly spaced
  // through each object's recording so they cover all of it.
  std::map<std::string, std::vector<std::string>> byLabel;
  for (const ds::LabelledImage& image : ds::listLabelledImages(o.query)) byLabel[image.label].push_back(image.path);
  std::vector<ds::LabelledImage> queries;
  std::vector<std::string> leftOut;
  for (const auto& [label, paths] : byLabel) {
    if (!galleryCounts.count(label)) {
      leftOut.push_back(label);
      continue;
    }
    const std::size_t n = o.perLabel == 0 ? paths.size() : std::min(paths.size(), static_cast<std::size_t>(o.perLabel));
    for (std::size_t k = 0; k < n; k++) queries.push_back({paths[k * paths.size() / n], label});
  }
  if (queries.empty()) throw std::runtime_error("no test crops of objects in the gallery under " + o.query);
  std::vector<cv::Mat> pictures;
  for (const ds::LabelledImage& q : queries) {
    pictures.push_back(cv::imread(q.path, cv::IMREAD_COLOR));
    if (pictures.back().empty()) throw std::runtime_error("cannot read " + q.path);
  }

  // What a ranking in random order would score: the share of the gallery
  // that is the query's object, averaged over the queries.
  double chance = 0.0;
  for (const ds::LabelledImage& q : queries) {
    chance += static_cast<double>(galleryCounts[q.label]) / static_cast<double>(gallery.images.size());
  }
  chance /= static_cast<double>(queries.size());

  std::vector<std::string> names = o.features;
  if (names.empty()) {
    names.push_back(kEmbedding);
    for (const ds::FeatureKind k : ds::allFeatureKinds()) names.push_back(ds::featureKindName(k));
  }

  std::vector<Score> scores;
  std::vector<std::string> unavailable;
  for (const std::string& name : names) {
    std::unique_ptr<Describer> d;
    try {
      d = std::make_unique<Describer>(name, o);
    } catch (const std::exception& e) {
      unavailable.push_back(name + ": " + e.what());
      continue;
    }
    const std::vector<std::vector<float>> described = describeAll(*d, gallery.pictures);
    Score s;
    s.feature = name;
    for (std::size_t i = 0; i < queries.size(); i++) {
      const auto start = Clock::now();
      const std::vector<ds::Match> ranked = d->rank(d->describe(pictures[i]), described);
      s.ms += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
      const std::size_t five = std::min<std::size_t>(5, ranked.size());
      int right = 0;
      for (std::size_t r = 0; r < five; r++) right += gallery.images[ranked[r].index].label == queries[i].label;
      s.atOne += gallery.images[ranked[0].index].label == queries[i].label ? 1.0 : 0.0;
      s.atFive += static_cast<double>(right) / static_cast<double>(five);
      s.queries++;
    }
    scores.push_back(s);
    std::printf("  %-12s done\n", name.c_str());
  }
  std::sort(scores.begin(), scores.end(), [](const Score& a, const Score& b) {
    return a.atOne != b.atOne ? a.atOne > b.atOne : a.atFive > b.atFive;
  });

  std::printf("\nQueries     %s: %zu crops of %zu objects, ", o.query.c_str(), queries.size(),
              byLabel.size() - leftOut.size());
  if (o.perLabel == 0) {
    std::printf("all of them\n");
  } else {
    std::printf("up to %d per object, evenly spaced through its crops\n", o.perLabel);
  }
  if (!leftOut.empty()) {
    std::string list;
    for (const std::string& l : leftOut) list += (list.empty() ? "" : ", ") + l;
    std::printf("            left out, not in the gallery: %s\n", list.c_str());
  }
  std::printf("Gallery     %s: %zu crops of %zu objects\n", o.gallery.c_str(), gallery.images.size(),
              galleryCounts.size());
  for (const std::string& u : unavailable) std::printf("Unavailable %s\n", u.c_str());

  std::printf("\n  %-12s %9s %9s %10s\n", "feature", "P@1", "P@5", "ms/query");
  for (const Score& s : scores) {
    std::printf("  %-12s %8.1f%% %8.1f%% %10.2f\n", s.feature.c_str(), 100.0 * s.atOne / s.queries,
                100.0 * s.atFive / s.queries, s.ms / s.queries);
  }
  std::printf("  %-12s %8.1f%% %8.1f%%\n", "chance", 100.0 * chance, 100.0 * chance);
  std::printf(
      "\n  P@1: the nearest match is the query's object. P@5: the share of the five nearest that are.\n"
      "  ms/query: describing the query and ranking the gallery. chance: a ranking in random order.\n");

  if (!o.csv.empty()) {
    std::ofstream out(o.csv);
    if (!out) throw std::runtime_error("cannot write " + o.csv);
    out << "feature,queries,precision_at_1,precision_at_5,ms_per_query\n";
    for (const Score& s : scores) {
      char line[160];
      std::snprintf(line, sizeof(line), ",%d,%.4f,%.4f,%.3f\n", s.queries, s.atOne / s.queries, s.atFive / s.queries,
                    s.ms / s.queries);
      out << csvField(s.feature) << line;
    }
    char line[96];
    std::snprintf(line, sizeof(line), "chance,%zu,%.4f,%.4f,\n", queries.size(), chance, chance);
    out << line;
    std::printf("\n  Written to %s\n", o.csv.c_str());
  }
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
    return o->evaluate ? evaluate(*o) : searchOne(*o);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "deskscope-search: %s\n", e.what());
    return 1;
  }
}
