// deskscope-eval: scores a recogniser against a labelled test set, or
// compares all three on it.
//
// The test folder holds one sub-folder per object, named for its label: the
// layout a recording is kept in, so the test set labels itself as it is
// captured. A sub-folder named unknown_<anything> holds an object that was
// deliberately never learned. Those frames are scored on whether the
// system declines to name them, not on a label.
//
// Every frame is scored, not a chosen few. Frames whose object runs off the
// edge of the image are counted and set aside: they are the frames where a
// hand was still on the object, and scoring them would measure how the
// frames were captured rather than the recogniser.
//
// Each frame is segmented once and every recogniser being scored names the
// same region, so differences between them come from the recognisers alone.
//
// Usage: deskscope-eval [<db>] <test folder> [options]; --help lists them.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>

#include "deskscope/dataset.h"
#include "deskscope/pipeline.h"
#include "deskscope/recognise.h"
#include "deskscope/recogniser.h"
#include "measure.h"

namespace ds = deskscope;
namespace tools = deskscope::tools;

namespace {

using Clock = std::chrono::steady_clock;

const char* const kUnknown = "unknown";

const std::vector<ds::RecogniserKind> kAllKinds = {
    ds::RecogniserKind::Shape, ds::RecogniserKind::Embedding, ds::RecogniserKind::Cnn};

struct Options {
  std::string testPath;
  ds::RecogniserKind recogniser = ds::RecogniserKind::Shape;
  bool compare = false;
  std::string compareCsvPath;

  std::string dbPath;          // shape database
  std::string embeddingsPath;  // embedding database
  std::string trainPath;       // labelled stills to build either from
  std::string embeddingModel = std::string("models/") + ds::EmbeddingRecogniser::kModelFile;
  std::string cnnModel = std::string("models/") + ds::CnnRecogniser::kModelFile;
  std::string cnnLabels;       // empty: beside the model
  bool coreMl = false;

  std::optional<double> threshold;
  int knn = 0;  // 0: nearest neighbour
  std::string csvPath;
  bool sweep = false;
  std::string sweepCsvPath;
};

void printUsage() {
  std::printf(
      "Usage: deskscope-eval [<db>] <test folder> [options]\n"
      "\n"
      "The test folder has one sub-folder of frames per object, named for its label.\n"
      "Sub-folders named unknown_* hold objects that were never learned.\n"
      "<db> is the database of the recogniser scored: shape (--db) or embedding (--embeddings).\n"
      "\n"
      "Recogniser:\n"
      "  --recogniser <r>    shape (default), embedding or cnn\n"
      "  --compare           score all three and print one table\n"
      "  --compare-csv <f>   write that table as CSV (implies --compare)\n"
      "\n"
      "What they know:\n"
      "  --db <file>         the shape database\n"
      "  --embeddings <file> the embedding database\n"
      "  --train <folder>    labelled stills to build either database from, when not given\n"
      "  --embedding-model <file>  (default %s)\n"
      "  --cnn-model <file>  (default %s)\n"
      "  --cnn-labels <file> (default: beside the model, .labels.txt)\n"
      "  --coreml            run the networks on Core ML instead of the CPU\n"
      "\n"
      "Scoring:\n"
      "  --threshold <t>     the unknown-object threshold, in the recogniser's units (default:\n"
      "                      shape %.2f category radii, embedding %.2f cosine distance,\n"
      "                      cnn %.2f top probability)\n"
      "  --knn <k>           shape: vote among the k nearest examples (default: nearest one)\n"
      "  --csv <file>        write the confusion matrix as CSV\n"
      "  --sweep             also try a range of thresholds and suggest one\n"
      "  --sweep-csv <file>  write the sweep as CSV (implies --sweep)\n",
      Options{}.embeddingModel.c_str(), Options{}.cnnModel.c_str(),
      ds::ShapeRecogniser::kDefaultThreshold, ds::EmbeddingRecogniser::kDefaultThreshold,
      ds::CnnRecogniser::kDefaultThreshold);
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
    } else if (a == "--recogniser") {
      const std::string name = value("--recogniser");
      const std::optional<ds::RecogniserKind> kind = ds::parseRecogniserKind(name);
      if (!kind) throw std::invalid_argument("--recogniser takes shape, embedding or cnn, not " + name);
      o.recogniser = *kind;
    } else if (a == "--compare") {
      o.compare = true;
    } else if (a == "--compare-csv") {
      o.compareCsvPath = value("--compare-csv");
      o.compare = true;
    } else if (a == "--db") {
      o.dbPath = value("--db");
    } else if (a == "--embeddings") {
      o.embeddingsPath = value("--embeddings");
    } else if (a == "--train") {
      o.trainPath = value("--train");
    } else if (a == "--embedding-model") {
      o.embeddingModel = value("--embedding-model");
    } else if (a == "--cnn-model") {
      o.cnnModel = value("--cnn-model");
    } else if (a == "--cnn-labels") {
      o.cnnLabels = value("--cnn-labels");
    } else if (a == "--coreml") {
      o.coreMl = true;
    } else if (a == "--threshold") {
      o.threshold = std::stod(value("--threshold"));
    } else if (a == "--knn") {
      o.knn = std::stoi(value("--knn"));
      if (o.knn < 1) throw std::invalid_argument("--knn needs a positive k");
    } else if (a == "--csv") {
      o.csvPath = value("--csv");
    } else if (a == "--sweep") {
      o.sweep = true;
    } else if (a == "--sweep-csv") {
      o.sweepCsvPath = value("--sweep-csv");
      o.sweep = true;
    } else if (a.rfind("--", 0) == 0) {
      throw std::invalid_argument("unknown option " + a);
    } else {
      positional.push_back(a);
    }
  }
  if (positional.empty() || positional.size() > 2) return std::nullopt;
  o.testPath = positional.back();
  if (positional.size() == 2) {
    if (!o.compare && o.recogniser == ds::RecogniserKind::Embedding) {
      o.embeddingsPath = positional[0];
    } else if (!o.compare && o.recogniser == ds::RecogniserKind::Cnn) {
      throw std::invalid_argument("the CNN has no database; give its model with --cnn-model");
    } else {
      o.dbPath = positional[0];
    }
  }
  if (o.compare && o.threshold) {
    throw std::invalid_argument("--threshold sets one recogniser's threshold; --compare uses each one's own");
  }
  if (o.compare && (!o.csvPath.empty() || o.sweep)) {
    throw std::invalid_argument("--csv and --sweep score one recogniser; leave out --compare");
  }
  return o;
}

bool isNovelFolder(const std::string& label) {
  return label == kUnknown || label.rfind("unknown_", 0) == 0;
}

double percent(int n, int of) { return of ? 100.0 * n / of : 0.0; }

std::string shorten(const std::string& s, std::size_t n) { return s.size() <= n ? s : s.substr(0, n); }

// A CSV field, quoted if it holds a comma or a quote. Folder names may.
std::string csvField(const std::string& s) {
  if (s.find_first_of(",\"\n") == std::string::npos) return s;
  std::string q = "\"";
  for (char c : s) q += c == '"' ? std::string("\"\"") : std::string(1, c);
  return q + "\"";
}

// ---------------------------------------------------------------------------
// Scoring
// ---------------------------------------------------------------------------

// One scored frame: the classifier's answer and the score that decides
// whether it is given. Kept per frame so a threshold sweep needs no second
// pass over the images.
struct Scored {
  std::string truth;
  bool novel = false;
  std::string predicted;
  double score = 0.0;
};

// The rates that trade off against each other as the threshold moves.
struct Rates {
  int known = 0, knownRejected = 0, correct = 0, rawCorrect = 0;
  int novel = 0, novelRejected = 0;

  double accuracy() const { return known ? static_cast<double>(correct) / known : 0.0; }
  double rawAccuracy() const { return known ? static_cast<double>(rawCorrect) / known : 0.0; }
  double falseRejection() const { return known ? static_cast<double>(knownRejected) / known : 0.0; }
  double unknownRejection() const { return novel ? static_cast<double>(novelRejected) / novel : 0.0; }
};

// One recogniser being scored, and everything it said.
struct Run {
  std::shared_ptr<ds::Recogniser> recogniser;
  std::string source;  // what it knows, for the header
  std::vector<Scored> frames;
  double seconds = 0.0;  // spent naming, over every scored frame

  const ds::ThresholdScale& scale() const { return recogniser->scale(); }
  double threshold() const { return recogniser->threshold(); }

  std::string answerAt(const Scored& f, double t) const {
    return scale().unknown(f.score, t) ? kUnknown : f.predicted;
  }

  Rates ratesAt(double t) const {
    Rates r;
    for (const Scored& f : frames) {
      const bool rejected = scale().unknown(f.score, t);
      if (f.novel) {
        r.novel++;
        if (rejected) r.novelRejected++;
      } else {
        r.known++;
        if (rejected) r.knownRejected++;
        if (f.predicted == f.truth) r.rawCorrect++;
        if (!rejected && f.predicted == f.truth) r.correct++;
      }
    }
    return r;
  }

  double msPerFrame() const { return frames.empty() ? 0.0 : 1000.0 * seconds / frames.size(); }

  // The threshold where the two kinds of mistake balance: the share of
  // unknown frames accepted as something known equals the share of known
  // frames rejected. Ties go to the lower total error, then to the stricter
  // threshold.
  std::optional<double> balancedThreshold() const {
    std::optional<double> best;
    double bestGap = 0.0, bestTotal = 0.0;
    std::vector<double> sweep = scale().sweep();
    // stricter first: low thresholds on a novelty, high ones on a probability
    if (!scale().unknownAbove) std::reverse(sweep.begin(), sweep.end());
    for (const double t : sweep) {
      const Rates r = ratesAt(t);
      if (r.known == 0 || r.novel == 0) return std::nullopt;
      const double missed = 1.0 - r.unknownRejection();
      const double gap = std::fabs(missed - r.falseRejection());
      const double total = missed + r.falseRejection();
      if (!best || gap < bestGap - 1e-12 ||
          (std::fabs(gap - bestGap) <= 1e-12 && total < bestTotal - 1e-12)) {
        best = t;
        bestGap = gap;
        bestTotal = total;
      }
    }
    return best;
  }
};

// "2.50 radii", "0.50 probability"
std::string describeThreshold(const ds::ThresholdScale& scale, double t) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.2f %s", t, scale.unit);
  return buf;
}

// The rule in words, for the header.
std::string describeRule(const ds::Recogniser& r) {
  const ds::ThresholdScale& s = r.scale();
  if (s.unknownAbove) return "unknown beyond " + describeThreshold(s, r.threshold());
  char buf[64];
  std::snprintf(buf, sizeof(buf), "unknown when the top probability is below %.2f", r.threshold());
  return buf;
}

struct FolderCounts {
  int frames = 0, scored = 0, cutOff = 0, noObject = 0, unreadable = 0;
};

// ---------------------------------------------------------------------------
// Building the recognisers
// ---------------------------------------------------------------------------

std::string examplesSummary(const ds::ObjectDB& db) {
  return std::to_string(db.size()) + " examples of " + std::to_string(db.labels().size()) + " objects";
}

// Teaches r every labelled still in folder and says what it learned.
std::string learnFrom(const std::shared_ptr<ds::Recogniser>& r, const std::string& folder) {
  const std::vector<ds::LabelledImage> images = ds::listLabelledImages(folder);
  ds::ObjectPipeline pipeline;
  pipeline.setRecogniser(r);
  const tools::LearnSummary summary = tools::learnImages(pipeline, images);
  std::string s = "built from " + folder + ": " + examplesSummary(*r->examples());
  if (!summary.skipped.empty()) s += ", " + std::to_string(summary.skipped.size()) + " stills skipped";
  return s;
}

ds::OnnxOptions onnxOptions(const Options& o) {
  ds::OnnxOptions options;
  if (o.coreMl) {
    options.provider = ds::ExecutionProvider::CoreMl;
    options.coreMlCacheDir = "models/.coreml-cache";
  }
  return options;
}

const char* providerName(const ds::Recogniser& r) {
  if (const auto* e = dynamic_cast<const ds::EmbeddingRecogniser*>(&r)) {
    return ds::executionProviderName(e->provider());
  }
  if (const auto* c = dynamic_cast<const ds::CnnRecogniser*>(&r)) {
    return ds::executionProviderName(c->provider());
  }
  return "";
}

// Builds one recogniser as the options describe. Throws if it cannot be
// built, with the reason.
Run makeRun(ds::RecogniserKind kind, const Options& o) {
  Run run;
  switch (kind) {
    case ds::RecogniserKind::Shape: {
      ds::ShapeSettings settings;
      settings.useKnn = o.knn > 0;
      if (o.knn > 0) settings.k = o.knn;
      if (!o.dbPath.empty()) {
        auto r = std::make_shared<ds::ShapeRecogniser>(ds::ObjectDB::load(o.dbPath), settings);
        run.source = o.dbPath + ": " + examplesSummary(r->database());
        run.recogniser = r;
      } else if (!o.trainPath.empty()) {
        run.recogniser = std::make_shared<ds::ShapeRecogniser>(ds::ObjectDB{}, settings);
        run.source = learnFrom(run.recogniser, o.trainPath);
      } else {
        throw std::invalid_argument("the shape recogniser needs a database (--db) or stills (--train)");
      }
      run.source += settings.useKnn ? "; vote among the " + std::to_string(settings.k) + " nearest"
                                    : "; nearest neighbour";
      break;
    }
    case ds::RecogniserKind::Embedding: {
      if (o.embeddingsPath.empty() && o.trainPath.empty()) {
        throw std::invalid_argument(
            "the embedding recogniser needs a database (--embeddings) or stills (--train)");
      }
      ds::ObjectDB stored;
      if (!o.embeddingsPath.empty()) stored = ds::ObjectDB::load(o.embeddingsPath);
      run.recogniser = std::make_shared<ds::EmbeddingRecogniser>(o.embeddingModel, std::move(stored),
                                                                 onnxOptions(o));
      run.source = o.embeddingsPath.empty() ? learnFrom(run.recogniser, o.trainPath)
                                            : o.embeddingsPath + ": " + examplesSummary(*run.recogniser->examples());
      run.source += std::string("; ResNet18 on ") + providerName(*run.recogniser);
      break;
    }
    case ds::RecogniserKind::Cnn: {
      run.recogniser = std::make_shared<ds::CnnRecogniser>(o.cnnModel, o.cnnLabels, onnxOptions(o));
      run.source = o.cnnModel + ": " + std::to_string(run.recogniser->labels().size()) + " objects; on " +
                   providerName(*run.recogniser);
      break;
    }
  }
  if (o.threshold) run.recogniser->setThreshold(*o.threshold);
  if (!run.recogniser->ready()) throw std::invalid_argument(std::string("the ") + run.recogniser->name() + " recogniser knows nothing");
  return run;
}

// ---------------------------------------------------------------------------
// Output
// ---------------------------------------------------------------------------

struct TestSet {
  std::string path;
  std::size_t images = 0;
  std::map<std::string, FolderCounts> folders;
  std::vector<std::string> knownFolders, novelFolders;
  double measureSeconds = 0.0;  // segmenting and measuring, over every readable frame
  int measured = 0;             // readable frames
};

void printSetAside(const TestSet& set) {
  bool anyUnreadable = false;
  for (const auto& [label, c] : set.folders) anyUnreadable = anyUnreadable || c.unreadable > 0;
  std::printf("\nFrames, and those set aside\n\n");
  std::printf("  %-18s %7s %7s %8s %10s%s\n", "folder", "frames", "scored", "cut off", "no object",
              anyUnreadable ? " unreadable" : "");
  FolderCounts all;
  for (const auto& [label, c] : set.folders) {
    std::printf("  %-18s %7d %7d %8d %10d", shorten(label, 18).c_str(), c.frames, c.scored, c.cutOff, c.noObject);
    if (anyUnreadable) std::printf(" %10d", c.unreadable);
    std::printf("\n");
    all.frames += c.frames;
    all.scored += c.scored;
    all.cutOff += c.cutOff;
    all.noObject += c.noObject;
    all.unreadable += c.unreadable;
  }
  std::printf("  %-18s %7d %7d %8d %10d", "all", all.frames, all.scored, all.cutOff, all.noObject);
  if (anyUnreadable) std::printf(" %10d", all.unreadable);
  std::printf("\n");
}

void writeConfusionCsv(const std::string& path, const std::vector<std::string>& rows,
                       const std::vector<std::string>& cols,
                       std::map<std::string, std::map<std::string, int>>& counts) {
  std::ofstream out(path);
  if (!out) throw std::runtime_error("cannot write " + path);
  out << "truth";
  for (const std::string& c : cols) out << ',' << csvField(c);
  out << '\n';
  for (const std::string& r : rows) {
    out << csvField(r);
    for (const std::string& c : cols) out << ',' << counts[r][c];
    out << '\n';
  }
}

// The answer each never-learned folder is most often given, as "label (n)".
std::string mostOftenTakenFor(std::map<std::string, int>& answers) {
  std::string takenFor = "-";
  int most = 0;
  for (const auto& [answer, n] : answers) {
    if (answer != kUnknown && n > most) {
      most = n;
      takenFor = answer + " (" + std::to_string(n) + ")";
    }
  }
  return takenFor;
}

// Everything measured about one recogniser.
void printDetails(const Run& run, const TestSet& set, const Options& o) {
  const ds::Recogniser& rec = *run.recogniser;
  const double t = run.threshold();
  const std::string at = describeThreshold(run.scale(), t);
  std::vector<std::string> known = rec.labels();
  std::sort(known.begin(), known.end());
  const std::set<std::string> knownSet(known.begin(), known.end());

  std::printf("Recogniser  %s: %s\n", rec.name(), run.source.c_str());
  std::printf("Test set    %s: %zu frames, %zu learned objects and %zu never learned\n", set.path.c_str(),
              set.images, set.knownFolders.size(), set.novelFolders.size());
  std::printf("Rule        %s\n", describeRule(rec).c_str());
  std::printf("Time        %.1f ms a frame to segment and measure, %.2f ms to recognise\n",
              set.measured ? 1000.0 * set.measureSeconds / set.measured : 0.0, run.msPerFrame());
  for (const std::string& f : set.knownFolders) {
    if (!knownSet.count(f)) std::printf("Warning     '%s' is not a label it knows, so it cannot be named\n", f.c_str());
  }

  printSetAside(set);

  std::map<std::string, std::map<std::string, int>> counts;  // truth -> answer -> frames
  for (const Scored& f : run.frames) counts[f.truth][run.answerAt(f, t)]++;
  std::vector<std::string> cols = known;
  cols.push_back(kUnknown);

  // ---- learned objects ----
  const Rates rates = run.ratesAt(t);
  if (!set.knownFolders.empty()) {
    std::printf("\nLearned objects at threshold %s\n\n", at.c_str());
    std::printf("  %-18s %7s %8s %9s %9s\n", "object", "scored", "correct", "rejected", "accuracy");
    for (const std::string& label : set.knownFolders) {
      const int scored = set.folders.at(label).scored;
      const int correct = counts[label][label];
      const int rejected = counts[label][kUnknown];
      std::printf("  %-18s %7d %8d %9d %8.1f%%\n", shorten(label, 18).c_str(), scored, correct, rejected,
                  percent(correct, scored));
    }
    std::printf("  %-18s %7d %8d %9d %8.1f%%\n", "all", rates.known, rates.correct, rates.knownRejected,
                100.0 * rates.accuracy());
    std::printf("\n  The classifier alone, before the unknown test: %.1f%% (%d of %d)\n",
                100.0 * rates.rawAccuracy(), rates.rawCorrect, rates.known);
  }

  // ---- confusion matrix ----
  std::printf("\nConfusion matrix at threshold %s (rows: truth, columns: answer)\n\n  %-16s", at.c_str(), "");
  for (const std::string& c : cols) std::printf(" %7s", shorten(c, 7).c_str());
  std::printf("\n");
  const auto printRow = [&](const std::string& label) {
    std::printf("  %-16s", shorten(label, 16).c_str());
    for (const std::string& c : cols) {
      const int n = counts[label][c];
      if (n) {
        std::printf(" %7d", n);
      } else {
        std::printf(" %7s", ".");
      }
    }
    std::printf("\n");
  };
  for (const std::string& label : set.knownFolders) printRow(label);
  if (!set.novelFolders.empty() && !set.knownFolders.empty()) std::printf("\n");
  for (const std::string& label : set.novelFolders) printRow(label);

  if (!o.csvPath.empty()) {
    std::vector<std::string> rows = set.knownFolders;
    rows.insert(rows.end(), set.novelFolders.begin(), set.novelFolders.end());
    writeConfusionCsv(o.csvPath, rows, cols, counts);
    std::printf("\n  Written to %s\n", o.csvPath.c_str());
  }

  // ---- never-learned objects ----
  if (!set.novelFolders.empty()) {
    std::printf("\nNever-learned objects at threshold %s\n\n", at.c_str());
    std::printf("  %-18s %7s %9s  %s\n", "folder", "scored", "rejected", "most often taken for");
    for (const std::string& label : set.novelFolders) {
      const int scored = set.folders.at(label).scored;
      std::printf("  %-18s %7d %8.1f%%  %s\n", shorten(label, 18).c_str(), scored,
                  percent(counts[label][kUnknown], scored), mostOftenTakenFor(counts[label]).c_str());
    }
    std::printf("  %-18s %7d %8.1f%%\n", "all", rates.novel, 100.0 * rates.unknownRejection());
  }

  // ---- the two rates ----
  std::printf("\nUnknown-object detection at threshold %s\n\n", at.c_str());
  std::printf("  unknown frames rejected         %6.1f%%  (%d of %d)\n", 100.0 * rates.unknownRejection(),
              rates.novelRejected, rates.novel);
  std::printf("  known frames wrongly rejected   %6.1f%%  (%d of %d)\n", 100.0 * rates.falseRejection(),
              rates.knownRejected, rates.known);

  if (!o.sweep) return;

  // ---- sweep ----
  const ds::ThresholdScale& scale = run.scale();
  const std::optional<double> balanced = run.balancedThreshold();
  std::printf("\nThreshold sweep (%s; unknown %s the threshold)\n\n", scale.unit,
              scale.unknownAbove ? "above" : "below");
  std::printf("  %9s %17s %15s %9s\n", "threshold", "unknown rejected", "known rejected", "accuracy");

  // every other step up to a dozen rows, on the sweep's grid, plus the
  // current and suggested thresholds
  const double perUnit = std::round(1.0 / scale.resolution);
  std::set<double> shown;
  for (int i = 1; i <= 12; i++) {
    const double v = std::round(2.0 * i * scale.step * perUnit) / perUnit;
    if (v <= scale.limit + 1e-9) shown.insert(v);
  }
  shown.insert(t);
  if (balanced) shown.insert(*balanced);
  for (const double v : shown) {
    const Rates r = run.ratesAt(v);
    std::string note;
    if (v == t) note = "  current";
    if (balanced && v == *balanced) note += "  balanced";
    std::printf("  %9.2f %16.1f%% %14.1f%% %8.1f%%%s\n", v, 100.0 * r.unknownRejection(),
                100.0 * r.falseRejection(), 100.0 * r.accuracy(), note.c_str());
  }

  if (balanced) {
    const Rates r = run.ratesAt(*balanced);
    std::printf(
        "\n  Suggested threshold %.2f: %.1f%% of unknown frames are accepted as something known\n"
        "  and %.1f%% of known frames are rejected, the point where the two mistakes balance.\n",
        *balanced, 100.0 * (1.0 - r.unknownRejection()), 100.0 * r.falseRejection());
  } else {
    std::printf("\n  No suggestion: that needs frames of both learned and never-learned objects.\n");
  }

  if (!o.sweepCsvPath.empty()) {
    std::ofstream out(o.sweepCsvPath);
    if (!out) throw std::runtime_error("cannot write " + o.sweepCsvPath);
    out << "threshold,unknown_rejected,known_rejected,accuracy\n";
    for (const double v : scale.sweep()) {
      const Rates r = run.ratesAt(v);
      char line[128];
      std::snprintf(line, sizeof(line), "%.2f,%.4f,%.4f,%.4f\n", v, r.unknownRejection(),
                    r.falseRejection(), r.accuracy());
      out << line;
    }
    std::printf("\n  Sweep written to %s\n", o.sweepCsvPath.c_str());
  }
}

// The side-by-side comparison.
void printComparison(const std::vector<Run>& runs, const std::vector<std::string>& unavailable,
                     const TestSet& set, const Options& o) {
  std::printf("Test set    %s: %zu frames, %zu learned objects and %zu never learned\n", set.path.c_str(),
              set.images, set.knownFolders.size(), set.novelFolders.size());
  std::printf("Segmenting and measuring, shared by all: %.1f ms a frame\n\nRecognisers\n\n",
              set.measured ? 1000.0 * set.measureSeconds / set.measured : 0.0);
  for (const Run& run : runs) {
    std::printf("  %-10s %s\n", run.recogniser->name(), run.source.c_str());
  }
  for (const std::string& u : unavailable) std::printf("  %s\n", u.c_str());

  printSetAside(set);

  struct Row {
    std::string name;
    Rates atDefault, atSuggested;
    double threshold = 0.0;
    std::optional<double> suggested;
    std::string unit;
    double ms = 0.0;
  };
  std::vector<Row> rows;
  for (const Run& run : runs) {
    Row row;
    row.name = run.recogniser->name();
    row.threshold = run.threshold();
    row.atDefault = run.ratesAt(row.threshold);
    row.suggested = run.balancedThreshold();
    if (row.suggested) row.atSuggested = run.ratesAt(*row.suggested);
    row.unit = run.scale().unit;
    row.ms = run.msPerFrame();
    rows.push_back(row);
  }

  const int known = rows.empty() ? 0 : rows[0].atDefault.known;
  const int novel = rows.empty() ? 0 : rows[0].atDefault.novel;
  std::printf("\nComparison on %d frames of learned objects and %d of never-learned ones\n\n", known, novel);
  std::printf("  %-18s | %-44s | %s\n", "", "at the default threshold", "at the suggested threshold");
  std::printf("  %-10s %7s | %-17s %8s %8s %8s | %-17s %8s %8s %8s | %9s\n", "recogniser", "top-1",
              "threshold", "accuracy", "unknown", "known", "threshold", "accuracy", "unknown", "known",
              "ms/frame");
  for (const Row& r : rows) {
    char def[32], sug[32] = "-";
    std::snprintf(def, sizeof(def), "%.2f %s", r.threshold, r.unit.c_str());
    if (r.suggested) std::snprintf(sug, sizeof(sug), "%.2f %s", *r.suggested, r.unit.c_str());
    std::printf("  %-10s %6.1f%% | %-17s %7.1f%% %7.1f%% %7.1f%% | %-17s %7.1f%% %7.1f%% %7.1f%% | %9.2f\n",
                r.name.c_str(), 100.0 * r.atDefault.rawAccuracy(), def, 100.0 * r.atDefault.accuracy(),
                100.0 * r.atDefault.unknownRejection(), 100.0 * r.atDefault.falseRejection(), sug,
                100.0 * r.atSuggested.accuracy(), 100.0 * r.atSuggested.unknownRejection(),
                100.0 * r.atSuggested.falseRejection(), r.ms);
  }
  std::printf(
      "\n  top-1: the classifier alone, before the unknown test. accuracy: named correctly and not\n"
      "  rejected. unknown: never-learned frames rejected. known: learned frames wrongly rejected.\n"
      "  suggested: where the two mistakes balance (--sweep). ms/frame: recognising one object,\n"
      "  after segmenting.\n");

  // ---- per object ----
  std::vector<std::map<std::string, std::map<std::string, int>>> counts(runs.size());
  for (std::size_t i = 0; i < runs.size(); i++) {
    for (const Scored& f : runs[i].frames) counts[i][f.truth][runs[i].answerAt(f, runs[i].threshold())]++;
  }
  std::printf("\nLearned objects named correctly, at each default threshold\n\n  %-18s", "object");
  for (const Run& run : runs) std::printf(" %10s", run.recogniser->name());
  std::printf("\n");
  for (const std::string& label : set.knownFolders) {
    std::printf("  %-18s", shorten(label, 18).c_str());
    for (std::size_t i = 0; i < runs.size(); i++) {
      std::printf(" %9.1f%%", percent(counts[i][label][label], set.folders.at(label).scored));
    }
    std::printf("\n");
  }

  if (!set.novelFolders.empty()) {
    std::printf("\nNever-learned objects rejected, and what they are most often taken for\n\n  %-18s", "folder");
    for (const Run& run : runs) std::printf("  %-22s", run.recogniser->name());
    std::printf("\n");
    for (const std::string& label : set.novelFolders) {
      std::printf("  %-18s", shorten(label, 18).c_str());
      for (std::size_t i = 0; i < runs.size(); i++) {
        char cell[64];
        std::snprintf(cell, sizeof(cell), "%5.1f%%  %s", percent(counts[i][label][kUnknown], set.folders.at(label).scored),
                      mostOftenTakenFor(counts[i][label]).c_str());
        std::printf("  %-22s", cell);
      }
      std::printf("\n");
    }
  }

  if (!o.compareCsvPath.empty()) {
    std::ofstream out(o.compareCsvPath);
    if (!out) throw std::runtime_error("cannot write " + o.compareCsvPath);
    out << "recogniser,unit,top1_accuracy,default_threshold,accuracy,unknown_rejected,known_rejected,"
           "suggested_threshold,accuracy_suggested,unknown_rejected_suggested,known_rejected_suggested,"
           "ms_per_frame\n";
    for (const Row& r : rows) {
      char line[512];
      std::snprintf(line, sizeof(line), "%s,%s,%.4f,%.2f,%.4f,%.4f,%.4f,", r.name.c_str(), r.unit.c_str(),
                    r.atDefault.rawAccuracy(), r.threshold, r.atDefault.accuracy(),
                    r.atDefault.unknownRejection(), r.atDefault.falseRejection());
      out << line;
      if (r.suggested) {
        std::snprintf(line, sizeof(line), "%.2f,%.4f,%.4f,%.4f,", *r.suggested, r.atSuggested.accuracy(),
                      r.atSuggested.unknownRejection(), r.atSuggested.falseRejection());
      } else {
        std::snprintf(line, sizeof(line), ",,,,");
      }
      out << line;
      std::snprintf(line, sizeof(line), "%.3f\n", r.ms);
      out << line;
    }
    std::printf("\n  Written to %s\n", o.compareCsvPath.c_str());
  }
}

int run(const Options& o) {
  // ---- the recognisers ----
  std::vector<Run> runs;
  std::vector<std::string> unavailable;
  if (o.compare) {
    for (const ds::RecogniserKind kind : kAllKinds) {
      try {
        runs.push_back(makeRun(kind, o));
      } catch (const std::exception& e) {
        char line[512];
        std::snprintf(line, sizeof(line), "%-10s unavailable: %s", ds::recogniserName(kind), e.what());
        unavailable.push_back(line);
      }
    }
    if (runs.empty()) {
      for (const std::string& u : unavailable) std::fprintf(stderr, "%s\n", u.c_str());
      return 1;
    }
  } else {
    runs.push_back(makeRun(o.recogniser, o));
  }

  // ---- the test set ----
  TestSet set;
  set.path = o.testPath;
  const std::vector<ds::LabelledImage> images = ds::listLabelledImages(o.testPath);
  if (images.empty()) {
    std::fprintf(stderr, "No labelled images in %s\n", o.testPath.c_str());
    return 1;
  }
  set.images = images.size();

  // ---- measure every frame once, and let each recogniser name it ----
  const ds::ObjectPipeline pipeline;
  for (const ds::LabelledImage& image : images) {
    FolderCounts& c = set.folders[image.label];
    c.frames++;
    const cv::Mat frame = cv::imread(image.path, cv::IMREAD_COLOR);
    const auto start = Clock::now();
    const tools::PrimaryMeasurement m = tools::measurePrimary(pipeline, frame);
    if (m.outcome != tools::FrameOutcome::Unreadable) {
      set.measured++;
      set.measureSeconds += std::chrono::duration<double>(Clock::now() - start).count();
    }
    switch (m.outcome) {
      case tools::FrameOutcome::Unreadable: c.unreadable++; continue;
      case tools::FrameOutcome::NoObject: c.noObject++; continue;
      case tools::FrameOutcome::CutOff: c.cutOff++; continue;
      case tools::FrameOutcome::Measured: break;
    }
    c.scored++;
    for (Run& run : runs) {
      const auto named = Clock::now();
      const ds::Recognition r = run.recogniser->classify(m.frame, m.detection);
      run.seconds += std::chrono::duration<double>(Clock::now() - named).count();
      Scored s;
      s.truth = image.label;
      s.novel = isNovelFolder(image.label);
      s.predicted = r.match.label;
      s.score = r.score;
      run.frames.push_back(s);
    }
  }
  for (const auto& [label, c] : set.folders) {
    (isNovelFolder(label) ? set.novelFolders : set.knownFolders).push_back(label);
  }

  if (o.compare) {
    printComparison(runs, unavailable, set, o);
  } else {
    printDetails(runs[0], set, o);
  }
  return 0;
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
    std::fprintf(stderr, "deskscope-eval: %s\n", e.what());
    return 1;
  }
}
