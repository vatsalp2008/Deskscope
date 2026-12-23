// deskscope-eval: scores an object database against a labelled test set.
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
// Usage: deskscope-eval <db.csv> <test folder> [options]; --help lists them.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "deskscope/dataset.h"
#include "deskscope/pipeline.h"
#include "deskscope/recognise.h"
#include "measure.h"

namespace ds = deskscope;
namespace tools = deskscope::tools;

namespace {

const char* const kUnknown = "unknown";

struct Options {
  std::string dbPath;
  std::string testPath;
  double threshold = ds::PipelineSettings{}.noveltyThreshold;
  int knn = 0;  // 0: nearest neighbour
  std::string csvPath;
  bool sweep = false;
  std::string sweepCsvPath;
};

void printUsage() {
  std::printf(
      "Usage: deskscope-eval <db.csv> <test folder> [options]\n"
      "\n"
      "The test folder has one sub-folder of frames per object, named for its label.\n"
      "Sub-folders named unknown_* hold objects that are not in the database.\n"
      "\n"
      "Options:\n"
      "  --threshold <t>    novelty above which an object is unknown (default %.2f)\n"
      "  --knn <k>          vote among the k nearest examples (default: nearest one)\n"
      "  --csv <file>       write the confusion matrix as CSV\n"
      "  --sweep            also try a range of thresholds and suggest one\n"
      "  --sweep-csv <file> write the sweep as CSV (implies --sweep)\n",
      ds::PipelineSettings{}.noveltyThreshold);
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
  if (positional.size() != 2) return std::nullopt;
  o.dbPath = positional[0];
  o.testPath = positional[1];
  return o;
}

bool isNovelFolder(const std::string& label) {
  return label == kUnknown || label.rfind("unknown_", 0) == 0;
}

// One scored frame: the classifier's answer and the novelty that decides
// whether it is given. Kept per frame so a threshold sweep needs no second
// pass over the images.
struct Scored {
  std::string truth;
  bool novel = false;
  std::string predicted;
  double novelty = 0.0;

  std::string answerAt(double threshold) const { return novelty > threshold ? kUnknown : predicted; }
};

struct FolderCounts {
  int frames = 0, scored = 0, cutOff = 0, noObject = 0, unreadable = 0;
};

// The rates that trade off against each other as the threshold moves.
struct Rates {
  int known = 0, knownRejected = 0, correct = 0;
  int novel = 0, novelRejected = 0;

  double accuracy() const { return known ? static_cast<double>(correct) / known : 0.0; }
  double falseRejection() const { return known ? static_cast<double>(knownRejected) / known : 0.0; }
  double unknownRejection() const { return novel ? static_cast<double>(novelRejected) / novel : 0.0; }
};

Rates ratesAt(const std::vector<Scored>& frames, double threshold) {
  Rates r;
  for (const Scored& f : frames) {
    const bool rejected = f.novelty > threshold;
    if (f.novel) {
      r.novel++;
      if (rejected) r.novelRejected++;
    } else {
      r.known++;
      if (rejected) r.knownRejected++;
      if (!rejected && f.predicted == f.truth) r.correct++;
    }
  }
  return r;
}

double percent(int n, int of) { return of ? 100.0 * n / of : 0.0; }

// A CSV field, quoted if it holds a comma or a quote. Folder names may.
std::string csvField(const std::string& s) {
  if (s.find_first_of(",\"\n") == std::string::npos) return s;
  std::string q = "\"";
  for (char c : s) q += c == '"' ? std::string("\"\"") : std::string(1, c);
  return q + "\"";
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

// The thresholds a sweep tries: 0.05 to 10 in steps of 0.05, as exact
// multiples so a suggested value can be typed back in and give the same
// numbers.
std::vector<double> sweepThresholds() {
  std::vector<double> t;
  for (int i = 1; i <= 200; i++) t.push_back(i / 20.0);
  return t;
}

// The threshold where the two kinds of mistake balance: the share of unknown
// frames accepted as something known equals the share of known frames
// rejected. Ties go to the lower total error, then the lower threshold.
std::optional<double> balancedThreshold(const std::vector<Scored>& frames) {
  std::optional<double> best;
  double bestGap = 0.0, bestTotal = 0.0;
  for (const double t : sweepThresholds()) {
    const Rates r = ratesAt(frames, t);
    if (r.known == 0 || r.novel == 0) return std::nullopt;
    const double missed = 1.0 - r.unknownRejection();
    const double gap = std::fabs(missed - r.falseRejection());
    const double total = missed + r.falseRejection();
    if (!best || gap < bestGap - 1e-12 || (std::fabs(gap - bestGap) <= 1e-12 && total < bestTotal - 1e-12)) {
      best = t;
      bestGap = gap;
      bestTotal = total;
    }
  }
  return best;
}

std::string shorten(const std::string& s, std::size_t n) { return s.size() <= n ? s : s.substr(0, n); }

int run(const Options& o) {
  ds::PipelineSettings settings;
  settings.noveltyThreshold = o.threshold;
  settings.useKnn = o.knn > 0;
  if (o.knn > 0) settings.k = o.knn;
  const ds::ObjectPipeline pipeline(settings, ds::ObjectDB::load(o.dbPath));
  const ds::ObjectDB& db = pipeline.database();
  if (db.empty()) {
    std::fprintf(stderr, "%s holds no examples\n", o.dbPath.c_str());
    return 1;
  }
  const std::vector<std::string> known = db.labels();
  const std::set<std::string> knownSet(known.begin(), known.end());

  const std::vector<ds::LabelledImage> images = ds::listLabelledImages(o.testPath);
  if (images.empty()) {
    std::fprintf(stderr, "No labelled images in %s\n", o.testPath.c_str());
    return 1;
  }

  // ---- measure every frame once ----
  const auto start = std::chrono::steady_clock::now();
  std::vector<Scored> frames;
  std::map<std::string, FolderCounts> folders;
  for (const ds::LabelledImage& image : images) {
    FolderCounts& c = folders[image.label];
    c.frames++;
    const tools::PrimaryMeasurement m = tools::measurePrimary(pipeline, image.path);
    switch (m.outcome) {
      case tools::FrameOutcome::Unreadable: c.unreadable++; continue;
      case tools::FrameOutcome::NoObject: c.noObject++; continue;
      case tools::FrameOutcome::CutOff: c.cutOff++; continue;
      case tools::FrameOutcome::Measured: break;
    }
    c.scored++;
    Scored s;
    s.truth = image.label;
    s.novel = isNovelFolder(image.label);
    s.predicted = m.detection.match->label;
    s.novelty = *m.detection.novelty;
    frames.push_back(s);
  }
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

  std::vector<std::string> knownFolders, novelFolders;
  for (const auto& [label, c] : folders) (isNovelFolder(label) ? novelFolders : knownFolders).push_back(label);

  // ---- header ----
  std::printf("Database    %s: %zu examples of %zu objects\n", o.dbPath.c_str(), db.size(), known.size());
  std::printf("Test set    %s: %zu frames, %zu learned objects and %zu never learned\n",
              o.testPath.c_str(), images.size(), knownFolders.size(), novelFolders.size());
  if (o.knn > 0) {
    std::printf("Classifier  vote among the %d nearest; unknown beyond %.2f category radii\n", o.knn, o.threshold);
  } else {
    std::printf("Classifier  nearest neighbour; unknown beyond %.2f category radii\n", o.threshold);
  }
  std::printf("Time        %.1f s, %.0f ms a frame\n", seconds, 1000.0 * seconds / images.size());
  for (const std::string& f : knownFolders) {
    if (!knownSet.count(f)) std::printf("Warning     '%s' is not in the database, so it cannot be named\n", f.c_str());
  }

  // ---- frames set aside ----
  bool anyUnreadable = false;
  for (const auto& [label, c] : folders) anyUnreadable = anyUnreadable || c.unreadable > 0;
  std::printf("\nFrames, and those set aside\n\n");
  std::printf("  %-18s %7s %7s %8s %10s%s\n", "folder", "frames", "scored", "cut off", "no object",
              anyUnreadable ? " unreadable" : "");
  FolderCounts all;
  for (const auto& [label, c] : folders) {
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

  // ---- confusion at the threshold ----
  std::map<std::string, std::map<std::string, int>> counts;  // truth -> answer -> frames
  for (const Scored& f : frames) counts[f.truth][f.answerAt(o.threshold)]++;
  std::vector<std::string> cols = known;
  cols.push_back(kUnknown);

  // ---- learned objects ----
  const Rates at = ratesAt(frames, o.threshold);
  if (!knownFolders.empty()) {
    std::printf("\nLearned objects at threshold %.2f\n\n", o.threshold);
    std::printf("  %-18s %7s %8s %9s %9s\n", "object", "scored", "correct", "rejected", "accuracy");
    int rawCorrect = 0;
    for (const std::string& label : knownFolders) {
      const FolderCounts& c = folders[label];
      const int correct = counts[label][label];
      const int rejected = counts[label][kUnknown];
      std::printf("  %-18s %7d %8d %9d %8.1f%%\n", shorten(label, 18).c_str(), c.scored, correct, rejected,
                  percent(correct, c.scored));
    }
    for (const Scored& f : frames) {
      if (!f.novel && f.predicted == f.truth) rawCorrect++;
    }
    std::printf("  %-18s %7d %8d %9d %8.1f%%\n", "all", at.known, at.correct, at.knownRejected,
                100.0 * at.accuracy());
    std::printf("\n  The classifier alone, before the unknown test: %.1f%% (%d of %d)\n",
                percent(rawCorrect, at.known), rawCorrect, at.known);
  }

  // ---- confusion matrix ----
  std::printf("\nConfusion matrix at threshold %.2f (rows: truth, columns: answer)\n\n  %-16s",
              o.threshold, "");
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
  for (const std::string& label : knownFolders) printRow(label);
  if (!novelFolders.empty() && !knownFolders.empty()) std::printf("\n");
  for (const std::string& label : novelFolders) printRow(label);

  if (!o.csvPath.empty()) {
    std::vector<std::string> rows = knownFolders;
    rows.insert(rows.end(), novelFolders.begin(), novelFolders.end());
    writeConfusionCsv(o.csvPath, rows, cols, counts);
    std::printf("\n  Written to %s\n", o.csvPath.c_str());
  }

  // ---- never-learned objects ----
  if (!novelFolders.empty()) {
    std::printf("\nNever-learned objects at threshold %.2f\n\n", o.threshold);
    std::printf("  %-18s %7s %9s  %s\n", "folder", "scored", "rejected", "most often taken for");
    for (const std::string& label : novelFolders) {
      const FolderCounts& c = folders[label];
      std::string takenFor = "-";
      int most = 0;
      for (const auto& [answer, n] : counts[label]) {
        if (answer != kUnknown && n > most) {
          most = n;
          takenFor = answer + " (" + std::to_string(n) + ")";
        }
      }
      std::printf("  %-18s %7d %8.1f%%  %s\n", shorten(label, 18).c_str(), c.scored,
                  percent(counts[label][kUnknown], c.scored), takenFor.c_str());
    }
    std::printf("  %-18s %7d %8.1f%%\n", "all", at.novel, 100.0 * at.unknownRejection());
  }

  // ---- the two rates ----
  std::printf("\nUnknown-object detection at threshold %.2f\n\n", o.threshold);
  std::printf("  unknown frames rejected         %6.1f%%  (%d of %d)\n", 100.0 * at.unknownRejection(),
              at.novelRejected, at.novel);
  std::printf("  known frames wrongly rejected   %6.1f%%  (%d of %d)\n", 100.0 * at.falseRejection(),
              at.knownRejected, at.known);

  // ---- sweep ----
  if (o.sweep) {
    const std::optional<double> balanced = balancedThreshold(frames);
    std::printf("\nThreshold sweep\n\n");
    std::printf("  %9s %17s %15s %9s\n", "threshold", "unknown rejected", "known rejected", "accuracy");

    // every half radius, plus the current and suggested thresholds
    std::set<double> shown;
    for (int i = 1; i <= 12; i++) shown.insert(i / 2.0);
    shown.insert(o.threshold);
    if (balanced) shown.insert(*balanced);
    for (const double t : shown) {
      const Rates r = ratesAt(frames, t);
      std::string note;
      if (t == o.threshold) note = "  current";
      if (balanced && t == *balanced) note += "  balanced";
      std::printf("  %9.2f %16.1f%% %14.1f%% %8.1f%%%s\n", t, 100.0 * r.unknownRejection(),
                  100.0 * r.falseRejection(), 100.0 * r.accuracy(), note.c_str());
    }

    if (balanced) {
      const Rates r = ratesAt(frames, *balanced);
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
      for (const double t : sweepThresholds()) {
        const Rates r = ratesAt(frames, t);
        char line[128];
        std::snprintf(line, sizeof(line), "%.2f,%.4f,%.4f,%.4f\n", t, r.unknownRejection(),
                      r.falseRejection(), r.accuracy());
        out << line;
      }
      std::printf("\n  Sweep written to %s\n", o.sweepCsvPath.c_str());
    }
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
