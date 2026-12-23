#include "session.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace app {

namespace fs = std::filesystem;
namespace ds = deskscope;

namespace {

// Where w writes when no database was named on the command line.
const char* const kFallbackDb = "captures/objects.csv";
const char* const kFallbackEmbeddings = "captures/embeddings.csv";

const ds::RecogniserKind kCycle[] = {ds::RecogniserKind::Shape, ds::RecogniserKind::Embedding,
                                     ds::RecogniserKind::Cnn};

std::string trim(const std::string& s) {
  const auto first = s.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) return "";
  const auto last = s.find_last_not_of(" \t\r\n");
  return s.substr(first, last - first + 1);
}

std::size_t examplesOf(const ds::ObjectDB& db, const std::string& label) {
  return static_cast<std::size_t>(std::count_if(
      db.entries().begin(), db.entries().end(),
      [&](const ds::ObjectEntry& e) { return e.label == label; }));
}

// "Unknown above 2.50 radii" or "Unknown below probability 0.50".
std::string describeThreshold(const ds::Recogniser& r) {
  char buf[96];
  if (r.scale().unknownAbove) {
    std::snprintf(buf, sizeof(buf), "Unknown above %.2f %s", r.threshold(), r.scale().unit);
  } else {
    std::snprintf(buf, sizeof(buf), "Unknown below %s %.2f", r.scale().unit, r.threshold());
  }
  return buf;
}

// Loads a database if its file exists, saying what happened.
ds::ObjectDB loadIfThere(const std::string& path, const char* what) {
  if (path.empty()) return {};
  std::error_code ec;
  if (!fs::exists(path, ec)) {
    std::cout << "No " << what << " database at " << path << " yet; it is created when you save.\n";
    return {};
  }
  ds::ObjectDB db = ds::ObjectDB::load(path);
  std::cout << "Loaded " << db.size() << " " << what << " examples of " << db.labels().size()
            << " objects from " << path << "\n";
  return db;
}

}  // namespace

LiveSession::LiveSession(const SessionOptions& options) : options_(options) {
  if (options_.db.empty()) {
    std::cout << "No shape database given: starting with nothing learned (w writes " << kFallbackDb
              << ").\n";
  }
  pipeline_.database() = loadIfThere(options_.db, "shape");

  ds::OnnxOptions onnx;
  if (options_.coreMl) {
    onnx.provider = ds::ExecutionProvider::CoreMl;
    onnx.coreMlCacheDir = (fs::path(options_.modelsDir) / ".coreml-cache").string();
  }
  const fs::path models(options_.modelsDir);

  // The networks are optional: each one that cannot be loaded is reported
  // and skipped, and e passes over it.
  try {
    embedding_ = std::make_shared<ds::EmbeddingRecogniser>(
        (models / ds::EmbeddingRecogniser::kModelFile).string(),
        loadIfThere(options_.embeddings, "embedding"), onnx);
    std::cout << "Embedding recogniser ready, on " << ds::executionProviderName(embedding_->provider())
              << "\n";
  } catch (const std::exception& e) {
    unavailable_[ds::RecogniserKind::Embedding] = e.what();
  }
  try {
    cnn_ = std::make_shared<ds::CnnRecogniser>((models / ds::CnnRecogniser::kModelFile).string(), "",
                                               onnx);
    std::cout << "CNN recogniser ready, " << cnn_->labels().size() << " objects, on "
              << ds::executionProviderName(cnn_->provider()) << "\n";
  } catch (const std::exception& e) {
    unavailable_[ds::RecogniserKind::Cnn] = e.what();
  }
  for (const auto& [kind, why] : unavailable_) {
    std::cout << "No " << ds::recogniserName(kind) << " recogniser: " << why << "\n";
  }
}

std::shared_ptr<ds::Recogniser> LiveSession::available(ds::RecogniserKind kind) const {
  switch (kind) {
    case ds::RecogniserKind::Shape: return nullptr;  // the pipeline's own; see nextRecogniser
    case ds::RecogniserKind::Embedding: return embedding_;
    case ds::RecogniserKind::Cnn: return cnn_;
  }
  return nullptr;
}

void LiveSession::process(const cv::Mat& frame, bool newFrame) {
  frame_ = frame;
  result_ = pipeline_.process(frame);
  if (!autoLearn_ || !newFrame) return;

  if (const auto name = learner_.update(frame, result_, pipeline_)) {
    const std::size_t n = static_cast<std::size_t>(learner_.settings().samples);
    const ds::RecogniserKind kind = pipeline_.recogniser().kind();
    history_[kind].push_back(n);
    dirty_[kind] = true;
    say("Learned " + *name + " from " + std::to_string(n) + " measurements");
    // show it as known on this very frame
    result_ = pipeline_.process(frame);
  }
}

bool LiveSession::handleKey(int key) {
  switch (key) {
    case 'e':
      nextRecogniser();
      return true;
    case 'n':
      learnPrimary();
      return true;
    case 'a':
      if (!autoLearn_ && refuseLearning()) return true;
      autoLearn_ = !autoLearn_;
      learner_.reset();
      say(autoLearn_ ? "Auto-learn on: put down an object it does not know and hold it still"
                     : "Auto-learn off");
      return true;
    case 'd':
      deleteLast();
      return true;
    case 'w':
      if (!refuseLearning()) writeDatabase(pipeline_.recogniser().kind());
      return true;
    case '[':
      changeThreshold(-1);
      return true;
    case ']':
      changeThreshold(+1);
      return true;
    case 'k': {
      // The vote is a setting of the shape recogniser, kept while another
      // one is active.
      ds::ShapeSettings& s = pipeline_.shape().settings();
      s.useKnn = !s.useKnn;
      const std::string note = pipeline_.recogniser().kind() == ds::RecogniserKind::Shape
                                   ? ""
                                   : " (for the shape recogniser)";
      say((s.useKnn ? "Classifier: vote among the " + std::to_string(s.k) + " nearest"
                    : std::string("Classifier: nearest neighbour")) +
          note);
      return true;
    }
    case 'v':
      inset_ = inset_ == InsetView::Off      ? InsetView::Binary
               : inset_ == InsetView::Binary ? InsetView::Regions
                                             : InsetView::Off;
      return true;
    default:
      return false;
  }
}

bool LiveSession::use(ds::RecogniserKind kind) {
  if (kind != ds::RecogniserKind::Shape && !available(kind)) return false;
  pipeline_.setRecogniser(available(kind));  // nullptr: the shape recogniser
  learner_.reset();
  return true;
}

void LiveSession::nextRecogniser() {
  const ds::RecogniserKind current = pipeline_.recogniser().kind();
  const auto at = std::find(std::begin(kCycle), std::end(kCycle), current);
  const std::size_t start = static_cast<std::size_t>(at - std::begin(kCycle));
  const std::size_t n = std::size(kCycle);
  for (std::size_t i = 1; i < n; i++) {
    const ds::RecogniserKind kind = kCycle[(start + i) % n];
    if (kind != ds::RecogniserKind::Shape && !available(kind)) continue;
    pipeline_.setRecogniser(available(kind));  // nullptr: the shape recogniser
    learner_.reset();
    const ds::Recogniser& r = pipeline_.recogniser();
    std::string note;
    if (!r.ready()) note = ": nothing learned yet, name an object with n";
    if (!r.canLearn() && autoLearn_) note = ": it cannot learn, so auto-learn waits";
    say(std::string("Recognising by ") + r.name() + note);
    return;
  }
  std::string why;
  for (const auto& [kind, reason] : unavailable_) why += std::string(" ") + ds::recogniserName(kind) + ": " + reason + ".";
  say("Only the shape recogniser is available." + why);
}

void LiveSession::changeThreshold(int direction) {
  ds::Recogniser& r = pipeline_.recogniser();
  const ds::ThresholdScale& s = r.scale();
  double t = r.threshold() + direction * s.step;
  t = std::max(s.step, t);
  if (!s.unknownAbove) t = std::min(1.0 - s.step, t);  // a probability
  r.setThreshold(t);
  say(describeThreshold(r));
}

bool LiveSession::refuseLearning() {
  if (pipeline_.recogniser().canLearn()) return false;
  say(std::string("The ") + pipeline_.recogniser().name() +
      " recogniser cannot learn at run time: crop new photos and train it again (training/)");
  return true;
}

void LiveSession::learnPrimary() {
  if (refuseLearning()) return;
  const ds::Detection* d = result_.primaryDetection();
  if (d == nullptr) {
    say("Nothing to name: no object in view");
    return;
  }
  if (d->status == ds::DetectionStatus::CutOff) {
    say("Not learned: the object runs off the edge of the frame. Take your hand away.");
    return;
  }

  // Typed in the terminal: a text field built out of single key presses in
  // the video window would be a lot of code for no gain.
  std::cout << "Name for this object (blank to cancel): " << std::flush;
  std::string line;
  if (!std::getline(std::cin, line)) {
    std::cin.clear();
    line.clear();
  }
  const std::string label = trim(line);
  if (label.empty()) {
    say("Cancelled");
    return;
  }

  try {
    pipeline_.learn(frame_, *d, label);
  } catch (const std::invalid_argument& e) {
    say(std::string("Not learned: ") + e.what());
    return;
  }
  const ds::RecogniserKind kind = pipeline_.recogniser().kind();
  history_[kind].push_back(1);
  dirty_[kind] = true;
  const std::size_t n = examplesOf(*pipeline_.recogniser().examples(), label);
  say("Learned " + label + " (" + std::to_string(n) + (n == 1 ? " example)" : " examples)"));
}

void LiveSession::deleteLast() {
  if (refuseLearning()) return;
  const ds::RecogniserKind kind = pipeline_.recogniser().kind();
  ds::ObjectDB& db = *pipeline_.recogniser().examples();
  if (db.empty()) {
    say("Nothing to delete");
    return;
  }
  // a whole learning action if this session made one, otherwise the last
  // example in the file
  std::vector<std::size_t>& history = history_[kind];
  std::size_t n = 1;
  if (!history.empty()) {
    n = std::min(history.back(), db.size());
    history.pop_back();
  }
  std::string label;
  for (std::size_t i = 0; i < n; i++) label = db.removeLast().label;
  dirty_[kind] = true;
  say("Deleted " + (n == 1 ? std::string("an example") : std::to_string(n) + " examples") + " of " +
      label + "; " + std::to_string(db.size()) + " left");
}

std::string LiveSession::pathFor(ds::RecogniserKind kind) const {
  return kind == ds::RecogniserKind::Embedding ? options_.embeddings : options_.db;
}

void LiveSession::writeDatabase(ds::RecogniserKind kind) {
  const ds::Recogniser* r = kind == ds::RecogniserKind::Shape
                                ? static_cast<const ds::Recogniser*>(&pipeline_.shape())
                                : available(kind).get();
  if (r == nullptr || r->examples() == nullptr) return;
  std::string path = pathFor(kind);
  if (path.empty()) path = kind == ds::RecogniserKind::Embedding ? kFallbackEmbeddings : kFallbackDb;
  try {
    const fs::path parent = fs::path(path).parent_path();
    if (!parent.empty()) fs::create_directories(parent);
    r->examples()->save(path);
    dirty_[kind] = false;
    say("Wrote " + std::to_string(r->examples()->size()) + " " + r->name() + " examples to " + path);
  } catch (const std::exception& e) {
    say(std::string("Could not write the database: ") + e.what());
  }
}

void LiveSession::finish() {
  for (const ds::RecogniserKind kind : {ds::RecogniserKind::Shape, ds::RecogniserKind::Embedding}) {
    if (!dirty_[kind]) continue;
    if (pathFor(kind).empty()) {
      std::cout << "What the " << ds::recogniserName(kind)
                << " recogniser learned this session was not saved: press w before quitting, or "
                   "start with "
                << (kind == ds::RecogniserKind::Shape ? "--db" : "--embeddings") << " <file>.\n";
      continue;
    }
    writeDatabase(kind);
  }
}

std::string LiveSession::message() const {
  return std::chrono::steady_clock::now() < messageUntil_ ? message_ : std::string();
}

void LiveSession::say(const std::string& text) {
  std::cout << text << "\n";
  message_ = text;
  messageUntil_ = std::chrono::steady_clock::now() + std::chrono::seconds(3);
}

void printKeys() {
  std::cout << "\nKeys, with the video window focused:\n"
               "  e      next recogniser: shape, embedding, CNN (those that loaded)\n"
               "  n      name the object under the camera (type the name here)\n"
               "  a      auto-learn on/off: an unknown object held still is learned as object-N\n"
               "  d      delete the last example (all of an auto-learned object's samples)\n"
               "  w      write the active recogniser's database\n"
               "  [ ]    lower / raise the threshold for calling an object unknown\n"
               "  k      shape: nearest neighbour / vote among the 3 nearest\n"
               "  v      picture-in-picture: off, binary, regions\n"
               "  0-6    effect: off, sepia, cartoon, quantise, colour pop, depth fog, depth edges\n"
               "         (the depth effects need --depth-model)\n"
               "  space  pause    s  save the frame    h  this help    q  quit\n"
               "n, a, d and w apply to the shape and embedding recognisers; the CNN cannot learn.\n\n";
}

}  // namespace app
