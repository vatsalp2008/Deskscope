#include "session.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace app {

namespace fs = std::filesystem;

namespace {

// Where w writes when no database was named on the command line.
const char* const kFallbackDb = "captures/objects.csv";

// The novelty threshold moves in quarter radii, the resolution it was tuned at.
constexpr double kThresholdStep = 0.25;

std::string trim(const std::string& s) {
  const auto first = s.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) return "";
  const auto last = s.find_last_not_of(" \t\r\n");
  return s.substr(first, last - first + 1);
}

std::size_t examplesOf(const deskscope::ObjectDB& db, const std::string& label) {
  return static_cast<std::size_t>(std::count_if(
      db.entries().begin(), db.entries().end(),
      [&](const deskscope::ObjectEntry& e) { return e.label == label; }));
}

std::string formatThreshold(double t) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.2f", t);
  return buf;
}

}  // namespace

LiveSession::LiveSession(std::string dbPath) : dbPath_(std::move(dbPath)) {
  if (dbPath_.empty()) {
    std::cout << "No database given: starting with nothing learned (w writes " << kFallbackDb
              << ").\n";
    return;
  }
  std::error_code ec;
  if (!fs::exists(dbPath_, ec)) {
    std::cout << "No database at " << dbPath_ << " yet; it is created when you save.\n";
    return;
  }
  pipeline_.database() = deskscope::ObjectDB::load(dbPath_);
  const deskscope::ObjectDB& db = pipeline_.database();
  std::cout << "Loaded " << db.size() << " examples of " << db.labels().size() << " objects from "
            << dbPath_ << "\n";
}

void LiveSession::process(const cv::Mat& frame, bool newFrame) {
  result_ = pipeline_.process(frame);
  if (!autoLearn_ || !newFrame) return;

  if (const auto name = learner_.update(result_, pipeline_)) {
    const std::size_t n = static_cast<std::size_t>(learner_.settings().samples);
    history_.push_back(n);
    dirty_ = true;
    say("Learned " + *name + " from " + std::to_string(n) + " measurements");
    // show it as known on this very frame
    result_ = pipeline_.process(frame);
  }
}

bool LiveSession::handleKey(int key) {
  deskscope::PipelineSettings& s = pipeline_.settings();
  switch (key) {
    case 'n':
      learnPrimary();
      return true;
    case 'a':
      autoLearn_ = !autoLearn_;
      learner_.reset();
      say(autoLearn_ ? "Auto-learn on: put down an object it does not know and hold it still"
                     : "Auto-learn off");
      return true;
    case 'd':
      deleteLast();
      return true;
    case 'w':
      writeDatabase();
      return true;
    case '[':
      s.noveltyThreshold = std::max(kThresholdStep, s.noveltyThreshold - kThresholdStep);
      say("Unknown above " + formatThreshold(s.noveltyThreshold) + " radii");
      return true;
    case ']':
      s.noveltyThreshold += kThresholdStep;
      say("Unknown above " + formatThreshold(s.noveltyThreshold) + " radii");
      return true;
    case 'k':
      s.useKnn = !s.useKnn;
      say(s.useKnn ? "Classifier: vote among the " + std::to_string(s.k) + " nearest"
                   : "Classifier: nearest neighbour");
      return true;
    case 'v':
      inset_ = inset_ == InsetView::Off      ? InsetView::Binary
               : inset_ == InsetView::Binary ? InsetView::Regions
                                             : InsetView::Off;
      return true;
    default:
      return false;
  }
}

void LiveSession::learnPrimary() {
  const deskscope::Detection* d = result_.primaryDetection();
  if (d == nullptr) {
    say("Nothing to name: no object in view");
    return;
  }
  if (d->status == deskscope::DetectionStatus::CutOff) {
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
    pipeline_.learn(*d, label);
  } catch (const std::invalid_argument& e) {
    say(std::string("Not learned: ") + e.what());
    return;
  }
  history_.push_back(1);
  dirty_ = true;
  const std::size_t n = examplesOf(pipeline_.database(), label);
  say("Learned " + label + " (" + std::to_string(n) + (n == 1 ? " example)" : " examples)"));
}

void LiveSession::deleteLast() {
  deskscope::ObjectDB& db = pipeline_.database();
  if (db.empty()) {
    say("Nothing to delete");
    return;
  }
  // a whole learning action if this session made one, otherwise the last
  // example in the file
  std::size_t n = 1;
  if (!history_.empty()) {
    n = std::min(history_.back(), db.size());
    history_.pop_back();
  }
  std::string label;
  for (std::size_t i = 0; i < n; i++) label = db.removeLast().label;
  dirty_ = true;
  say("Deleted " + (n == 1 ? std::string("an example") : std::to_string(n) + " examples") + " of " +
      label + "; " + std::to_string(db.size()) + " left");
}

void LiveSession::writeDatabase() {
  const std::string path = dbPath_.empty() ? kFallbackDb : dbPath_;
  try {
    const fs::path parent = fs::path(path).parent_path();
    if (!parent.empty()) fs::create_directories(parent);
    pipeline_.database().save(path);
    dirty_ = false;
    say("Wrote " + std::to_string(pipeline_.database().size()) + " examples to " + path);
  } catch (const std::exception& e) {
    say(std::string("Could not write the database: ") + e.what());
  }
}

void LiveSession::finish() {
  if (!dirty_) return;
  if (dbPath_.empty()) {
    std::cout << "What was learned this session was not saved: press w before quitting, or "
                 "start with --db <file>.\n";
    return;
  }
  writeDatabase();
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
               "  n      name the object under the camera (type the name here)\n"
               "  a      auto-learn on/off: an unknown object held still is learned as object-N\n"
               "  d      delete the last example (all of an auto-learned object's samples)\n"
               "  w      write the database\n"
               "  [ ]    lower / raise the novelty threshold for calling an object unknown\n"
               "  k      nearest neighbour / vote among the 3 nearest\n"
               "  v      picture-in-picture: off, binary, regions\n"
               "  space  pause    s  save the frame    h  this help    q  quit\n\n";
}

}  // namespace app
