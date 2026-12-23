// The live session: the pipeline and its object database, automatic
// learning, and what each key does to them.
//
// Keys that change what is recognised live here; keys that only steer the
// loop (pause, save, quit) stay in main.cpp.
#pragma once

#include <chrono>
#include <cstddef>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "deskscope/pipeline.h"

namespace app {

// What the picture-in-picture corner shows.
enum class InsetView { Off, Binary, Regions };

class LiveSession {
 public:
  // dbPath: the database to load and save; empty to start with nothing
  // learned and keep it in memory. A path that does not exist yet is
  // created on the first save.
  explicit LiveSession(std::string dbPath);

  // Runs the pipeline on the frame on screen. newFrame is false when the
  // same frame is processed again, as while paused, so that a changed
  // setting or a newly learned object shows at once; automatic learning only
  // counts new frames, or a paused frame would look like an object held
  // perfectly still.
  void process(const cv::Mat& frame, bool newFrame);

  const deskscope::FrameResult& result() const { return result_; }

  // Handles a key. Returns false if the key is not one of the session's.
  bool handleKey(int key);

  // Saves unsaved changes if a database path was given; otherwise reminds
  // that they are about to be lost. Call once, on the way out.
  void finish();

  // ---- for the display ----
  const deskscope::ObjectPipeline& pipeline() const { return pipeline_; }
  bool autoLearn() const { return autoLearn_; }
  const deskscope::AutoLearner& learner() const { return learner_; }
  InsetView inset() const { return inset_; }
  // The latest message, or empty once it has been shown long enough.
  std::string message() const;

 private:
  void learnPrimary();
  void deleteLast();
  void writeDatabase();
  void say(const std::string& text);

  deskscope::ObjectPipeline pipeline_;
  deskscope::AutoLearner learner_;
  deskscope::FrameResult result_;
  std::string dbPath_;
  bool dirty_ = false;
  bool autoLearn_ = false;
  InsetView inset_ = InsetView::Off;

  // Examples added by each learning action this session, newest last, so
  // that d takes back a whole automatically learned object, not one sample.
  std::vector<std::size_t> history_;

  std::string message_;
  std::chrono::steady_clock::time_point messageUntil_;
};

// The key help, printed at start and on h.
void printKeys();

}  // namespace app
