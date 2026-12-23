// The live session: the pipeline and the recognisers it can name objects
// with, automatic learning, and what each key does to them.
//
// Keys that change what is recognised live here; keys that only steer the
// loop (pause, save, quit) stay in main.cpp.
#pragma once

#include <chrono>
#include <cstddef>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "deskscope/pipeline.h"
#include "deskscope/recogniser.h"

namespace app {

// What the picture-in-picture corner shows.
enum class InsetView { Off, Binary, Regions };

// Where the session finds what it knows.
struct SessionOptions {
  // The shape database to load and save; empty to start with nothing
  // learned and keep it in memory. A path that does not exist yet is
  // created on the first save.
  std::string db;
  // The same for the embedding recogniser's database.
  std::string embeddings;
  // Where the networks are: resnet18_embedding.onnx, object_classifier.onnx
  // and its labels.
  std::string modelsDir = "models";
  // Run the networks on Core ML rather than the CPU.
  bool coreMl = false;
};

class LiveSession {
 public:
  // Loads the databases and whichever networks are there. A network that
  // cannot be loaded leaves its recogniser unavailable, with the reason
  // printed, rather than stopping the program: the shape recogniser needs
  // none.
  explicit LiveSession(const SessionOptions& options);

  // Runs the pipeline on the frame on screen. newFrame is false when the
  // same frame is processed again, as while paused, so that a changed
  // setting or a newly learned object shows at once; automatic learning only
  // counts new frames, or a paused frame would look like an object held
  // perfectly still.
  void process(const cv::Mat& frame, bool newFrame);

  const deskscope::FrameResult& result() const { return result_; }

  // Handles a key. Returns false if the key is not one of the session's.
  bool handleKey(int key);

  // Names objects with the recogniser of a kind from now on, as e does, but
  // directly and without a message. Returns false, changing nothing, if
  // that recogniser could not be loaded.
  bool use(deskscope::RecogniserKind kind);

  // Shows a message in the status bar for a few seconds, and prints it. For
  // the session's own keys, and the loop's, such as the effects.
  void say(const std::string& text);

  // Saves unsaved changes to the databases that have a path; otherwise
  // reminds that they are about to be lost. Call once, on the way out.
  void finish();

  // ---- for the display ----
  const deskscope::ObjectPipeline& pipeline() const { return pipeline_; }
  // The recogniser naming objects now.
  const deskscope::Recogniser& recogniser() const { return pipeline_.recogniser(); }
  bool autoLearn() const { return autoLearn_; }
  const deskscope::AutoLearner& learner() const { return learner_; }
  InsetView inset() const { return inset_; }
  // The latest message, or empty once it has been shown long enough.
  std::string message() const;

 private:
  // The recogniser of a kind, or nullptr if it could not be loaded.
  std::shared_ptr<deskscope::Recogniser> available(deskscope::RecogniserKind kind) const;
  void nextRecogniser();
  void changeThreshold(int direction);
  void learnPrimary();
  void deleteLast();
  void writeDatabase(deskscope::RecogniserKind kind);
  std::string pathFor(deskscope::RecogniserKind kind) const;
  // Says why the active recogniser cannot learn, and returns true, if it cannot.
  bool refuseLearning();

  SessionOptions options_;
  deskscope::ObjectPipeline pipeline_;
  std::shared_ptr<deskscope::EmbeddingRecogniser> embedding_;
  std::shared_ptr<deskscope::CnnRecogniser> cnn_;
  std::map<deskscope::RecogniserKind, std::string> unavailable_;  // why, for those not loaded

  deskscope::AutoLearner learner_;
  deskscope::FrameResult result_;
  // The frame result_ came from, which learning crops for the networks. It
  // shares the source's buffer rather than copying it: every key is handled
  // before the next frame is read into it.
  cv::Mat frame_;
  bool autoLearn_ = false;
  InsetView inset_ = InsetView::Off;

  // Per database: whether it has unsaved changes, and the examples added by
  // each learning action this session, newest last, so that d takes back a
  // whole automatically learned object, not one sample.
  std::map<deskscope::RecogniserKind, bool> dirty_;
  std::map<deskscope::RecogniserKind, std::vector<std::size_t>> history_;

  std::string message_;
  std::chrono::steady_clock::time_point messageUntil_;
};

// The key help, printed at start and on h.
void printKeys();

}  // namespace app
