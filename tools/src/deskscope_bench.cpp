// deskscope-bench: how long every stage takes on recorded frames, and how
// much the depth stabiliser steadies the depth on video.
//
// Latency is measured per stage with a steady clock, after a few warm-up
// frames that are run but not counted (the first calls into a network or a
// fresh allocation are slower than the rest), and reported as the median and
// the 90th percentile rather than the mean, so one slow frame from the
// operating system does not move the figure.
//
// The object stages run on frames sampled evenly through a test set of
// object recordings; the geometry and depth stages on consecutive frames of
// the AR recordings, as a replay would see them, so the painting is tracked
// between detections exactly as it is in deskscope-ar. Stages that need a
// network are skipped, with the reason, when the build has no ONNX Runtime or
// the model is missing.
//
// The stabiliser is measured on three stretches of one recording, found from
// how much the picture itself changes between frames: the stillest, a
// typical one, and the busiest. On each, the depth normalised one frame at a
// time is compared with the stabilised depth by measureFlicker.
//
// Usage: deskscope-bench [options]; --help lists them.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "deskscope/ar_scene.h"
#include "deskscope/crop.h"
#include "deskscope/dataset.h"
#include "deskscope/depth.h"
#include "deskscope/feature_target.h"
#include "deskscope/geometry.h"
#include "deskscope/markers.h"
#include "deskscope/occlusion.h"
#include "deskscope/pipeline.h"
#include "deskscope/recogniser.h"
#include "deskscope/segment.h"
#include "deskscope/shape.h"
#include "frame_source.h"
#include "measure.h"

namespace ds = deskscope;
namespace fs = std::filesystem;
namespace tools = deskscope::tools;

namespace {

using Clock = std::chrono::steady_clock;

struct Options {
  std::string objects = "data/objects/test";
  std::string db;  // shape database; built from --train when empty
  std::string train = "data/objects/train";
  std::string calib = "data/ar/iphone.yml";
  std::string board = "data/ar/raw_00.mp4";
  std::string painting = "data/ar/raw_01.mp4";
  std::string reference = "data/ar/targets/starry_night.jpg";
  std::string markers = "data/ar/raw_02.mp4";
  std::string models = "models";
  std::string depthModel;  // empty: <models>/depth_anything_v2_small_fp16.onnx
  int objectFrames = 200;
  int arFrames = 100;
  int depthFrames = 40;
  int warmup = 5;
  bool coreMl = false;
  std::set<std::string> only;  // empty: everything

  // the stabiliser
  int stretch = 20;            // frames in each stretch
  int stretchWarmup = 30;      // frames the stabiliser sees before a stretch
  double stillChange = 1.0;    // picture change per frame, grey levels, below which it is still

  std::string csv, flickerCsv;
};

void printUsage() {
  const Options d;
  std::printf(
      "Usage: deskscope-bench [options]\n"
      "\n"
      "Times every stage on recorded frames and prints the median and 90th percentile in\n"
      "milliseconds, then measures how much the depth stabiliser steadies depth on video.\n"
      "\n"
      "Data (defaults are the repository's local data folder):\n"
      "  --objects <folder>   object test frames, one sub-folder per object (default %s)\n"
      "  --db <file>          shape database (default: built from --train)\n"
      "  --train <folder>     labelled stills for the shape and embedding databases (default %s)\n"
      "  --calib <yml>        camera calibration for the AR recordings (default %s)\n"
      "  --board <video>      a checkerboard recording (default %s)\n"
      "  --painting <video>   a painting recording (default %s)\n"
      "  --reference <image>  the painting (default %s)\n"
      "  --markers <video>    an ArUco marker recording (default %s)\n"
      "  --models <dir>       the networks (default %s)\n"
      "  --depth-model <onnx> (default <models>/depth_anything_v2_small_fp16.onnx)\n"
      "\n"
      "How much:\n"
      "  --frames <n>         object frames timed, evenly spaced through the test set (default %d)\n"
      "  --ar-frames <n>      consecutive frames timed per AR recording (default %d)\n"
      "  --depth-frames <n>   of those, frames run through depth and occlusion (default %d)\n"
      "  --warmup <n>         frames run before timing starts, per section (default %d)\n"
      "  --coreml             also time the networks on Core ML\n"
      "  --only <list>        objects, ar, flicker, comma-separated (default: all three)\n"
      "\n"
      "The stabiliser:\n"
      "  --stretch <n>        frames in each stretch measured (default %d)\n"
      "  --stretch-warmup <n> frames the stabiliser sees before a stretch (default %d)\n"
      "  --still <g>          picture change a frame, in grey levels, that counts as still (default %.1f)\n"
      "\n"
      "Output:\n"
      "  --csv <file>         the latency table as CSV\n"
      "  --flicker-csv <file> the stabiliser table as CSV\n",
      d.objects.c_str(), d.train.c_str(), d.calib.c_str(), d.board.c_str(), d.painting.c_str(),
      d.reference.c_str(), d.markers.c_str(), d.models.c_str(), d.objectFrames, d.arFrames,
      d.depthFrames, d.warmup, d.stretch, d.stretchWarmup, d.stillChange);
}

int positiveInt(const std::string& name, const std::string& value, int least) {
  const int v = std::stoi(value);
  if (v < least) throw std::invalid_argument(name + " needs at least " + std::to_string(least));
  return v;
}

std::optional<Options> parseArgs(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; i++) {
    const std::string a = argv[i];
    const auto value = [&](const char* name) -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument(std::string(name) + " needs a value");
      return argv[++i];
    };
    if (a == "--help" || a == "-h") return std::nullopt;
    if (a == "--objects") {
      o.objects = value("--objects");
    } else if (a == "--db") {
      o.db = value("--db");
    } else if (a == "--train") {
      o.train = value("--train");
    } else if (a == "--calib") {
      o.calib = value("--calib");
    } else if (a == "--board") {
      o.board = value("--board");
    } else if (a == "--painting") {
      o.painting = value("--painting");
    } else if (a == "--reference") {
      o.reference = value("--reference");
    } else if (a == "--markers") {
      o.markers = value("--markers");
    } else if (a == "--models") {
      o.models = value("--models");
    } else if (a == "--depth-model") {
      o.depthModel = value("--depth-model");
    } else if (a == "--frames") {
      o.objectFrames = positiveInt(a, value("--frames"), 1);
    } else if (a == "--ar-frames") {
      o.arFrames = positiveInt(a, value("--ar-frames"), 1);
    } else if (a == "--depth-frames") {
      o.depthFrames = positiveInt(a, value("--depth-frames"), 0);
    } else if (a == "--warmup") {
      o.warmup = positiveInt(a, value("--warmup"), 0);
    } else if (a == "--coreml") {
      o.coreMl = true;
    } else if (a == "--only") {
      std::stringstream list(value("--only"));
      for (std::string part; std::getline(list, part, ',');) {
        if (part != "objects" && part != "ar" && part != "flicker") {
          throw std::invalid_argument("--only takes objects, ar and flicker, not " + part);
        }
        o.only.insert(part);
      }
    } else if (a == "--stretch") {
      o.stretch = positiveInt(a, value("--stretch"), 3);
    } else if (a == "--stretch-warmup") {
      o.stretchWarmup = positiveInt(a, value("--stretch-warmup"), 0);
    } else if (a == "--still") {
      o.stillChange = std::stod(value("--still"));
    } else if (a == "--csv") {
      o.csv = value("--csv");
    } else if (a == "--flicker-csv") {
      o.flickerCsv = value("--flicker-csv");
    } else {
      throw std::invalid_argument("unknown option " + a);
    }
  }
  if (o.depthModel.empty()) o.depthModel = (fs::path(o.models) / "depth_anything_v2_small_fp16.onnx").string();
  return o;
}

bool wanted(const Options& o, const char* part) { return o.only.empty() || o.only.count(part) > 0; }

double msSince(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// The p-th percentile, interpolating between the two nearest ranks.
double percentile(std::vector<double> v, double p) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  const double rank = p / 100.0 * static_cast<double>(v.size() - 1);
  const std::size_t lo = static_cast<std::size_t>(std::floor(rank));
  const std::size_t hi = std::min(lo + 1, v.size() - 1);
  return v[lo] + (rank - static_cast<double>(lo)) * (v[hi] - v[lo]);
}

std::string csvField(const std::string& s) {
  if (s.find_first_of(",\"\n") == std::string::npos) return s;
  std::string q = "\"";
  for (char c : s) q += c == '"' ? std::string("\"\"") : std::string(1, c);
  return q + "\"";
}

std::string sizeName(cv::Size s) { return std::to_string(s.width) + "x" + std::to_string(s.height); }

// ---------------------------------------------------------------------------
// Timings
// ---------------------------------------------------------------------------

// One row of the latency table.
struct Stage {
  std::string name;
  std::string provider;  // "CPU" or "Core ML"
  std::string input;     // what it ran on
  std::vector<double> ms;
  std::string skipped;   // why it was not measured, if it was not
};

class Bench {
 public:
  // The row for a stage, added in the order first asked for.
  Stage& stage(const std::string& name, const std::string& provider, const std::string& input) {
    for (Stage& s : stages_) {
      if (s.name == name && s.provider == provider) return s;
    }
    stages_.push_back({name, provider, input, {}, {}});
    return stages_.back();
  }

  void skip(const std::string& name, const std::string& provider, const std::string& why) {
    Stage& s = stage(name, provider, "");
    if (s.skipped.empty()) s.skipped = why;
  }

  // Runs f, and records how long it took unless this is a warm-up.
  template <typename F>
  void time(Stage& s, bool record, F&& f) {
    const auto start = Clock::now();
    f();
    if (record) s.ms.push_back(msSince(start));
  }

  const std::deque<Stage>& stages() const { return stages_; }

 private:
  // A deque, so a row handed out stays where it is as more are added.
  std::deque<Stage> stages_;
};

// ---------------------------------------------------------------------------
// Networks
// ---------------------------------------------------------------------------

ds::OnnxOptions onnxOptions(const Options& o, bool coreMl) {
  ds::OnnxOptions options;
  if (coreMl) {
    options.provider = ds::ExecutionProvider::CoreMl;
    options.coreMlCacheDir = (fs::path(o.models) / ".coreml-cache").string();
  }
  return options;
}

// The providers to time the networks on: the CPU, and Core ML when asked
// for and in the build. Without that check ONNX Runtime would quietly run the
// "Core ML" networks on the CPU, and the rows would be mislabelled.
std::vector<bool> providers(const Options& o) {
  std::vector<bool> p{false};
  if (o.coreMl && ds::executionProviderAvailable(ds::ExecutionProvider::CoreMl)) p.push_back(true);
  return p;
}

const char* providerLabel(bool coreMl) { return coreMl ? "Core ML" : "CPU"; }

// The depth networks, loaded once and shared by the sections that need them.
struct DepthNets {
  std::map<bool, std::unique_ptr<ds::DepthEstimator>> byProvider;  // false: CPU, true: Core ML
  std::string why;  // why there are none, if there are none

  ds::DepthEstimator* get(bool coreMl) {
    const auto it = byProvider.find(coreMl);
    return it == byProvider.end() ? nullptr : it->second.get();
  }
  // The CPU's network for the stabiliser, when it loaded, so the figures
  // can be reproduced without a Mac; Core ML otherwise.
  ds::DepthEstimator* preferred() {
    ds::DepthEstimator* d = get(false);
    return d ? d : get(true);
  }
};

DepthNets loadDepth(const Options& o, cv::Size frameSize) {
  DepthNets nets;
  if (!ds::DepthEstimator::available()) {
    nets.why = "this build has no ONNX Runtime";
    return nets;
  }
  for (const bool coreMl : providers(o)) {
    try {
      const auto start = Clock::now();
      auto d = std::make_unique<ds::DepthEstimator>(o.depthModel, ds::depthInputSize(frameSize),
                                                    onnxOptions(o, coreMl));
      std::printf("  depth network on %s, %s input, loaded in %.1f s\n",
                  ds::executionProviderName(d->provider()), sizeName(d->inputSize()).c_str(),
                  msSince(start) / 1000.0);
      nets.byProvider[coreMl] = std::move(d);
    } catch (const std::exception& e) {
      nets.why = e.what();
    }
  }
  return nets;
}

// ---------------------------------------------------------------------------
// The object stages
// ---------------------------------------------------------------------------

// n paths spread evenly through the list, first to last.
std::vector<std::string> spread(const std::vector<ds::LabelledImage>& images, int n) {
  std::vector<std::string> out;
  if (images.empty()) return out;
  const std::size_t count = std::min(images.size(), static_cast<std::size_t>(n));
  for (std::size_t k = 0; k < count; k++) {
    out.push_back(images[k * images.size() / count].path);
  }
  return out;
}

void benchObjects(const Options& o, Bench& b) {
  std::printf("Object stages: %s\n", o.objects.c_str());
  const std::vector<ds::LabelledImage> all = ds::listLabelledImages(o.objects);
  if (all.empty()) throw std::runtime_error("no labelled images in " + o.objects);
  // The warm-up frames come from the same spread, so they are ordinary frames.
  const std::vector<std::string> paths = spread(all, o.warmup + o.objectFrames);

  ds::ObjectPipeline pipeline;
  const ds::PipelineSettings& s = pipeline.settings();

  // What the recognisers know.
  if (!o.db.empty()) {
    pipeline.database() = ds::ObjectDB::load(o.db);
  } else {
    tools::learnImages(pipeline, ds::listLabelledImages(o.train));
  }
  std::printf("  shape database: %zu examples of %zu objects\n", pipeline.database().size(),
              pipeline.database().labels().size());

  std::map<bool, std::shared_ptr<ds::EmbeddingRecogniser>> embedding;
  std::map<bool, std::shared_ptr<ds::CnnRecogniser>> cnn;
  const fs::path models(o.models);
  for (const bool coreMl : providers(o)) {
    const char* p = providerLabel(coreMl);
    try {
      // The examples are embedded once, on the first provider, and shared.
      ds::ObjectDB examples;
      if (!embedding.empty()) examples = *embedding.begin()->second->examples();
      auto e = std::make_shared<ds::EmbeddingRecogniser>(
          (models / ds::EmbeddingRecogniser::kModelFile).string(), std::move(examples),
          onnxOptions(o, coreMl));
      if (e->examples()->empty()) {
        ds::ObjectPipeline teach;
        teach.setRecogniser(e);
        tools::learnImages(teach, ds::listLabelledImages(o.train));
      }
      embedding[coreMl] = e;
    } catch (const std::exception& e) {
      b.skip("embedding: classify one object", p, e.what());
    }
    try {
      cnn[coreMl] = std::make_shared<ds::CnnRecogniser>(
          (models / ds::CnnRecogniser::kModelFile).string(), "", onnxOptions(o, coreMl));
    } catch (const std::exception& e) {
      b.skip("CNN: classify one object", p, e.what());
    }
  }

  std::string input;
  int recognised = 0;
  for (std::size_t k = 0; k < paths.size(); k++) {
    const cv::Mat frame = cv::imread(paths[k], cv::IMREAD_COLOR);
    if (frame.empty()) continue;
    if (input.empty()) input = sizeName(frame.size()) + " object frames";
    const bool record = k >= static_cast<std::size_t>(o.warmup);

    // The stages one at a time, as ObjectPipeline::measure strings them.
    ds::ThresholdResult t;
    b.time(b.stage("threshold (blur, saturation, ISODATA)", "CPU", input), record,
           [&] { t = ds::thresholdFrame(frame, s.saturationWeight, s.sampleStride); });
    cv::Mat clean;
    b.time(b.stage("morphology (close, open)", "CPU", input), record,
           [&] { clean = ds::cleanBinary(t.binary); });
    ds::RegionMap regions;
    b.time(b.stage("connected regions", "CPU", input), record,
           [&] { regions = ds::labelRegions(clean, std::max(0, s.minArea)); });
    b.time(b.stage("shape features, every region", "CPU", input), record, [&] {
      for (const ds::RegionStats& r : regions.stats) {
        const ds::RegionFeatures f = ds::computeRegionFeatures(regions.labels(r.box), r.id);
        volatile float sink = ds::shapeFeatureVector(f)[0];
        (void)sink;
      }
    });

    // And all of them together, as the pipeline runs them.
    ds::FrameResult result;
    b.time(b.stage("segment and measure, all of the above", "CPU", input), record,
           [&] { result = pipeline.measure(frame); });

    const ds::Detection* d = result.primaryDetection();
    if (d == nullptr || d->status == ds::DetectionStatus::CutOff) continue;
    if (record) recognised++;
    b.time(b.stage("shape: classify one object", "CPU", input), record,
           [&] { pipeline.shape().classify(frame, *d); });
    b.time(b.stage("upright crop of one object", "CPU", input), record,
           [&] { ds::uprightCrop(frame, d->features); });
    for (const bool coreMl : providers(o)) {
      if (embedding.count(coreMl)) {
        b.time(b.stage("embedding: classify one object", providerLabel(coreMl), input), record,
               [&] { embedding[coreMl]->classify(frame, *d); });
      }
      if (cnn.count(coreMl)) {
        b.time(b.stage("CNN: classify one object", providerLabel(coreMl), input), record,
               [&] { cnn[coreMl]->classify(frame, *d); });
      }
    }
  }
  const std::size_t timed = paths.size() - std::min(paths.size(), static_cast<std::size_t>(o.warmup));
  std::printf("  %zu frames timed, %d of them with a whole object to recognise\n", timed, recognised);
}

// ---------------------------------------------------------------------------
// The geometry and depth stages
// ---------------------------------------------------------------------------

std::vector<cv::Point> toPixels(const std::vector<cv::Point2f>& points) {
  std::vector<cv::Point> out;
  for (const cv::Point2f& p : points) out.emplace_back(cvRound(p.x), cvRound(p.y));
  return out;
}

// The calibration, scaled to the recording's frame size if it differs.
ds::CameraCalibration calibrationFor(const Options& o, cv::Size frameSize) {
  ds::CameraCalibration c = ds::loadCalibration(o.calib);
  if (c.imageSize != frameSize) c = ds::scaleCalibration(c, frameSize);
  return c;
}

// The first frame of a recording, for its size; empty if it cannot be read.
cv::Mat firstFrame(const std::string& path) {
  cv::Mat frame;
  try {
    tools::FrameSource source(path);
    source.read(frame);
  } catch (const std::exception&) {
    frame.release();
  }
  return frame;
}

void benchBoard(const Options& o, Bench& b) {
  const char* name = "checkerboard pose (corners, solvePnP)";
  if (!fs::exists(o.board)) return b.skip(name, "CPU", "no recording at " + o.board);
  tools::FrameSource source(o.board);
  const std::string input = fs::path(o.board).filename().string();
  const ds::BoardSpec board;
  const std::vector<cv::Point3f> world = ds::boardPoints(board);
  std::optional<ds::CameraCalibration> calib;
  cv::Mat frame;
  int found = 0, timed = 0;
  for (int k = 0; k < o.warmup + o.arFrames && source.read(frame); k++) {
    if (!calib) calib = calibrationFor(o, frame.size());
    const bool record = k >= o.warmup;
    std::optional<ds::Pose> pose;
    b.time(b.stage(name, "CPU", input), record, [&] {
      const auto corners = ds::findBoardCorners(frame, board.innerCorners);
      if (corners) pose = ds::solvePose(world, *corners, *calib);
    });
    if (record) {
      timed++;
      if (pose) found++;
    }
  }
  std::printf("  %s: board found in %d of %d frames timed\n", input.c_str(), found, timed);
}

void benchMarkers(const Options& o, Bench& b) {
  const char* name = "marker poses (ArUco, solvePnP)";
  if (!ds::markersAvailable()) return b.skip(name, "CPU", "this build has no ArUco support");
  if (!fs::exists(o.markers)) return b.skip(name, "CPU", "no recording at " + o.markers);
  tools::FrameSource source(o.markers);
  const std::string input = fs::path(o.markers).filename().string();
  std::optional<ds::CameraCalibration> calib;
  cv::Mat frame;
  int found = 0, timed = 0;
  for (int k = 0; k < o.warmup + o.arFrames && source.read(frame); k++) {
    if (!calib) calib = calibrationFor(o, frame.size());
    const bool record = k >= o.warmup;
    std::size_t n = 0;
    b.time(b.stage(name, "CPU", input), record, [&] { n = ds::detectMarkers(frame, *calib).size(); });
    if (record) {
      timed++;
      if (n > 0) found++;
    }
  }
  std::printf("  %s: markers found in %d of %d frames timed\n", input.c_str(), found, timed);
}

// The painting, tracked as a replay tracks it, and on the first frames also
// depth, the stabiliser, drawing the scene and occlusion: the whole AR
// replay with --occlusion, stage by stage.
void benchPainting(const Options& o, Bench& b, DepthNets& depth) {
  const char* tracked = "painting pose (SIFT match, then tracking)";
  const char* detected = "painting pose (SIFT match every frame)";
  if (!fs::exists(o.painting)) return b.skip(tracked, "CPU", "no recording at " + o.painting);
  const cv::Mat picture = cv::imread(o.reference, cv::IMREAD_COLOR);
  if (picture.empty()) return b.skip(tracked, "CPU", "cannot read the painting " + o.reference);

  const cv::Mat canvas = ds::coverCanvas(picture, ds::boardImageSize());
  ds::FeatureTarget tracker(canvas, ds::boardImageSheet(), ds::FeatureType::Sift);
  ds::FeatureTarget matcher(canvas, ds::boardImageSheet(), ds::FeatureType::Sift);
  const std::vector<cv::Point3f> sheet = ds::boardImageSheet().corners();

  tools::FrameSource source(o.painting);
  const double fps = source.fps();
  const std::string input = fs::path(o.painting).filename().string();
  std::optional<ds::CameraCalibration> calib;
  ds::DepthStabiliser stabiliser;
  double keptScale = 0.0;
  cv::Mat frame, raw, layer, sceneDepth, lift, mask, hidden, composite;
  int found = 0, timed = 0, byTracking = 0;

  for (int k = 0; k < o.warmup + o.arFrames && source.read(frame); k++) {
    if (!calib) calib = calibrationFor(o, frame.size());
    const bool record = k >= o.warmup;

    std::optional<ds::Pose> pose;
    b.time(b.stage(tracked, "CPU", input), record, [&] { pose = tracker.locate(frame, *calib); });
    b.time(b.stage(detected, "CPU", input), record, [&] {
      matcher.reset();
      matcher.locate(frame, *calib);
    });
    if (record) {
      timed++;
      if (pose) found++;
      if (pose && tracker.lastStats().tracked) byTracking++;
    }

    if (k >= o.warmup + o.depthFrames) continue;
    if (depth.byProvider.empty()) continue;
    for (const auto& entry : depth.byProvider) {
      ds::DepthEstimator& net = *entry.second;
      cv::Mat estimate;
      b.time(b.stage("depth network", providerLabel(entry.first),
                     input + ", " + sizeName(net.inputSize()) + " input"),
             record, [&] { estimate = net.estimate(frame); });
      // the stabiliser and occlusion run on the CPU's map when there is one
      if (&net == depth.get(false) || depth.get(false) == nullptr) raw = estimate;
    }
    b.time(b.stage("depth stabiliser", "CPU", input), record, [&] { stabiliser.process(raw); });
    if (!pose) continue;

    frame.copyTo(layer);
    b.time(b.stage("AR scene, drawn with its depth", "CPU", input), record, [&] {
      sceneDepth = cv::Mat::zeros(frame.size(), CV_32F);
      ds::drawMesh(layer, ds::buildScene(k / fps), *pose, *calib, ds::RenderStyle::Solid, &sceneDepth);
    });
    b.time(b.stage("occlusion (plane fit, mask, composite)", "CPU", input), record, [&] {
      lift = ds::sceneLift(sceneDepth, *pose, *calib);
      mask = cv::Mat::zeros(frame.size(), CV_8U);
      cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{toPixels(ds::projectPoints(sheet, *pose, *calib))},
                   cv::Scalar(255));
      const ds::PlaneDepth plane = ds::fitPlaneDepth(stabiliser.smoothed(), mask,
                                                     ds::planeInverseDepth(frame.size(), *pose, *calib));
      if (plane.scale > 0.0) keptScale = plane.scale;
      hidden = ds::occlusionMask(stabiliser.smoothed(), plane, lift, keptScale);
      composite = ds::compositeOccluded(frame, layer, hidden);
    });
  }
  std::printf("  %s: painting found in %d of %d frames timed, %d of them by tracking\n", input.c_str(),
              found, timed, byTracking);
}

void benchAr(const Options& o, Bench& b, DepthNets& depth) {
  std::printf("\nGeometry and depth stages\n");
  benchBoard(o, b);
  benchPainting(o, b, depth);
  benchMarkers(o, b);
  if (depth.byProvider.empty()) {
    for (const bool coreMl : providers(o)) b.skip("depth network", providerLabel(coreMl), depth.why);
    b.skip("occlusion (plane fit, mask, composite)", "CPU", "no depth: " + depth.why);
  }
}

// ---------------------------------------------------------------------------
// The stabiliser
// ---------------------------------------------------------------------------

// How much the picture changes from each frame to the next: the mean
// absolute difference of grey levels, at 320 pixels across so that sensor
// noise averages out. change[i] is between frames i - 1 and i; change[0] is 0.
std::vector<double> pictureChange(const std::string& path) {
  tools::FrameSource source(path);
  std::vector<double> change;
  cv::Mat frame, small, grey, previous;
  while (source.read(frame)) {
    const int w = 320;
    const int h = std::max(1, cvRound(static_cast<double>(frame.rows) * w / frame.cols));
    cv::resize(frame, small, cv::Size(w, h), 0, 0, cv::INTER_AREA);
    cv::cvtColor(small, grey, cv::COLOR_BGR2GRAY);
    grey.convertTo(grey, CV_32F);
    change.push_back(previous.empty() ? 0.0 : cv::mean(cv::abs(grey - previous))[0]);
    previous = grey.clone();
  }
  return change;
}

// A run of frames, first to last inclusive, in one recording.
struct Stretch {
  std::string kind;  // "stillest", "typical", "busiest"
  std::string recording;
  int first = 0, last = 0;
  double change = 0.0;  // mean picture change a frame over it
  bool still = false;   // every frame under the still threshold
};

// The mean change over the frame pairs inside frames [first, first + n).
double meanChange(const std::vector<double>& change, int first, int n) {
  double sum = 0.0;
  for (int i = first + 1; i < first + n; i++) sum += change[static_cast<std::size_t>(i)];
  return sum / (n - 1);
}

struct FlickerRow {
  Stretch stretch;
  std::string depthProvider;
  // Normalised frame by frame; with only the stabiliser's smoothed bounds;
  // through the whole stabiliser.
  ds::Flicker perFrame, boundsOnly, stabilised;
};

// Depth on every frame of a stretch, normalised frame by frame and through
// the stabiliser, which first sees the frames before the stretch so its
// history has built up. Also through a stabiliser that smooths only its
// bounds (a blend weight of 1 takes every pixel's new value as it is), to
// tell the two stages' shares apart.
FlickerRow measureStretch(const Options& o, const Stretch& s, ds::DepthEstimator& net) {
  tools::FrameSource source(s.recording);
  ds::DepthStabiliser stabiliser;
  ds::DepthStabiliser boundsOnly(0.01f, 1.0f, 1.0f);  // the default bounds rate
  std::vector<cv::Mat> perFrame, bounds, stabilised;
  const int start = std::max(0, s.first - o.stretchWarmup);
  cv::Mat frame;
  for (int k = 0; k <= s.last && source.read(frame); k++) {
    if (k < start) continue;
    const cv::Mat raw = net.estimate(frame);
    const cv::Mat steady = stabiliser.process(raw);
    const cv::Mat bounded = boundsOnly.process(raw);
    if (k >= s.first) {
      perFrame.push_back(ds::normaliseDepth(raw));
      bounds.push_back(bounded);
      stabilised.push_back(steady);
    }
  }
  FlickerRow row;
  row.stretch = s;
  row.depthProvider = ds::executionProviderName(net.provider());
  row.perFrame = ds::measureFlicker(perFrame);
  row.boundsOnly = ds::measureFlicker(bounds);
  row.stabilised = ds::measureFlicker(stabilised);
  return row;
}

std::vector<FlickerRow> benchFlicker(const Options& o, DepthNets& depth) {
  std::printf("\nThe depth stabiliser\n");
  ds::DepthEstimator* net = depth.preferred();
  if (net == nullptr) {
    std::printf("  skipped: no depth (%s)\n", depth.why.c_str());
    return {};
  }

  // Find the stretches by how much the picture changes, across every
  // recording given.
  const int n = o.stretch;
  std::optional<Stretch> longestStill;
  int longestLength = 0;
  std::vector<Stretch> candidates;
  std::map<std::string, std::vector<double>> changes;
  for (const std::string& path : {o.board, o.painting, o.markers}) {
    if (!fs::exists(path) || changes.count(path)) continue;
    const std::vector<double> c = pictureChange(path);
    changes[path] = c;
    const int frames = static_cast<int>(c.size());
    std::printf("  %s: %d frames, the picture changes by %.1f grey levels a frame (median)\n",
                fs::path(path).filename().string().c_str(), frames, percentile(c, 50.0));
    // the longest run in which every frame is still
    int runStart = 0;
    for (int i = 1; i <= frames; i++) {
      const bool still = i < frames && c[static_cast<std::size_t>(i)] < o.stillChange;
      if (still) continue;
      const int length = i - runStart;  // frames runStart .. i - 1
      if (length >= n && length > longestLength) {
        // the whole run, up to three stretches long
        const int kept = std::min(length, 3 * n);
        longestStill = Stretch{"still", path, runStart, runStart + kept - 1, meanChange(c, runStart, kept), true};
        longestLength = length;
      }
      runStart = i;
    }
    for (int first = 0; first + n <= frames; first++) {
      candidates.push_back(Stretch{"", path, first, first + n - 1, meanChange(c, first, n), false});
    }
  }
  if (candidates.empty()) {
    std::printf("  skipped: no recording has %d frames\n", n);
    return {};
  }

  std::vector<Stretch> stretches;
  if (longestStill) {
    stretches.push_back(*longestStill);
    std::printf("  still: %s frames %d-%d, every frame changing by under %.1f grey levels\n",
                fs::path(longestStill->recording).filename().string().c_str(), longestStill->first,
                longestStill->last, o.stillChange);
  } else {
    Stretch s = *std::min_element(candidates.begin(), candidates.end(),
                                  [](const Stretch& a, const Stretch& c) { return a.change < c.change; });
    s.kind = "stillest";
    stretches.push_back(s);
    std::printf("  No still stretch: no %d frames in a row change by under %.1f grey levels a frame,\n"
                "  because the recordings are handheld. Measured instead on the stillest %d frames,\n"
                "  %s %d-%d, where the picture still changes by %.2f a frame.\n",
                n, o.stillChange, n, fs::path(s.recording).filename().string().c_str(), s.first, s.last,
                s.change);
  }
  // Typical and busiest, in the recording the still stretch came from, so
  // the three share a scene.
  std::vector<Stretch> same;
  for (const Stretch& c : candidates) {
    if (c.recording == stretches[0].recording) same.push_back(c);
  }
  std::sort(same.begin(), same.end(), [](const Stretch& a, const Stretch& c) { return a.change < c.change; });
  Stretch typical = same[same.size() / 2];
  typical.kind = "typical";
  Stretch busiest = same.back();
  busiest.kind = "busiest";
  stretches.push_back(typical);
  stretches.push_back(busiest);

  std::vector<FlickerRow> rows;
  for (const Stretch& s : stretches) rows.push_back(measureStretch(o, s, *net));
  return rows;
}

// ---------------------------------------------------------------------------
// Output
// ---------------------------------------------------------------------------

void printLatency(const Options& o, const Bench& b) {
  std::printf("\nLatency in milliseconds, after %d warm-up frames per section (recognition: per object)\n\n",
              o.warmup);
  std::printf("  %-42s %-8s %6s %8s %8s  %s\n", "stage", "on", "frames", "median", "p90", "input");
  for (const Stage& s : b.stages()) {
    if (s.ms.empty()) continue;
    std::printf("  %-42s %-8s %6zu %8.2f %8.2f  %s\n", s.name.c_str(), s.provider.c_str(), s.ms.size(),
                percentile(s.ms, 50.0), percentile(s.ms, 90.0), s.input.c_str());
  }
  // The stages that could not run, after those that did.
  bool header = false;
  for (const Stage& s : b.stages()) {
    if (!s.ms.empty()) continue;
    if (!header) std::printf("\n  Skipped\n");
    header = true;
    std::printf("  %-42s %-8s  %s\n", s.name.c_str(), s.provider.c_str(),
                s.skipped.empty() ? "no frames" : s.skipped.c_str());
  }
}

void writeLatencyCsv(const std::string& path, const Bench& b) {
  std::ofstream out(path);
  if (!out) throw std::runtime_error("cannot write " + path);
  out << "stage,provider,input,frames,median_ms,p90_ms,mean_ms,skipped\n";
  for (const Stage& s : b.stages()) {
    double mean = 0.0;
    for (double v : s.ms) mean += v;
    if (!s.ms.empty()) mean /= static_cast<double>(s.ms.size());
    char nums[128];
    std::snprintf(nums, sizeof(nums), "%zu,%.3f,%.3f,%.3f", s.ms.size(), percentile(s.ms, 50.0),
                  percentile(s.ms, 90.0), mean);
    out << csvField(s.name) << ',' << csvField(s.provider) << ',' << csvField(s.input) << ',' << nums << ','
        << csvField(s.ms.empty() ? s.skipped : "") << '\n';
  }
  std::printf("\n  Written to %s\n", path.c_str());
}

void printFlicker(const std::vector<FlickerRow>& rows) {
  if (rows.empty()) return;
  std::printf("\nDepth change from frame to frame, in grey levels of the 8-bit depth map (depth on %s)\n\n",
              rows[0].depthProvider.c_str());
  std::printf("  %-9s %-11s %-8s %7s | %-15s | %-15s | %-15s | %s\n", "stretch", "recording", "frames", "picture",
              "per frame", "bounds only", "stabilised", "stabilised");
  std::printf("  %-9s %-11s %-8s %7s | %7s %7s | %7s %7s | %7s %7s | %s\n", "", "", "", "change", "change", "drift",
              "change", "drift", "change", "drift", "/ per frame");
  for (const FlickerRow& r : rows) {
    const double ratio = r.perFrame.meanChange > 0 ? r.stabilised.meanChange / r.perFrame.meanChange : 0.0;
    const std::string frames = std::to_string(r.stretch.first) + "-" + std::to_string(r.stretch.last);
    std::printf("  %-9s %-11s %-8s %7.2f | %7.3f %7.3f | %7.3f %7.3f | %7.3f %7.3f | %10.0f%%\n",
                r.stretch.kind.c_str(), fs::path(r.stretch.recording).filename().string().c_str(), frames.c_str(),
                r.stretch.change, r.perFrame.meanChange, r.perFrame.drift, r.boundsOnly.meanChange,
                r.boundsOnly.drift, r.stabilised.meanChange, r.stabilised.drift, 100.0 * ratio);
  }
  std::printf(
      "\n  picture change: mean absolute change of the grey picture a frame. change: mean absolute\n"
      "  change of the depth map a frame, everything included. drift: the part that moves the whole\n"
      "  map at once. per frame: each map normalised on its own range. bounds only: the stabiliser's\n"
      "  smoothed bounds without its per-pixel smoothing. On a still stretch all change is flicker,\n"
      "  and the last column is how much of it is left; on a moving one most of the change is real,\n"
      "  and the last column is how much of it is kept.\n");
}

void writeFlickerCsv(const std::string& path, const std::vector<FlickerRow>& rows) {
  std::ofstream out(path);
  if (!out) throw std::runtime_error("cannot write " + path);
  out << "stretch,recording,first_frame,last_frame,still,picture_change,depth_provider,"
         "per_frame_change,per_frame_drift,bounds_only_change,bounds_only_drift,stabilised_change,"
         "stabilised_drift\n";
  for (const FlickerRow& r : rows) {
    char line[320];
    std::snprintf(line, sizeof(line), "%d,%d,%d,%.3f,%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n", r.stretch.first,
                  r.stretch.last, r.stretch.still ? 1 : 0, r.stretch.change, r.depthProvider.c_str(),
                  r.perFrame.meanChange, r.perFrame.drift, r.boundsOnly.meanChange, r.boundsOnly.drift,
                  r.stabilised.meanChange, r.stabilised.drift);
    out << r.stretch.kind << ',' << csvField(fs::path(r.stretch.recording).filename().string()) << ',' << line;
  }
  std::printf("\n  Written to %s\n", path.c_str());
}

int run(const Options& o) {
  if (o.coreMl && !ds::executionProviderAvailable(ds::ExecutionProvider::CoreMl)) {
    std::printf("Core ML is not available in this build: timing the networks on the CPU only\n\n");
  }
  Bench b;
  if (wanted(o, "objects")) benchObjects(o, b);

  DepthNets depth;
  if (wanted(o, "ar") || wanted(o, "flicker")) {
    const cv::Mat first = firstFrame(o.painting);
    if (first.empty()) {
      depth.why = "cannot read " + o.painting + " for its frame size";
    } else {
      std::printf("%sLoading depth\n", wanted(o, "objects") ? "\n" : "");
      depth = loadDepth(o, first.size());
    }
  }
  if (wanted(o, "ar")) benchAr(o, b, depth);
  if (!b.stages().empty()) {
    printLatency(o, b);
    if (!o.csv.empty()) writeLatencyCsv(o.csv, b);
  }

  if (wanted(o, "flicker")) {
    const std::vector<FlickerRow> rows = benchFlicker(o, depth);
    printFlicker(rows);
    if (!o.flickerCsv.empty() && !rows.empty()) writeFlickerCsv(o.flickerCsv, rows);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const std::optional<Options> o = parseArgs(argc, argv);
    if (!o) {
      printUsage();
      return 0;
    }
    return run(*o);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "deskscope-bench: %s\n", e.what());
    return 1;
  }
}
