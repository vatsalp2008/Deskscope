#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "deskscope/onnx_model.h"
#include "deskscope/version.h"
#include "synthetic.h"

namespace {

using deskscope::ExecutionProvider;
using deskscope::ImagePreprocessing;
using deskscope::imageToTensor;
using deskscope::OnnxImageModel;

ImagePreprocessing sized(int width, int height) {
  ImagePreprocessing p;
  p.size = {width, height};
  return p;
}

// The value at (channel, y, x) of a 1x3xHxW tensor.
float at(const cv::Mat& t, int c, int y, int x) {
  return t.ptr<float>()[(static_cast<std::size_t>(c) * t.size[2] + y) * t.size[3] + x];
}

float maxAbsDifference(const cv::Mat& a, const cv::Mat& b) {
  const float* pa = a.ptr<float>();
  const float* pb = b.ptr<float>();
  float worst = 0.0f;
  for (std::size_t i = 0; i < a.total(); i++) worst = std::max(worst, std::fabs(pa[i] - pb[i]));
  return worst;
}

std::string modelPath(const std::string& name) { return std::string(DESKSCOPE_MODELS_DIR) + "/" + name; }

// Skips the calling test unless the build has ONNX Runtime and the model file
// is in models/.
#define REQUIRE_MODEL(path)                                                          \
  do {                                                                               \
    if (!OnnxImageModel::available()) GTEST_SKIP() << "built without ONNX Runtime"; \
    if (!std::filesystem::exists(path)) GTEST_SKIP() << (path) << " not found";      \
  } while (0)

}  // namespace

// ---------------------------------------------------------------------------
// Preprocessing: no network needed
// ---------------------------------------------------------------------------

TEST(ImageToTensor, IsOneByThreeByHeightByWidthFloat) {
  const cv::Mat t = imageToTensor(synthetic::noise({100, 80}, CV_8UC3, 1), sized(64, 48));
  ASSERT_EQ(t.dims, 4);
  EXPECT_EQ(t.size[0], 1);
  EXPECT_EQ(t.size[1], 3);
  EXPECT_EQ(t.size[2], 48);
  EXPECT_EQ(t.size[3], 64);
  EXPECT_EQ(t.type(), CV_32F);
  EXPECT_TRUE(t.isContinuous());
}

TEST(ImageToTensor, NormalisesWithImageNetStatisticsInRgbOrder) {
  const int b = 30, g = 120, r = 250;
  const cv::Mat image(10, 12, CV_8UC3, cv::Scalar(b, g, r));
  const cv::Mat t = imageToTensor(image, sized(12, 10));
  // red plane first, then green, then blue
  const float expected[3] = {(r / 255.0f - 0.485f) / 0.229f, (g / 255.0f - 0.456f) / 0.224f,
                             (b / 255.0f - 0.406f) / 0.225f};
  for (int c = 0; c < 3; c++) {
    for (int y = 0; y < 10; y++) {
      for (int x = 0; x < 12; x++) ASSERT_FLOAT_EQ(at(t, c, y, x), expected[c]) << "plane " << c;
    }
  }
}

TEST(ImageToTensor, UsesTheGivenMeanAndDeviation) {
  ImagePreprocessing p = sized(4, 4);
  p.mean = {0.5f, 0.5f, 0.5f};
  p.stddev = {0.5f, 0.5f, 0.5f};
  const cv::Mat black(4, 4, CV_8UC3, cv::Scalar::all(0));
  const cv::Mat white(4, 4, CV_8UC3, cv::Scalar::all(255));
  EXPECT_FLOAT_EQ(at(imageToTensor(black, p), 1, 2, 2), -1.0f);
  EXPECT_FLOAT_EQ(at(imageToTensor(white, p), 1, 2, 2), 1.0f);
}

TEST(ImageToTensor, LaysPixelsOutRowByRow) {
  // one pure-red pixel at x = 5, y = 2 on black
  cv::Mat image(4, 7, CV_8UC3, cv::Scalar::all(0));
  image.at<cv::Vec3b>(2, 5) = {0, 0, 255};
  ImagePreprocessing p = sized(7, 4);
  p.mean = {0.0f, 0.0f, 0.0f};
  p.stddev = {1.0f, 1.0f, 1.0f};
  const cv::Mat t = imageToTensor(image, p);
  const float* data = t.ptr<float>();
  for (int i = 0; i < 3 * 4 * 7; i++) {
    // only the red plane's element at index y * width + x is lit
    EXPECT_FLOAT_EQ(data[i], i == 2 * 7 + 5 ? 1.0f : 0.0f) << "index " << i;
  }
}

TEST(ImageToTensor, GreyFillsAllThreePlanes) {
  const cv::Mat grey = synthetic::noise({16, 12}, CV_8UC1, 2);
  cv::Mat bgr;
  cv::cvtColor(grey, bgr, cv::COLOR_GRAY2BGR);
  EXPECT_EQ(maxAbsDifference(imageToTensor(grey, sized(16, 12)), imageToTensor(bgr, sized(16, 12))),
            0.0f);
}

TEST(ImageToTensor, ShrinksByAveragingAndEnlargesBilinearly) {
  // compared with OpenCV's resize followed by the same normalisation
  auto check = [](cv::Size from, cv::Size to, int interpolation) {
    const cv::Mat image = synthetic::noise(from, CV_8UC3, 3);
    cv::Mat resized;
    cv::resize(image, resized, to, 0, 0, interpolation);
    const ImagePreprocessing p = sized(to.width, to.height);
    EXPECT_EQ(maxAbsDifference(imageToTensor(image, p), imageToTensor(resized, p)), 0.0f)
        << from << " to " << to;
  };
  check({300, 200}, {100, 80}, cv::INTER_AREA);    // shrinking both ways
  check({50, 40}, {100, 80}, cv::INTER_LINEAR);    // enlarging
  check({150, 40}, {100, 80}, cv::INTER_LINEAR);   // narrower but taller
}

TEST(ImageToTensor, RejectsBadInput) {
  const cv::Mat good(8, 8, CV_8UC3, cv::Scalar::all(100));
  EXPECT_THROW(imageToTensor(cv::Mat(), sized(4, 4)), std::invalid_argument);
  EXPECT_THROW(imageToTensor(cv::Mat(8, 8, CV_16UC3), sized(4, 4)), std::invalid_argument);
  EXPECT_THROW(imageToTensor(cv::Mat(8, 8, CV_8UC4), sized(4, 4)), std::invalid_argument);
  EXPECT_THROW(imageToTensor(good, sized(0, 4)), std::invalid_argument);
  ImagePreprocessing p = sized(4, 4);
  p.stddev[1] = 0.0f;
  EXPECT_THROW(imageToTensor(good, p), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// The runner
// ---------------------------------------------------------------------------

TEST(OnnxImageModel, IsAvailableExactlyWhenBuiltWithOnnxRuntime) {
  EXPECT_EQ(OnnxImageModel::available(), deskscope::hasOnnxRuntime());
  EXPECT_EQ(deskscope::executionProviderAvailable(ExecutionProvider::Cpu),
            deskscope::hasOnnxRuntime());
}

TEST(OnnxImageModel, ConstructingWithoutOnnxRuntimeThrows) {
  if (OnnxImageModel::available()) GTEST_SKIP() << "built with ONNX Runtime";
  EXPECT_FALSE(deskscope::executionProviderAvailable(ExecutionProvider::CoreMl));
  EXPECT_THROW(OnnxImageModel(modelPath("resnet18_embedding.onnx")), std::runtime_error);
}

TEST(OnnxImageModel, MissingFileThrows) {
  if (!OnnxImageModel::available()) GTEST_SKIP() << "built without ONNX Runtime";
  EXPECT_THROW(OnnxImageModel(modelPath("no_such_model.onnx")), std::runtime_error);
}

TEST(OnnxImageModel, EmbeddingReturns512Values) {
  const std::string path = modelPath("resnet18_embedding.onnx");
  REQUIRE_MODEL(path);
  const OnnxImageModel model(path);
  EXPECT_EQ(model.outputSize(), 512u);
  EXPECT_EQ(model.provider(), ExecutionProvider::Cpu);
  const std::vector<float> embedding = model.run(synthetic::shapesScene());
  ASSERT_EQ(embedding.size(), 512u);
  // the values come after a ReLU and an average pool
  for (float v : embedding) EXPECT_GE(v, 0.0f);
}

TEST(OnnxImageModel, EmbeddingMatchesPyTorchOnTheFixture) {
  const std::string path = modelPath("resnet18_embedding.onnx");
  REQUIRE_MODEL(path);
  const std::string fixtures = DESKSCOPE_FIXTURES_DIR;
  const cv::Mat image = cv::imread(fixtures + "/embedding_input.png", cv::IMREAD_COLOR);
  ASSERT_FALSE(image.empty());
  std::ifstream in(fixtures + "/embedding_expected.txt");
  ASSERT_TRUE(in.is_open());
  std::vector<float> expected;
  for (std::string line; std::getline(in, line);) {
    if (!line.empty() && line[0] != '#') expected.push_back(std::stof(line));
  }
  ASSERT_EQ(expected.size(), 512u);

  const std::vector<float> got = OnnxImageModel(path).run(image);
  ASSERT_EQ(got.size(), expected.size());
  float worst = 0.0f;
  for (std::size_t i = 0; i < got.size(); i++) worst = std::max(worst, std::fabs(got[i] - expected[i]));
  // Float rounding differs between ONNX Runtime and PyTorch by about 1e-5.
  // A preprocessing mismatch, such as BGR fed as RGB or a different resize,
  // moves the values by 1e-2 or more.
  EXPECT_LT(worst, 1e-4f);
  RecordProperty("max_abs_difference", std::to_string(worst));
}

TEST(OnnxImageModel, RejectsPreprocessingThatDoesNotFitTheNetwork) {
  const std::string path = modelPath("resnet18_embedding.onnx");
  REQUIRE_MODEL(path);
  // the exported embedding takes exactly 224x224
  EXPECT_THROW(OnnxImageModel(path, sized(256, 256)), std::invalid_argument);
}

TEST(OnnxImageModel, ClassifierReturnsOneProbabilityPerLabel) {
  const std::string path = modelPath("object_classifier.onnx");
  REQUIRE_MODEL(path);
  std::ifstream labelsFile(modelPath("object_classifier.labels.txt"));
  ASSERT_TRUE(labelsFile.is_open()) << "the classifier's labels file is missing";
  std::size_t labels = 0;
  for (std::string line; std::getline(labelsFile, line);) labels += line.empty() ? 0 : 1;

  const OnnxImageModel model(path);
  EXPECT_EQ(model.outputSize(), labels);
  const std::vector<float> p = model.run(synthetic::shapesScene());
  ASSERT_EQ(p.size(), labels);
  for (float v : p) {
    EXPECT_GE(v, 0.0f);
    EXPECT_LE(v, 1.0f);
  }
  EXPECT_NEAR(std::accumulate(p.begin(), p.end(), 0.0), 1.0, 1e-4);
}
