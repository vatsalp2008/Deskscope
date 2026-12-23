#include <gtest/gtest.h>

#include <opencv2/core/version.hpp>

#include "deskscope/version.h"

TEST(Version, MatchesTheProjectVersion) {
  EXPECT_EQ(deskscope::versionString(), DESKSCOPE_EXPECTED_VERSION);
}

TEST(Version, SummaryNamesTheLibrariesInThisBuild) {
  const std::string summary = deskscope::buildSummary();
  EXPECT_NE(summary.find(std::string("Deskscope ") + DESKSCOPE_EXPECTED_VERSION), std::string::npos);
  EXPECT_NE(summary.find(std::string("OpenCV ") + CV_VERSION), std::string::npos);
  const bool namesOnnx = summary.find("ONNX Runtime ") != std::string::npos &&
                         summary.find("no ONNX Runtime") == std::string::npos;
  EXPECT_EQ(namesOnnx, deskscope::hasOnnxRuntime());
}
