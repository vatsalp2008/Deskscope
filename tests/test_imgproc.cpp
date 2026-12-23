// Image filters: the blur, Sobel and magnitude against OpenCV, and the
// effects on simple inputs whose answer is known.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "deskscope/imgproc.h"
#include "synthetic.h"

namespace ds = deskscope;

namespace {

double maxAbsDiff(const cv::Mat& a, const cv::Mat& b) {
  cv::Mat d;
  cv::absdiff(a, b, d);
  double mx = 0.0;
  cv::minMaxLoc(d.reshape(1), nullptr, &mx);
  return mx;
}

cv::Rect interior(const cv::Mat& m) { return cv::Rect(1, 1, m.cols - 2, m.rows - 2); }

bool isUniform(const cv::Mat& m) {
  for (int c = 0; c < m.channels(); c++) {
    cv::Mat ch;
    cv::extractChannel(m, ch, c);
    double lo = 0, hi = 0;
    cv::minMaxLoc(ch, &lo, &hi);
    if (lo != hi) return false;
  }
  return true;
}

}  // namespace

// ---- blur ----

TEST(Blur5x5, MatchesSepFilter2DWithReplicatedBorders) {
  const cv::Mat k(std::vector<float>{1 / 16.f, 4 / 16.f, 6 / 16.f, 4 / 16.f, 1 / 16.f}, true);
  int seed = 1;
  for (const int type : {CV_8UC1, CV_8UC3}) {
    for (const cv::Size& size : {cv::Size(64, 48), cv::Size(7, 5), cv::Size(3, 2), cv::Size(1, 1)}) {
      const cv::Mat src = synthetic::noise(size, type, seed++);
      cv::Mat ref;
      cv::sepFilter2D(src, ref, CV_8U, k, k, cv::Point(-1, -1), 0, cv::BORDER_REPLICATE);
      const cv::Mat mine = ds::blur5x5(src);
      ASSERT_EQ(mine.type(), src.type());
      ASSERT_EQ(mine.size(), src.size());
      // Tolerance one grey level: both round the exact sum / 256 once, but
      // where it ends in exactly .5 this rounds half up and OpenCV may round
      // half to even.
      EXPECT_LE(maxAbsDiff(mine, ref), 1.0) << "type " << type << ", size " << size;
    }
  }
}

TEST(Blur5x5, LeavesAUniformImageUnchanged) {
  const cv::Mat src(20, 30, CV_8UC3, cv::Scalar(17, 128, 250));
  EXPECT_EQ(maxAbsDiff(ds::blur5x5(src), src), 0.0);
}

TEST(Blur5x5, RejectsInvalidInput) {
  EXPECT_THROW(ds::blur5x5(cv::Mat()), std::invalid_argument);
  EXPECT_THROW(ds::blur5x5(cv::Mat(4, 4, CV_16UC1, cv::Scalar(0))), std::invalid_argument);
  EXPECT_THROW(ds::blur5x5(cv::Mat(4, 4, CV_8UC2, cv::Scalar(0))), std::invalid_argument);
}

// ---- Sobel and magnitude ----

TEST(Sobel, XIsOpenCvSobelOverFourInTheInteriorAndZeroOnTheFrame) {
  for (const int type : {CV_8UC1, CV_8UC3}) {
    const cv::Mat src = synthetic::noise({40, 30}, type, 7);
    const cv::Mat mine = ds::sobelX3x3(src);
    ASSERT_EQ(mine.type(), CV_MAKETYPE(CV_16S, src.channels()));

    cv::Mat ref;
    cv::Sobel(src, ref, CV_32F, 1, 0, 3);  // unscaled [-1 0 1] x [1 2 1]

    // exact: the difference pass is exact and the smoothing pass truncates
    // toward zero, as an int conversion of ref / 4 does
    const cv::Mat r = ref(interior(ref)).reshape(1);
    const cv::Mat m = mine(interior(mine)).reshape(1);
    int mismatches = 0;
    for (int y = 0; y < r.rows; y++) {
      for (int x = 0; x < r.cols; x++) {
        if (m.at<short>(y, x) != static_cast<int>(r.at<float>(y, x) / 4.0f)) mismatches++;
      }
    }
    EXPECT_EQ(mismatches, 0);

    cv::Mat frame = mine.clone();
    frame(interior(frame)).setTo(cv::Scalar::all(0));
    EXPECT_EQ(cv::countNonZero(frame.reshape(1)), 0);
  }
}

TEST(Sobel, YIsWithinOneOfOpenCvSobelOverMinusFour) {
  for (const int type : {CV_8UC1, CV_8UC3}) {
    const cv::Mat src = synthetic::noise({40, 30}, type, 8);
    const cv::Mat mine = ds::sobelY3x3(src);
    ASSERT_EQ(mine.type(), CV_MAKETYPE(CV_16S, src.channels()));

    cv::Mat ref, mineF;
    cv::Sobel(src, ref, CV_32F, 0, 1, 3);
    mine.convertTo(mineF, CV_32F);
    // Tolerance: strictly under one level. The smoothing pass is divided by 4
    // and floored before the difference, so each of the two terms is low by
    // less than one level, and their difference is off by less than one. The
    // sign flips because this filter is positive up.
    const cv::Mat expected = ref * -0.25;
    EXPECT_LT(maxAbsDiff(mineF(interior(mineF)), expected(interior(expected))), 1.0);

    cv::Mat frame = mine.clone();
    frame(interior(frame)).setTo(cv::Scalar::all(0));
    EXPECT_EQ(cv::countNonZero(frame.reshape(1)), 0);
  }
}

TEST(Sobel, SignsFollowTheDocumentedDirections) {
  cv::Mat brightRight(9, 9, CV_8UC1, cv::Scalar(0));
  brightRight.colRange(5, 9).setTo(200);
  EXPECT_GT(ds::sobelX3x3(brightRight).at<short>(4, 4), 0);

  cv::Mat brightAbove(9, 9, CV_8UC1, cv::Scalar(0));
  brightAbove.rowRange(0, 4).setTo(200);
  EXPECT_GT(ds::sobelY3x3(brightAbove).at<short>(4, 4), 0);
}

TEST(Sobel, RejectsImagesSmallerThan3x3) {
  EXPECT_THROW(ds::sobelX3x3(cv::Mat(2, 5, CV_8UC1, cv::Scalar(0))), std::invalid_argument);
  EXPECT_THROW(ds::sobelY3x3(cv::Mat(5, 2, CV_8UC3, cv::Scalar(0))), std::invalid_argument);
}

TEST(GradientMagnitude, MatchesOpenCvMagnitudeTruncatedAndClamped) {
  for (const int type : {CV_16SC1, CV_16SC3}) {
    const cv::Mat sx = synthetic::noise({50, 40}, type, 11);
    const cv::Mat sy = synthetic::noise({50, 40}, type, 12);
    const cv::Mat mine = ds::gradientMagnitude(sx, sy);
    ASSERT_EQ(mine.type(), CV_MAKETYPE(CV_8U, sx.channels()));

    cv::Mat fx, fy, mag;
    sx.reshape(1).convertTo(fx, CV_32F);
    sy.reshape(1).convertTo(fy, CV_32F);
    cv::magnitude(fx, fy, mag);

    const cv::Mat m = mine.reshape(1);
    int offByMore = 0, inexact = 0;
    for (int y = 0; y < mag.rows; y++) {
      for (int x = 0; x < mag.cols; x++) {
        // Against OpenCV, within one level: its vectorised square root is not
        // correctly rounded, so where gx^2 + gy^2 is a perfect square (5, 12,
        // 13 for instance) it returns just under the integer and truncates
        // one level low.
        const int fromOpenCv = std::min(255, static_cast<int>(mag.at<float>(y, x)));
        if (std::abs(m.at<uchar>(y, x) - fromOpenCv) > 1) offByMore++;

        // Against a double-precision reference, exactly.
        const double gx = fx.at<float>(y, x), gy = fy.at<float>(y, x);
        const int exact = std::min(255, static_cast<int>(std::sqrt(gx * gx + gy * gy)));
        if (m.at<uchar>(y, x) != exact) inexact++;
      }
    }
    EXPECT_EQ(offByMore, 0);
    EXPECT_EQ(inexact, 0);
  }
}

TEST(GradientMagnitude, RejectsMismatchedInputs) {
  const cv::Mat a(5, 5, CV_16SC1, cv::Scalar(0));
  EXPECT_THROW(ds::gradientMagnitude(a, cv::Mat(5, 6, CV_16SC1, cv::Scalar(0))),
               std::invalid_argument);
  EXPECT_THROW(ds::gradientMagnitude(a, cv::Mat(5, 5, CV_16SC3, cv::Scalar(0))),
               std::invalid_argument);
  EXPECT_THROW(ds::gradientMagnitude(cv::Mat(5, 5, CV_8UC1, cv::Scalar(0)),
                                     cv::Mat(5, 5, CV_8UC1, cv::Scalar(0))),
               std::invalid_argument);
}

// ---- colour effects ----

TEST(InvertedGreyscale, MapsAGreyImageToItsNegative) {
  for (const int v : {0, 1, 100, 254, 255}) {
    const cv::Mat out = ds::invertedGreyscale(cv::Mat(6, 8, CV_8UC3, cv::Scalar::all(v)));
    ASSERT_EQ(out.type(), CV_8UC3);
    ASSERT_EQ(out.size(), cv::Size(8, 6));
    EXPECT_EQ(maxAbsDiff(out, cv::Mat(6, 8, CV_8UC3, cv::Scalar::all(255 - v))), 0.0);
  }
}

TEST(InvertedGreyscale, ReadsOnlyTheRedChannel) {
  const cv::Mat out = ds::invertedGreyscale(cv::Mat(4, 4, CV_8UC3, cv::Scalar(10, 20, 200)));
  EXPECT_EQ(out.at<cv::Vec3b>(2, 2), cv::Vec3b(55, 55, 55));
}

TEST(Sepia, KeepsBlackAndClampsWhite) {
  const cv::Mat black = ds::sepia(cv::Mat(5, 5, CV_8UC3, cv::Scalar::all(0)));
  EXPECT_EQ(cv::countNonZero(black.reshape(1)), 0);

  // the blue row of the matrix sums to 0.937; green and red rows exceed 1
  const cv::Mat white = ds::sepia(cv::Mat(5, 5, CV_8UC3, cv::Scalar::all(255)));
  ASSERT_EQ(white.type(), CV_8UC3);
  EXPECT_EQ(white.at<cv::Vec3b>(2, 2), cv::Vec3b(238, 255, 255));
}

TEST(Sepia, VignetteDarkensTheCorners) {
  const cv::Mat out = ds::sepia(cv::Mat(41, 61, CV_8UC3, cv::Scalar::all(160)), true);
  const cv::Vec3b centre = out.at<cv::Vec3b>(20, 30);
  const cv::Vec3b corner = out.at<cv::Vec3b>(0, 0);
  for (int c = 0; c < 3; c++) EXPECT_LT(corner[c], centre[c]);
}

TEST(BlurQuantize, SnapsToBucketFloors) {
  // bucket size 255 / 10 = 25, so 130 becomes 125 and 100 stays 100
  const cv::Mat out = ds::blurQuantize(cv::Mat(12, 12, CV_8UC3, cv::Scalar(130, 100, 3)), 10);
  ASSERT_EQ(out.type(), CV_8UC3);
  EXPECT_EQ(out.at<cv::Vec3b>(6, 6), cv::Vec3b(125, 100, 0));

  const cv::Mat noisy = ds::blurQuantize(synthetic::noise({32, 24}, CV_8UC3, 3), 4);
  const cv::Mat flat = noisy.reshape(1);
  for (int y = 0; y < flat.rows; y++) {
    for (int x = 0; x < flat.cols; x++) ASSERT_EQ(flat.at<uchar>(y, x) % 63, 0);
  }
}

TEST(BlurQuantize, RejectsFewerThanOneLevel) {
  EXPECT_THROW(ds::blurQuantize(cv::Mat(4, 4, CV_8UC3, cv::Scalar::all(0)), 0),
               std::invalid_argument);
}

TEST(ColourPop, LeavesEveryNeutralGreyUnchanged) {
  cv::Mat ramp(1, 256, CV_8UC3);
  for (int v = 0; v < 256; v++) ramp.at<cv::Vec3b>(0, v) = cv::Vec3b::all(static_cast<uchar>(v));
  EXPECT_EQ(maxAbsDiff(ds::colourPop(ramp, 0, 15), ramp), 0.0);
}

TEST(ColourPop, KeepsTheTargetHueAndGreysTheRest) {
  cv::Mat img(10, 20, CV_8UC3, cv::Scalar(255, 0, 0));        // blue, hue 120
  img.colRange(0, 10).setTo(cv::Scalar(0, 0, 255));           // red, hue 0
  const cv::Mat out = ds::colourPop(img, 0, 15);
  EXPECT_EQ(out.at<cv::Vec3b>(5, 5), cv::Vec3b(0, 0, 255));   // kept
  const cv::Vec3b grey = out.at<cv::Vec3b>(5, 15);
  EXPECT_EQ(grey[0], grey[1]);
  EXPECT_EQ(grey[1], grey[2]);
  EXPECT_EQ(grey[0], 29);                                     // 0.114 * 255, rounded

  // a band around 175 wraps round to keep red at 0 as well
  EXPECT_EQ(ds::colourPop(img, 175, 6).at<cv::Vec3b>(5, 5), cv::Vec3b(0, 0, 255));
}

TEST(ColourPop, RejectsAHueOutsideTheRange) {
  const cv::Mat img(4, 4, CV_8UC3, cv::Scalar::all(0));
  EXPECT_THROW(ds::colourPop(img, 180, 10), std::invalid_argument);
  EXPECT_THROW(ds::colourPop(img, -1, 10), std::invalid_argument);
  EXPECT_THROW(ds::colourPop(img, 0, -1), std::invalid_argument);
}

TEST(Cartoonise, KeepsSizeAndTypeAndAUniformImageUniform) {
  const cv::Mat noisy = ds::cartoonise(synthetic::noise({48, 32}, CV_8UC3, 5));
  EXPECT_EQ(noisy.type(), CV_8UC3);
  EXPECT_EQ(noisy.size(), cv::Size(48, 32));

  const cv::Mat flat = ds::cartoonise(cv::Mat(32, 32, CV_8UC3, cv::Scalar(40, 160, 90)));
  EXPECT_TRUE(isUniform(flat));
}

TEST(Cartoonise, RejectsBadParameters) {
  const cv::Mat img(8, 8, CV_8UC3, cv::Scalar::all(0));
  EXPECT_THROW(ds::cartoonise(img, 1), std::invalid_argument);
  EXPECT_THROW(ds::cartoonise(img, 8, 0.0f), std::invalid_argument);
}

// ---- depth effects ----

TEST(DepthEdgeMask, MarksExactlyTheColumnsBesideADepthStep) {
  cv::Mat depth(20, 64, CV_8UC1, cv::Scalar(50));
  depth.colRange(32, 64).setTo(200);
  const cv::Mat mask = ds::depthEdgeMask(depth, 40);
  ASSERT_EQ(mask.type(), CV_8UC1);
  ASSERT_EQ(mask.size(), depth.size());

  for (int y = 0; y < mask.rows; y++) {
    for (int x = 0; x < mask.cols; x++) {
      const bool onStep = (x == 31 || x == 32) && y > 0 && y < mask.rows - 1;
      ASSERT_EQ(mask.at<uchar>(y, x), onStep ? 255 : 0) << "at (" << x << ", " << y << ")";
    }
  }
}

TEST(DepthEdgeMask, RejectsAColourDepthMap) {
  EXPECT_THROW(ds::depthEdgeMask(cv::Mat(8, 8, CV_8UC3, cv::Scalar::all(0))),
               std::invalid_argument);
}

TEST(DepthFog, ZeroDensityAndNearPixelsAreUntouched) {
  const cv::Mat src = synthetic::noise({30, 20}, CV_8UC3, 9);
  const cv::Mat depth = synthetic::noise({30, 20}, CV_8UC1, 10);
  EXPECT_EQ(maxAbsDiff(ds::depthFog(src, depth, 0.0f), src), 0.0);

  const cv::Mat near(src.size(), CV_8UC1, cv::Scalar(255));
  EXPECT_EQ(maxAbsDiff(ds::depthFog(src, near, 5.0f), src), 0.0);
}

TEST(DepthFog, FarPixelsFadeIntoTheFog) {
  const cv::Mat src(10, 10, CV_8UC3, cv::Scalar(0, 0, 0));
  const cv::Mat far(10, 10, CV_8UC1, cv::Scalar(0));
  const cv::Mat out = ds::depthFog(src, far, 20.0f, cv::Scalar(210, 200, 190));
  ASSERT_EQ(out.type(), CV_8UC3);
  // exp(-20) leaves under a millionth of the original: within a level of the
  // fog colour, the level lost to truncation
  EXPECT_LE(maxAbsDiff(out, cv::Mat(10, 10, CV_8UC3, cv::Scalar(210, 200, 190))), 1.0);
}

TEST(DepthFog, RejectsMismatchedInputs) {
  const cv::Mat src(10, 10, CV_8UC3, cv::Scalar::all(0));
  EXPECT_THROW(ds::depthFog(src, cv::Mat(10, 11, CV_8UC1, cv::Scalar(0))), std::invalid_argument);
  EXPECT_THROW(ds::depthFog(src, cv::Mat(10, 10, CV_16UC1, cv::Scalar(0))), std::invalid_argument);
}

// ---- drawing ----

TEST(DrawSparkleStar, DrawsABrightCoreAndLeavesDistantPixelsAlone) {
  cv::Mat img(100, 100, CV_8UC3, cv::Scalar::all(0));
  ds::drawSparkleStar(img, {50, 50}, 10.0f, 0.3f, 1.0f);
  EXPECT_EQ(img.at<cv::Vec3b>(50, 50), cv::Vec3b(255, 255, 255));
  EXPECT_EQ(img.at<cv::Vec3b>(5, 5), cv::Vec3b(0, 0, 0));
  EXPECT_EQ(img.at<cv::Vec3b>(95, 95), cv::Vec3b(0, 0, 0));
}

TEST(DrawSparkleStar, ZeroBrightnessDrawsNothingAndBadImagesThrow) {
  cv::Mat img(40, 40, CV_8UC3, cv::Scalar::all(30));
  ds::drawSparkleStar(img, {20, 20}, 8.0f, 0.0f, 0.0f);
  EXPECT_EQ(maxAbsDiff(img, cv::Mat(40, 40, CV_8UC3, cv::Scalar::all(30))), 0.0);

  // partly outside the frame is fine
  ds::drawSparkleStar(img, {0, 39}, 8.0f, 0.0f, 1.0f);

  cv::Mat grey(10, 10, CV_8UC1, cv::Scalar(0));
  EXPECT_THROW(ds::drawSparkleStar(grey, {5, 5}, 3.0f, 0.0f, 1.0f), std::invalid_argument);
}
