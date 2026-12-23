// The stabiliser runs on synthetic inverse-depth maps, so no network is
// needed: a fixed scene, made to flicker the way the network's output does,
// plus a step change standing in for an object moving.

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "deskscope/depth.h"

namespace {

using deskscope::DepthStabiliser;
using deskscope::measureFlicker;
using deskscope::normaliseDepth;

const cv::Size kSize(160, 120);
const cv::Rect kBox(40, 40, 40, 30);  // an object, nearer than the floor around it

// A desk receding from bottom (near, 4.0) to top (far, 1.0), with a box at
// 3.0 standing on it, in network units.
cv::Mat scene() {
  cv::Mat d(kSize, CV_32F);
  for (int y = 0; y < d.rows; y++) d.row(y).setTo(1.0f + 3.0f * y / (d.rows - 1));
  d(kBox).setTo(3.0f);
  return d;
}

// One frame of the scene as the network returns it from a motionless camera:
// a little noise on every pixel, and much more on the extremes, a few pixels
// on the nearest and farthest surfaces. Normalising each frame on its own
// takes its bounds from exactly those pixels, so their wobble rescales the
// whole map, which is the flicker the stabiliser exists to remove.
cv::Mat flickering(const cv::Mat& clean, cv::RNG& rng) {
  cv::Mat frame(clean.size(), CV_32F);
  rng.fill(frame, cv::RNG::NORMAL, 0.0, 0.006);
  frame += clean;
  frame(cv::Rect(0, kSize.height - 4, 4, 4)) += std::abs(rng.gaussian(0.04));  // nearest
  frame(cv::Rect(kSize.width - 4, 0, 4, 4)) -= std::abs(rng.gaussian(0.03));  // farthest
  return frame;
}

}  // namespace

TEST(DepthStabiliser, FirstFrameIsNormalisedOnItsOwnBounds) {
  cv::RNG rng(1);
  const cv::Mat frame = flickering(scene(), rng);
  DepthStabiliser stabiliser;
  EXPECT_FALSE(stabiliser.primed());
  const cv::Mat out = stabiliser.process(frame);
  EXPECT_TRUE(stabiliser.primed());
  ASSERT_EQ(out.type(), CV_8UC1);
  ASSERT_EQ(out.size(), kSize);
  // the same mapping as normaliseDepth, give or take float rounding
  cv::Mat diff;
  cv::absdiff(out, normaliseDepth(frame), diff);
  double worst = 0.0;
  cv::minMaxLoc(diff, nullptr, &worst);
  EXPECT_LE(worst, 1.0);
}

TEST(DepthStabiliser, SteadiesAFlickeringStillScene) {
  cv::RNG rng(2);
  const cv::Mat clean = scene();
  DepthStabiliser stabiliser;
  std::vector<cv::Mat> perFrame, stabilised;
  for (int i = 0; i < 80; i++) {
    const cv::Mat frame = flickering(clean, rng);
    const cv::Mat steady = stabiliser.process(frame);
    if (i >= 40) {  // after the history has built up
      perFrame.push_back(normaliseDepth(frame));
      stabilised.push_back(steady);
    }
  }
  const auto before = measureFlicker(perFrame);
  const auto after = measureFlicker(stabilised);
  EXPECT_LT(after.meanChange, 0.5 * before.meanChange)
      << "per-frame " << before.meanChange << ", stabilised " << after.meanChange;
  EXPECT_LT(after.drift, 0.5 * before.drift)
      << "per-frame " << before.drift << ", stabilised " << after.drift;
}

TEST(DepthStabiliser, FollowsARealChangeWithinAFrame) {
  cv::RNG rng(3);
  const cv::Mat still = scene();
  DepthStabiliser stabiliser;
  for (int i = 0; i < 40; i++) stabiliser.process(flickering(still, rng));
  const cv::Mat before = stabiliser.process(still);
  const double boxBefore = cv::mean(stabiliser.smoothed()(kBox))[0];

  // the box is lifted toward the camera, from 3.0 to 3.8: inside the scene's
  // range, so the bounds have no reason to move
  cv::Mat moved = still.clone();
  moved(kBox).setTo(3.8f);
  const cv::Mat after = stabiliser.process(moved);
  const double boxAfter = cv::mean(stabiliser.smoothed()(kBox))[0];
  EXPECT_GT(boxAfter - boxBefore, 0.9 * (3.8 - boxBefore))
      << "smoothed box went from " << boxBefore << " to " << boxAfter;

  // the 8-bit output shows the same jump
  const double levelsPerUnit = 255.0 / (stabiliser.boundsMax() - stabiliser.boundsMin());
  EXPECT_GT(cv::mean(after(kBox))[0] - cv::mean(before(kBox))[0],
            0.9 * (3.8 - boxBefore) * levelsPerUnit);

  // while the floor, which did not move, stays put
  const cv::Rect ground(100, 90, 40, 20);
  EXPECT_NEAR(cv::mean(after(ground))[0], cv::mean(before(ground))[0], 1.0);
}

TEST(DepthStabiliser, ResetForgetsTheHistory) {
  cv::RNG rng(4);
  DepthStabiliser stabiliser;
  for (int i = 0; i < 5; i++) stabiliser.process(flickering(scene(), rng));
  stabiliser.reset();
  EXPECT_FALSE(stabiliser.primed());
  EXPECT_TRUE(stabiliser.smoothed().empty());

  // a very different map is then taken on its own bounds
  const cv::Mat other = scene() * 10.0;
  stabiliser.process(other);
  double lo = 0.0, hi = 0.0;
  cv::minMaxLoc(other, &lo, &hi);
  EXPECT_FLOAT_EQ(stabiliser.boundsMin(), static_cast<float>(lo));
  EXPECT_FLOAT_EQ(stabiliser.boundsMax(), static_cast<float>(hi));
}

TEST(DepthStabiliser, StartsAgainWhenTheFrameSizeChanges) {
  DepthStabiliser stabiliser;
  stabiliser.process(scene());
  cv::Mat smaller;
  cv::resize(scene(), smaller, {80, 60});
  const cv::Mat out = stabiliser.process(smaller);
  EXPECT_EQ(out.size(), cv::Size(80, 60));
  EXPECT_EQ(stabiliser.smoothed().size(), cv::Size(80, 60));
}

TEST(DepthStabiliser, RejectsBadInputAndSettings) {
  DepthStabiliser stabiliser;
  EXPECT_THROW(stabiliser.process(cv::Mat()), std::invalid_argument);
  EXPECT_THROW(stabiliser.process(cv::Mat(4, 4, CV_8UC1)), std::invalid_argument);
  EXPECT_THROW(DepthStabiliser(0.0f), std::invalid_argument);
  EXPECT_THROW(DepthStabiliser(0.01f, 1.5f), std::invalid_argument);
  EXPECT_THROW(DepthStabiliser(0.01f, 0.5f, 0.2f), std::invalid_argument);  // moving below static
  EXPECT_THROW(DepthStabiliser(0.01f, 0.01f, 0.98f, 0.0f), std::invalid_argument);
}

TEST(MeasureFlicker, SeparatesLocalChangeFromDrift) {
  const cv::Size size(4, 2);
  const cv::Mat a(size, CV_32F, cv::Scalar(0.0f));
  const cv::Mat b(size, CV_32F, cv::Scalar(2.0f));  // everything up by 2: all drift
  cv::Mat c(size, CV_32F, cv::Scalar(2.0f));         // left half down 2, right half up 2
  c(cv::Rect(0, 0, 2, 2)).setTo(0.0f);
  c(cv::Rect(2, 0, 2, 2)).setTo(4.0f);
  const auto f = measureFlicker({a, b, c});
  EXPECT_DOUBLE_EQ(f.meanChange, 2.0);  // (2 + 2) / 2
  EXPECT_DOUBLE_EQ(f.drift, 1.0);       // (2 + 0) / 2
}

TEST(MeasureFlicker, StillSequenceHasNone) {
  const cv::Mat a(10, 10, CV_8UC1, cv::Scalar(77));
  const auto f = measureFlicker({a, a.clone(), a.clone()});
  EXPECT_EQ(f.meanChange, 0.0);
  EXPECT_EQ(f.drift, 0.0);
}

TEST(MeasureFlicker, RejectsMismatchedOrTooFewFrames) {
  const cv::Mat a(10, 10, CV_8UC1, cv::Scalar(0));
  EXPECT_THROW(measureFlicker({a}), std::invalid_argument);
  EXPECT_THROW(measureFlicker({a, cv::Mat(10, 12, CV_8UC1)}), std::invalid_argument);
  EXPECT_THROW(measureFlicker({a, cv::Mat(10, 10, CV_32FC1)}), std::invalid_argument);
  EXPECT_THROW(measureFlicker({cv::Mat(10, 10, CV_8UC3), cv::Mat(10, 10, CV_8UC3)}),
               std::invalid_argument);
}
