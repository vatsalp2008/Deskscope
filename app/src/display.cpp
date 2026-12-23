#include "display.h"

#include <algorithm>
#include <cstdio>

#include <opencv2/imgproc.hpp>

#include "deskscope/overlay.h"

namespace app {

namespace {

const cv::Scalar kWhite(255, 255, 255);
const cv::Scalar kMessage(80, 230, 255);
const cv::Scalar kBar(28, 28, 28);
constexpr double kTextScale = 0.5;
constexpr int kLineHeight = 21;
constexpr int kBarHeight = 3 * kLineHeight + 12;

std::string plural(std::size_t n, const char* word) {
  return std::to_string(n) + " " + word + (n == 1 ? "" : "s");
}

// Text scaled down, if need be, to fit across the image with the same margin
// on the right as on the left, so a long path or message stays readable
// instead of running off the edge.
void drawFitted(cv::Mat& img, const std::string& text, cv::Point origin, double scale,
                const cv::Scalar& colour) {
  int baseline = 0;
  const int width = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, scale, 1, &baseline).width;
  const int maxWidth = img.cols - 2 * origin.x;
  if (width > maxWidth && width > 0) scale = std::max(0.3, scale * maxWidth / width);
  deskscope::drawOutlinedText(img, text, origin, scale, colour);
}

// Shrinks the inset to a third of the frame's width and puts it in the
// bottom-right corner, framed, with a caption. A corner rather than a second
// window, so the stage and the result are seen together and nothing has to
// be arranged on screen.
void drawInset(cv::Mat& frame, const cv::Mat& inset, const std::string& caption) {
  const int w = frame.cols / 3;
  const int h = inset.rows * w / inset.cols;
  const int margin = 10;
  const cv::Rect where(frame.cols - w - margin, frame.rows - h - margin, w, h);
  if (where.x < 0 || where.y < 0 || w <= 0 || h <= 0) return;

  cv::Mat small;
  cv::resize(inset, small, where.size(), 0, 0, cv::INTER_AREA);
  small.copyTo(frame(where));
  cv::rectangle(frame, where, cv::Scalar(0, 0, 0), 3);
  cv::rectangle(frame, where, kWhite, 1);
  deskscope::drawOutlinedText(frame, caption, where.tl() + cv::Point(6, 16), 0.45, kWhite);
}

}  // namespace

cv::Mat renderView(const cv::Mat& frame, const LiveSession& session, const LoopStatus& loop,
                   deskscope::RegionPalette& palette) {
  const deskscope::FrameResult& r = session.result();

  // The status goes in a bar under the frame rather than over it, so it never
  // hides an object or collides with a label.
  cv::Mat canvas(frame.rows + kBarHeight, frame.cols, CV_8UC3, kBar);
  cv::Mat view = canvas(cv::Rect(0, 0, frame.cols, frame.rows));
  frame.copyTo(view);
  deskscope::drawDetections(view, r);

  switch (session.inset()) {
    case InsetView::Binary: {
      cv::Mat bgr;
      cv::cvtColor(r.binary, bgr, cv::COLOR_GRAY2BGR);
      drawInset(view, bgr, "binary");
      break;
    }
    case InsetView::Regions:
      drawInset(view, palette.colourise(r.regions.labels, r.regions.stats), "regions");
      break;
    case InsetView::Off:
      break;
  }

  const deskscope::Recogniser& rec = session.recogniser();
  const deskscope::ThresholdScale& scale = rec.scale();
  char buf[256];

  const std::string effect = loop.effect.empty() ? "" : "   effect: " + loop.effect;
  std::snprintf(buf, sizeof(buf), "%.0f fps   threshold %d   %s%s%s", loop.fps, r.threshold,
                loop.source.c_str(), effect.c_str(), loop.paused ? "   paused" : "");
  drawFitted(canvas, buf, cv::Point(10, frame.rows + kLineHeight), kTextScale, kWhite);

  std::string learning;
  if (session.autoLearn()) {
    const deskscope::AutoLearner& a = session.learner();
    learning = !rec.canLearn()   ? "   auto-learn waits"
               : a.collecting() ? "   auto-learn: hold still " + std::to_string(a.collected()) + "/" +
                                      std::to_string(a.settings().samples)
                                : "   auto-learn on";
  }

  // what the active recogniser knows, and how it names
  std::string knows;
  if (const deskscope::ObjectDB* db = rec.examples()) {
    knows = plural(db->size(), "example") + " of " + plural(db->labels().size(), "object");
  } else {
    knows = plural(rec.labels().size(), "object") + ", trained";
  }
  std::string how;
  if (rec.kind() == deskscope::RecogniserKind::Shape) {
    const deskscope::ShapeSettings& s = session.pipeline().shape().settings();
    how = "   " + (s.useKnn ? "vote of " + std::to_string(s.k) + " nearest" : std::string("nearest neighbour"));
  }
  char rule[64];
  if (scale.unknownAbove) {
    std::snprintf(rule, sizeof(rule), "unknown above %.2f %s", rec.threshold(), scale.unit);
  } else {
    std::snprintf(rule, sizeof(rule), "unknown below p %.2f", rec.threshold());
  }
  std::snprintf(buf, sizeof(buf), "[%s]  %s%s   %s%s", rec.name(), knows.c_str(), how.c_str(), rule,
                learning.c_str());
  drawFitted(canvas, buf, cv::Point(10, frame.rows + 2 * kLineHeight), kTextScale, kWhite);

  const std::string message = session.message();
  if (!message.empty()) {
    drawFitted(canvas, message, cv::Point(10, frame.rows + 3 * kLineHeight), kTextScale, kMessage);
  }
  return canvas;
}

}  // namespace app
