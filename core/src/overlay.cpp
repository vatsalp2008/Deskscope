// Drawing detections. What is drawn and why is in overlay.h.

#include "deskscope/overlay.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include <opencv2/imgproc.hpp>

#include "checks.h"

namespace deskscope {

namespace {

constexpr int kFont = cv::FONT_HERSHEY_SIMPLEX;
const cv::Scalar kDetailColour(225, 225, 225);

// The box, axis and centroid at a given line weight. drawRegionFeatures in
// shape.h draws the same at one fixed weight; secondary objects are drawn
// lighter here so the primary stands out.
void drawShape(cv::Mat& img, const RegionFeatures& f, const cv::Scalar& colour, int thickness) {
  for (int i = 0; i < 4; i++) {
    cv::line(img, f.corners[i], f.corners[(i + 1) % 4], colour, thickness, cv::LINE_AA);
  }
  // the axis from one end of the box to the other; the centroid is not
  // midway along it on an asymmetric object
  const double ct = std::cos(f.theta), st = std::sin(f.theta);
  const cv::Point2d c = f.centroid;
  cv::line(img, cv::Point2d(c.x + f.minAlong * ct, c.y + f.minAlong * st),
           cv::Point2d(c.x + f.maxAlong * ct, c.y + f.maxAlong * st), colour, thickness, cv::LINE_AA);
  cv::circle(img, cv::Point(cvRound(c.x), cvRound(c.y)), thickness + 2, colour, -1, cv::LINE_AA);
}

// A filled disc with a question mark in it, on the centroid: the mark that
// the object is not one the database knows.
void drawUnknownBadge(cv::Mat& img, cv::Point2d at, int radius) {
  const cv::Point c(cvRound(at.x), cvRound(at.y));
  cv::circle(img, c, radius + 2, cv::Scalar(0, 0, 0), -1, cv::LINE_AA);
  cv::circle(img, c, radius, statusColour(DetectionStatus::Unknown), -1, cv::LINE_AA);
  const double scale = radius / 18.0;
  int baseline = 0;
  const cv::Size s = cv::getTextSize("?", kFont, scale, 2, &baseline);
  cv::putText(img, "?", cv::Point(c.x - s.width / 2, c.y + s.height / 2), kFont, scale,
              cv::Scalar(0, 0, 0), 2, cv::LINE_AA);
}

// The second line under a primary object's name: the numbers behind it, in
// the units of the recogniser that named it.
std::string detailLine(const Detection& d) {
  if (d.status == DetectionStatus::CutOff) return "touches the frame edge";
  if (!d.match || !d.score) return d.status == DetectionStatus::Unknown ? "nothing learned yet" : "";

  const bool unknown = d.status == DetectionStatus::Unknown;
  const char* label = d.match->label.c_str();
  const double score = *d.score;
  char buf[128];
  switch (d.by) {
    case RecogniserKind::Cnn:
      if (unknown) {
        std::snprintf(buf, sizeof(buf), "best %s, p %.2f", label, score);
      } else {
        std::snprintf(buf, sizeof(buf), "p %.2f", score);
      }
      return buf;
    case RecogniserKind::Embedding:
      if (unknown) {
        std::snprintf(buf, sizeof(buf), "nearest %s, cos %.2f", label, score);
      } else if (d.match->runnerUp) {
        std::snprintf(buf, sizeof(buf), "cos %.2f  next %.2f", score, *d.match->runnerUp);
      } else {
        std::snprintf(buf, sizeof(buf), "cos %.2f", score);
      }
      return buf;
    case RecogniserKind::Shape:
      break;
  }
  if (unknown) {
    std::snprintf(buf, sizeof(buf), "nearest %s, novelty %.1f", label, score);
  } else {
    std::snprintf(buf, sizeof(buf), "dist %.2f  novelty %.1f", d.match->distance, score);
  }
  return buf;
}

}  // namespace

cv::Scalar statusColour(DetectionStatus status) {
  switch (status) {
    case DetectionStatus::Known:
      return cv::Scalar(0, 220, 0);
    case DetectionStatus::Unknown:
      return cv::Scalar(0, 150, 255);
    case DetectionStatus::CutOff:
      break;
  }
  return cv::Scalar(40, 40, 235);
}

void drawOutlinedText(cv::Mat& img, const std::string& text, cv::Point origin, double scale,
                      const cv::Scalar& colour, int thickness) {
  detail::requireType(img, CV_8UC3, "drawOutlinedText");
  cv::putText(img, text, origin, kFont, scale, cv::Scalar(0, 0, 0), thickness + 3, cv::LINE_AA);
  cv::putText(img, text, origin, kFont, scale, colour, thickness, cv::LINE_AA);
}

void drawDetection(cv::Mat& img, const Detection& detection, bool primary) {
  detail::requireType(img, CV_8UC3, "drawDetection");

  const cv::Scalar colour = statusColour(detection.status);
  drawShape(img, detection.features, colour, primary ? 2 : 1);
  if (detection.status == DetectionStatus::Unknown) {
    drawUnknownBadge(img, detection.features.centroid, primary ? 13 : 9);
  }

  // The text goes above the box, centred on the object, so with several
  // objects in view it is obvious which name belongs to which; below the box
  // if there is no room above.
  float top = detection.features.corners[0].y, bottom = top;
  for (const cv::Point2f& p : detection.features.corners) {
    top = std::min(top, p.y);
    bottom = std::max(bottom, p.y);
  }

  const std::string name = detection.displayLabel();
  const std::string detail = primary ? detailLine(detection) : "";
  const double nameScale = primary ? 0.75 : 0.55;
  const double detailScale = 0.45;
  const int nameThickness = primary ? 2 : 1;

  int baseline = 0;
  const cv::Size nameSize = cv::getTextSize(name, kFont, nameScale, nameThickness, &baseline);
  const cv::Size detailSize = detail.empty() ? cv::Size(0, 0)
                                             : cv::getTextSize(detail, kFont, detailScale, 1, &baseline);
  const int gap = 6;
  const int block = nameSize.height + (detail.empty() ? 0 : detailSize.height + gap);

  int nameY, detailY;
  if (top - gap - block >= 0) {
    detailY = cvRound(top) - gap;
    nameY = detail.empty() ? detailY : detailY - detailSize.height - gap;
  } else {
    nameY = cvRound(bottom) + gap + nameSize.height;
    detailY = nameY + gap + detailSize.height;
  }

  const auto leftFor = [&](int width) {
    const int x = cvRound(detection.features.centroid.x) - width / 2;
    return std::clamp(x, 2, std::max(2, img.cols - width - 2));
  };
  drawOutlinedText(img, name, cv::Point(leftFor(nameSize.width), nameY), nameScale, colour,
                   nameThickness);
  if (!detail.empty()) {
    drawOutlinedText(img, detail, cv::Point(leftFor(detailSize.width), detailY), detailScale,
                     kDetailColour, 1);
  }
}

void drawDetections(cv::Mat& img, const FrameResult& result) {
  detail::requireType(img, CV_8UC3, "drawDetections");
  detail::require(result.binary.empty() || img.size() == result.binary.size(), "drawDetections",
                  "image is " + std::to_string(img.cols) + "x" + std::to_string(img.rows) +
                      " but the frame was " + std::to_string(result.binary.cols) + "x" +
                      std::to_string(result.binary.rows));

  for (std::size_t i = 0; i < result.detections.size(); i++) {
    if (result.primary && *result.primary == i) continue;
    // Cut-off regions other than the primary are left out. They are almost
    // always the desk beyond the paper, a shadow along the edge or an arm,
    // and labelling them buries the objects in red.
    if (result.detections[i].status == DetectionStatus::CutOff) continue;
    drawDetection(img, result.detections[i], false);
  }
  if (const Detection* p = result.primaryDetection()) drawDetection(img, *p, true);
}

}  // namespace deskscope
