// Image filters. What each function computes is documented in imgproc.h; the
// comments here cover how.
//
// Loops walk rows with ptr<> rather than at<>: these run on every pixel of
// every frame, and at<> pays for an index computation on each access.

#include "deskscope/imgproc.h"

#include <cmath>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "checks.h"

namespace deskscope {

using detail::clamp255;
using detail::require;
using detail::requireType;

namespace {

// Kernel [1 4 6 4 1], applied separably and divided by 16 on each pass.
constexpr int kBlurKernel[5] = {1, 4, 6, 4, 1};
constexpr int kBlurNorm = 16;

// Clamps an index to a valid row or column, so the five-tap window can run
// over the border without reading outside the image. Repeating the edge pixel
// keeps the output the same size as the input.
inline int clampIndex(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

void requireGradientInput(const cv::Mat& src, const char* where) {
  detail::requireGreyOrBgr8(src, where);
  require(src.rows >= 3 && src.cols >= 3, where, "image must be at least 3x3");
}

}  // namespace

cv::Mat blur5x5(const cv::Mat& src) {
  detail::requireGreyOrBgr8(src, "blur5x5");

  const int rows = src.rows, cols = src.cols, ch = src.channels();

  // The horizontal pass keeps its full sum instead of dividing back down to 8
  // bits straight away. Rounding once at the end rather than after each pass
  // keeps the result within a grey level of an exact float convolution;
  // truncating twice drifts by two. The largest intermediate is 16 * 255, so
  // 16 bits is ample.
  cv::Mat tmp(rows, cols, CV_MAKETYPE(CV_16S, ch));
  cv::Mat dst(rows, cols, src.type());

  // horizontal pass, src -> tmp, undivided
  for (int y = 0; y < rows; y++) {
    const uchar* srow = src.ptr<uchar>(y);
    short* trow = tmp.ptr<short>(y);
    for (int x = 0; x < cols; x++) {
      for (int c = 0; c < ch; c++) {
        int sum = 0;
        for (int k = -2; k <= 2; k++) {
          const int xx = clampIndex(x + k, 0, cols - 1);
          sum += kBlurKernel[k + 2] * srow[xx * ch + c];
        }
        trow[x * ch + c] = static_cast<short>(sum);
      }
    }
  }

  // vertical pass, tmp -> dst, dividing by both kernels at once and rounding
  // to nearest rather than toward zero
  constexpr int norm = kBlurNorm * kBlurNorm;
  for (int y = 0; y < rows; y++) {
    const short* taps[5];
    for (int k = -2; k <= 2; k++) taps[k + 2] = tmp.ptr<short>(clampIndex(y + k, 0, rows - 1));
    uchar* drow = dst.ptr<uchar>(y);
    for (int i = 0; i < cols * ch; i++) {
      int sum = 0;
      for (int k = 0; k < 5; k++) sum += kBlurKernel[k] * taps[k][i];
      drow[i] = static_cast<uchar>((sum + norm / 2) / norm);
    }
  }

  return dst;
}

cv::Mat sobelX3x3(const cv::Mat& src) {
  requireGradientInput(src, "sobelX3x3");

  const int rows = src.rows, cols = src.cols, ch = src.channels();
  const int type = CV_MAKETYPE(CV_16S, ch);

  // both passes start zeroed, so the frame the loops never reach stays at 0
  // rather than producing spurious edges
  cv::Mat tmp(src.size(), type, cv::Scalar::all(0));
  cv::Mat out(src.size(), type, cv::Scalar::all(0));

  // horizontal pass, [-1 0 1], positive to the right
  for (int y = 0; y < rows; y++) {
    const uchar* srow = src.ptr<uchar>(y);
    short* trow = tmp.ptr<short>(y);
    for (int x = 1; x < cols - 1; x++) {
      for (int c = 0; c < ch; c++) {
        trow[x * ch + c] =
            static_cast<short>(int(srow[(x + 1) * ch + c]) - int(srow[(x - 1) * ch + c]));
      }
    }
  }

  // vertical pass, [1 2 1] / 4 smoothing; dividing by 4 keeps the result
  // inside [-255, 255]
  for (int y = 1; y < rows - 1; y++) {
    const short* r0 = tmp.ptr<short>(y - 1);
    const short* r1 = tmp.ptr<short>(y);
    const short* r2 = tmp.ptr<short>(y + 1);
    short* orow = out.ptr<short>(y);
    for (int i = 0; i < cols * ch; i++) {
      orow[i] = static_cast<short>((r0[i] + 2 * r1[i] + r2[i]) / 4);
    }
  }

  return out;
}

cv::Mat sobelY3x3(const cv::Mat& src) {
  requireGradientInput(src, "sobelY3x3");

  const int rows = src.rows, cols = src.cols, ch = src.channels();
  const int type = CV_MAKETYPE(CV_16S, ch);

  cv::Mat tmp(src.size(), type, cv::Scalar::all(0));
  cv::Mat out(src.size(), type, cv::Scalar::all(0));

  // horizontal pass, [1 2 1] / 4 smoothing
  for (int y = 0; y < rows; y++) {
    const uchar* srow = src.ptr<uchar>(y);
    short* trow = tmp.ptr<short>(y);
    for (int x = 1; x < cols - 1; x++) {
      for (int c = 0; c < ch; c++) {
        trow[x * ch + c] = static_cast<short>(
            (int(srow[(x - 1) * ch + c]) + 2 * int(srow[x * ch + c]) + int(srow[(x + 1) * ch + c])) /
            4);
      }
    }
  }

  // vertical pass, [1 0 -1], positive up: row y-1 is above row y+1 on screen,
  // so subtracting the lower row from the upper one makes a bright-above-dark
  // edge come out positive
  for (int y = 1; y < rows - 1; y++) {
    const short* above = tmp.ptr<short>(y - 1);
    const short* below = tmp.ptr<short>(y + 1);
    short* orow = out.ptr<short>(y);
    for (int i = 0; i < cols * ch; i++) {
      orow[i] = static_cast<short>(above[i] - below[i]);
    }
  }

  return out;
}

cv::Mat gradientMagnitude(const cv::Mat& sx, const cv::Mat& sy) {
  require(!sx.empty() && !sy.empty(), "gradientMagnitude", "gradient image is empty");
  require(sx.depth() == CV_16S && (sx.channels() == 1 || sx.channels() == 3), "gradientMagnitude",
          "gradients must be 16SC1 or 16SC3, got " + detail::typeName(sx.type()));
  require(sy.type() == sx.type() && sy.size() == sx.size(), "gradientMagnitude",
          "sx and sy must have the same size and type");

  const int ch = sx.channels();
  cv::Mat out(sx.size(), CV_MAKETYPE(CV_8U, ch));

  for (int y = 0; y < sx.rows; y++) {
    const short* xrow = sx.ptr<short>(y);
    const short* yrow = sy.ptr<short>(y);
    uchar* orow = out.ptr<uchar>(y);
    for (int i = 0; i < sx.cols * ch; i++) {
      const float gx = xrow[i];
      const float gy = yrow[i];
      orow[i] = clamp255(static_cast<int>(std::sqrt(gx * gx + gy * gy)));
    }
  }

  return out;
}

cv::Mat invertedGreyscale(const cv::Mat& src) {
  requireType(src, CV_8UC3, "invertedGreyscale");

  cv::Mat out(src.size(), CV_8UC3);
  for (int y = 0; y < src.rows; y++) {
    const cv::Vec3b* srow = src.ptr<cv::Vec3b>(y);
    cv::Vec3b* orow = out.ptr<cv::Vec3b>(y);
    for (int x = 0; x < src.cols; x++) {
      const uchar v = static_cast<uchar>(255 - srow[x][2]);
      orow[x] = cv::Vec3b(v, v, v);
    }
  }
  return out;
}

cv::Mat sepia(const cv::Mat& src, bool vignette) {
  requireType(src, CV_8UC3, "sepia");

  cv::Mat out(src.size(), CV_8UC3);

  // frame centre and corner distance, only needed for the vignette
  const float cx = src.cols / 2.0f;
  const float cy = src.rows / 2.0f;
  const float maxR = std::sqrt(cx * cx + cy * cy);

  for (int y = 0; y < src.rows; y++) {
    const cv::Vec3b* srow = src.ptr<cv::Vec3b>(y);
    cv::Vec3b* orow = out.ptr<cv::Vec3b>(y);
    for (int x = 0; x < src.cols; x++) {
      // read all three source values before writing any output channel, so a
      // freshly computed channel can never feed the next one
      const float B = srow[x][0];
      const float G = srow[x][1];
      const float R = srow[x][2];

      int nb = static_cast<int>(0.272f * R + 0.534f * G + 0.131f * B);
      int ng = static_cast<int>(0.349f * R + 0.686f * G + 0.168f * B);
      int nr = static_cast<int>(0.393f * R + 0.769f * G + 0.189f * B);

      if (vignette) {
        // quadratic falloff, down to 30% brightness in the corners
        const float dx = x - cx;
        const float dy = y - cy;
        const float r = std::sqrt(dx * dx + dy * dy) / maxR;
        const float f = 1.0f - 0.7f * r * r;
        nb = static_cast<int>(nb * f);
        ng = static_cast<int>(ng * f);
        nr = static_cast<int>(nr * f);
      }

      // the green and red rows sum to more than 1, so bright pixels overflow
      // 255 without the clamp
      orow[x] = cv::Vec3b(clamp255(nb), clamp255(ng), clamp255(nr));
    }
  }

  return out;
}

cv::Mat blurQuantize(const cv::Mat& src, int levels) {
  requireType(src, CV_8UC3, "blurQuantize");
  require(levels >= 1, "blurQuantize", "levels must be at least 1");

  // blur first so the bands fall on smooth regions instead of sensor noise
  cv::Mat out = blur5x5(src);

  const int b = 255 / levels;
  if (b < 1) return out;  // more levels than distinct values

  for (int y = 0; y < out.rows; y++) {
    uchar* row = out.ptr<uchar>(y);
    for (int i = 0; i < out.cols * 3; i++) {
      // integer division snaps the value down to its bucket floor
      row[i] = static_cast<uchar>((row[i] / b) * b);
    }
  }

  return out;
}

cv::Mat colourPop(const cv::Mat& src, int hueTarget, int hueTolerance) {
  requireType(src, CV_8UC3, "colourPop");
  require(hueTarget >= 0 && hueTarget < 180, "colourPop", "hueTarget must be in [0, 180)");
  require(hueTolerance >= 0, "colourPop", "hueTolerance must not be negative");

  cv::Mat hsv;
  cv::cvtColor(src, hsv, cv::COLOR_BGR2HSV);

  cv::Mat out(src.size(), CV_8UC3);
  for (int y = 0; y < src.rows; y++) {
    const cv::Vec3b* srow = src.ptr<cv::Vec3b>(y);
    const cv::Vec3b* hrow = hsv.ptr<cv::Vec3b>(y);
    cv::Vec3b* orow = out.ptr<cv::Vec3b>(y);
    for (int x = 0; x < src.cols; x++) {
      // OpenCV hue is 0-179 and wraps, so the distance goes the short way
      // round the circle; a band centred on red needs this to work at all
      int d = std::abs(hrow[x][0] - hueTarget);
      if (d > 90) d = 180 - d;

      // a pixel needs some saturation and brightness before its hue means
      // anything
      const bool keep = d <= hueTolerance && hrow[x][1] > 60 && hrow[x][2] > 40;
      if (keep) {
        orow[x] = srow[x];
      } else {
        // rounded: the weights sum to 1, and truncating their float sum turns
        // some neutral greys one level darker
        const uchar lum = clamp255(static_cast<int>(
            0.114f * srow[x][0] + 0.587f * srow[x][1] + 0.299f * srow[x][2] + 0.5f));
        orow[x] = cv::Vec3b(lum, lum, lum);
      }
    }
  }

  return out;
}

cv::Mat cartoonise(const cv::Mat& src, int bins, float sigmaE, int bilateralIterations) {
  requireType(src, CV_8UC3, "cartoonise");
  require(bins >= 2, "cartoonise", "bins must be at least 2");
  require(sigmaE > 0.0f, "cartoonise", "sigmaE must be above 0");

  // Constants from the paper. The bilateral parameters are its sigma_d = 3
  // and sigma_r = 4.25; tau and phi_e shape the DoG edge response; the
  // sharpness range and the gradient range it is mapped from are the paper's
  // [lambda_phi, omega_phi] and [lambda_delta, omega_delta].
  const double kSigmaD = 3.0;
  const double kSigmaR = 4.25;
  const float kTau = 0.98f;
  const float kPhiE = 2.0f;
  const float kPhiMin = 3.0f;   // sharpness in flat regions: soft steps
  const float kPhiMax = 14.0f;  // sharpness at strong gradients: hard steps
  const float kGradMin = 0.0f;
  const float kGradMax = 2.0f;

  // 1. Float Lab has exactly the ranges the paper assumes, L in [0, 100] and
  // a, b in [-127, 127], so its parameter values work unscaled.
  cv::Mat bgrF;
  src.convertTo(bgrF, CV_32FC3, 1.0 / 255.0);
  cv::Mat lab;
  cv::cvtColor(bgrF, lab, cv::COLOR_BGR2Lab);

  // 2. Iterated bilateral filtering. Edge-preserving, unlike a Gaussian: it
  // flattens shading inside regions and leaves region borders sharp, which is
  // what produces the painted look.
  for (int n = 0; n < bilateralIterations; n++) {
    cv::Mat tmp;
    cv::bilateralFilter(lab, tmp, -1, kSigmaR, kSigmaD);
    lab = tmp;
  }

  // split so luminance can be abstracted independently of colour
  std::vector<cv::Mat> channels;
  cv::split(lab, channels);
  const cv::Mat L = channels[0];

  // 3. Adaptive sharpness from the luminance gradient: hard bin edges only
  // where the gradient is already strong, soft ramps in flat regions where a
  // hard step would show as a band. OpenCV's Sobel is used here rather than
  // sobelX3x3 because this needs a float gradient of the float luminance;
  // converting down to 8 bits would throw away the precision the soft
  // quantisation depends on.
  cv::Mat gx, gy, grad;
  cv::Sobel(L, gx, CV_32F, 1, 0, 3);
  cv::Sobel(L, gy, CV_32F, 0, 1, 3);
  cv::magnitude(gx, gy, grad);

  // 4. Soft luminance quantisation, the paper's Equation 6:
  //   Q = q_nearest + (dq/2) * tanh(phi_q * (L - q_nearest))
  const float dq = 100.0f / bins;  // bin width over the L range
  cv::Mat Lq(L.size(), CV_32F);
  for (int y = 0; y < L.rows; y++) {
    const float* lrow = L.ptr<float>(y);
    const float* grow = grad.ptr<float>(y);
    float* qrow = Lq.ptr<float>(y);
    for (int x = 0; x < L.cols; x++) {
      // map the clamped gradient linearly onto the sharpness range
      float g = grow[x];
      if (g < kGradMin) g = kGradMin;
      if (g > kGradMax) g = kGradMax;
      const float phiQ = kPhiMin + (kPhiMax - kPhiMin) * (g - kGradMin) / (kGradMax - kGradMin);

      // nearest bin boundary, then the tanh ramp away from it
      const float qNearest = dq * std::round(lrow[x] / dq);
      qrow[x] = qNearest + (dq / 2.0f) * std::tanh(phiQ * (lrow[x] - qNearest));
    }
  }

  // 5. Difference-of-Gaussians edges. The surround Gaussian is sqrt(1.6)
  // times wider, the paper's centre-surround ratio. Where the centre response
  // falls below tau times the surround, the pixel is on an edge and D drops
  // toward 0.
  cv::Mat blurCentre, blurSurround;
  cv::GaussianBlur(L, blurCentre, cv::Size(0, 0), sigmaE);
  cv::GaussianBlur(L, blurSurround, cv::Size(0, 0), std::sqrt(1.6) * sigmaE);

  cv::Mat edge(L.size(), CV_32F);
  for (int y = 0; y < L.rows; y++) {
    const float* crow = blurCentre.ptr<float>(y);
    const float* srow = blurSurround.ptr<float>(y);
    float* erow = edge.ptr<float>(y);
    for (int x = 0; x < L.cols; x++) {
      const float diff = crow[x] - kTau * srow[x];
      erow[x] = diff > 0.0f ? 1.0f : 1.0f + std::tanh(kPhiE * diff);
    }
  }

  // 6. Combine and convert back. D is in (0, 1], so multiplying darkens the
  // luminance exactly on the edges and leaves everything else alone.
  channels[0] = Lq.mul(edge);
  cv::Mat outLab;
  cv::merge(channels, outLab);

  cv::Mat outF;
  cv::cvtColor(outLab, outF, cv::COLOR_Lab2BGR);

  cv::Mat out;
  outF.convertTo(out, CV_8UC3, 255.0);
  return out;
}

cv::Mat depthEdgeMask(const cv::Mat& depth, int threshold) {
  requireType(depth, CV_8UC1, "depthEdgeMask", "depth");

  const cv::Mat mag = gradientMagnitude(sobelX3x3(depth), sobelY3x3(depth));

  cv::Mat out(depth.size(), CV_8UC1);
  for (int y = 0; y < mag.rows; y++) {
    const uchar* mrow = mag.ptr<uchar>(y);
    uchar* orow = out.ptr<uchar>(y);
    for (int x = 0; x < mag.cols; x++) {
      orow[x] = mrow[x] > threshold ? 255 : 0;
    }
  }
  return out;
}

cv::Mat depthFog(const cv::Mat& src, const cv::Mat& depth, float density,
                 const cv::Scalar& fogColour) {
  requireType(src, CV_8UC3, "depthFog");
  requireType(depth, CV_8UC1, "depthFog", "depth");
  require(src.size() == depth.size(), "depthFog", "image and depth must be the same size");

  const float fogB = static_cast<float>(fogColour[0]);
  const float fogG = static_cast<float>(fogColour[1]);
  const float fogR = static_cast<float>(fogColour[2]);

  cv::Mat out(src.size(), CV_8UC3);
  for (int y = 0; y < src.rows; y++) {
    const cv::Vec3b* srow = src.ptr<cv::Vec3b>(y);
    const uchar* drow = depth.ptr<uchar>(y);
    cv::Vec3b* orow = out.ptr<cv::Vec3b>(y);
    for (int x = 0; x < src.cols; x++) {
      // depth is bright when near, so invert it to a distance in [0, 1]
      // where 0 is at the camera and 1 is far away
      const float dist = (255.0f - drow[x]) / 255.0f;
      const float t = std::exp(-density * dist);

      orow[x] = cv::Vec3b(clamp255(static_cast<int>(srow[x][0] * t + fogB * (1.0f - t))),
                          clamp255(static_cast<int>(srow[x][1] * t + fogG * (1.0f - t))),
                          clamp255(static_cast<int>(srow[x][2] * t + fogR * (1.0f - t))));
    }
  }
  return out;
}

void drawSparkleStar(cv::Mat& img, cv::Point centre, float radius, float angle,
                     float brightness) {
  requireType(img, CV_8UC3, "drawSparkleStar");
  if (radius <= 0.0f || brightness <= 0.0f) return;
  if (brightness > 1.0f) brightness = 1.0f;

  const float innerRatio = 0.20f;                     // small inner radius gives the waist
  const float step = static_cast<float>(CV_PI) / 4;  // eight vertices, 45 degrees apart

  // the star, alternating long tip and short inner vertex
  cv::Point star[8];
  for (int k = 0; k < 8; k++) {
    const float rad = (k % 2 == 0) ? radius : radius * innerRatio;
    const float a = angle + k * step;
    star[k] = cv::Point(static_cast<int>(std::lround(centre.x + rad * std::cos(a))),
                        static_cast<int>(std::lround(centre.y + rad * std::sin(a))));
  }

  // additive glow, on a local region so the cost stays bounded
  const int reach = static_cast<int>(radius * 1.9f) + 3;
  cv::Rect roi(centre.x - reach, centre.y - reach, 2 * reach + 1, 2 * reach + 1);
  roi &= cv::Rect(0, 0, img.cols, img.rows);

  if (roi.width > 0 && roi.height > 0) {
    // the glow is the same star scaled up, drawn into a mask
    cv::Point halo[8];
    for (int k = 0; k < 8; k++) {
      halo[k].x = static_cast<int>(std::lround(centre.x + (star[k].x - centre.x) * 1.8)) - roi.x;
      halo[k].y = static_cast<int>(std::lround(centre.y + (star[k].y - centre.y) * 1.8)) - roi.y;
    }
    const cv::Point* hp = halo;
    const int hn = 8;

    cv::Mat mask(roi.size(), CV_8UC1, cv::Scalar(0));
    cv::fillPoly(mask, &hp, &hn, 1, cv::Scalar(255), cv::LINE_AA);

    // soften the mask so the glow falls off instead of ending at an edge
    cv::GaussianBlur(mask, mask, cv::Size(0, 0), radius * 0.35 + 1.0);

    cv::Mat sub = img(roi);
    for (int y = 0; y < sub.rows; y++) {
      cv::Vec3b* srow = sub.ptr<cv::Vec3b>(y);
      const uchar* mrow = mask.ptr<uchar>(y);
      for (int x = 0; x < sub.cols; x++) {
        if (mrow[x] == 0) continue;
        const float g = (mrow[x] / 255.0f) * brightness * 0.55f;
        // slightly cool white, added so highlights bloom rather than flatten
        srow[x][0] = clamp255(static_cast<int>(srow[x][0] + 255.0f * g));
        srow[x][1] = clamp255(static_cast<int>(srow[x][1] + 250.0f * g));
        srow[x][2] = clamp255(static_cast<int>(srow[x][2] + 235.0f * g));
      }
    }
  }

  // solid core on top, so the shape stays crisp
  const cv::Point* sp = star;
  const int sn = 8;
  cv::fillPoly(img, &sp, &sn, 1, cv::Scalar(255, 255, 255) * brightness, cv::LINE_AA);
}

}  // namespace deskscope
