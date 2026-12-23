#include "deskscope/version.h"

#include <opencv2/core/version.hpp>

#if DESKSCOPE_HAVE_ONNX
#include <onnxruntime_cxx_api.h>
#endif

namespace deskscope {

std::string versionString() { return DESKSCOPE_VERSION; }

bool hasOnnxRuntime() { return DESKSCOPE_HAVE_ONNX != 0; }

std::string buildSummary() {
  std::string summary = "Deskscope " + versionString() + " (OpenCV " CV_VERSION;
#if DESKSCOPE_HAVE_ONNX
  summary += ", ONNX Runtime " + std::string(Ort::GetVersionString());
#else
  summary += ", no ONNX Runtime";
#endif
  return summary + ")";
}

}  // namespace deskscope
