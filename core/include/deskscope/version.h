// Version and build information, for --version and bug reports.
#pragma once

#include <string>

namespace deskscope {

// The release version, e.g. "0.1.0".
std::string versionString();

// True when this build can run the deep models through ONNX Runtime.
bool hasOnnxRuntime();

// One line naming the version and the libraries this build uses.
std::string buildSummary();

}  // namespace deskscope
