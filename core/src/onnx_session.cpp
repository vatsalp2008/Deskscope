#include "onnx_session.h"

#if DESKSCOPE_HAVE_ONNX

#include <filesystem>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "checks.h"

namespace deskscope::detail {

namespace {

// One ONNX Runtime environment for the whole process, as the library
// expects. Errors only: on Core ML it otherwise warns about every node it
// leaves on the CPU, on every load.
Ort::Env& environment() {
  static Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "deskscope");
  return env;
}

[[noreturn]] void fail(const char* where, const std::string& what) {
  throw std::runtime_error(std::string("deskscope::") + where + ": " + what);
}

std::string shapeText(const std::vector<std::int64_t>& shape) {
  std::string s = "[";
  for (std::size_t i = 0; i < shape.size(); i++) {
    s += (i ? ", " : "") + (shape[i] < 0 ? std::string("?") : std::to_string(shape[i]));
  }
  return s + "]";
}

struct TensorDesc {
  std::string name;
  ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  std::vector<std::int64_t> shape;
  std::vector<std::string> symbols;  // the names of open dimensions, or ""
};

TensorDesc describe(const Ort::TypeInfo& info, std::string name) {
  TensorDesc d;
  d.name = std::move(name);
  if (info.GetONNXType() != ONNX_TYPE_TENSOR) return d;
  // the shape info points into `info`, which must outlive it
  const auto tensor = info.GetTensorTypeAndShapeInfo();
  d.type = tensor.GetElementType();
  d.shape = tensor.GetShape();
  std::vector<const char*> symbols(d.shape.size(), nullptr);
  tensor.GetSymbolicDimensions(symbols.data(), symbols.size());
  for (const char* s : symbols) d.symbols.emplace_back(s ? s : "");
  return d;
}

}  // namespace

OnnxSession openImageSession(const std::string& modelPath, cv::Size inputSize,
                             const OnnxOptions& options, const char* where) {
  require(inputSize.width > 0 && inputSize.height > 0, where, "input size must be positive");
  const std::filesystem::path path(modelPath);
  std::error_code ec;
  if (!std::filesystem::is_regular_file(path, ec)) {
    fail(where, "model file not found: " + modelPath +
                    " (models/README.md says where each one comes from)");
  }

  try {
    // A first, unoptimised load to read what the file declares. The open
    // dimensions have to be named before the real session is built, and
    // only the file knows their names.
    Ort::SessionOptions probeOptions;
    probeOptions.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
    Ort::Session probe(environment(), path.c_str(), probeOptions);

    require(probe.GetInputCount() == 1 && probe.GetOutputCount() == 1, where,
            "expected a network with one input and one output, " + modelPath + " has " +
                std::to_string(probe.GetInputCount()) + " and " +
                std::to_string(probe.GetOutputCount()));
    Ort::AllocatorWithDefaultOptions allocator;
    const TensorDesc in = describe(probe.GetInputTypeInfo(0),
                                   probe.GetInputNameAllocated(0, allocator).get());
    const TensorDesc out = describe(probe.GetOutputTypeInfo(0),
                                    probe.GetOutputNameAllocated(0, allocator).get());

    require(in.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT && in.shape.size() == 4, where,
            "expected a 4-dimensional float input, got " + shapeText(in.shape));
    require(out.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, where, "expected a float output");
    const std::int64_t wanted[4] = {1, 3, inputSize.height, inputSize.width};
    for (int i = 0; i < 4; i++) {
      require(in.shape[i] < 0 || in.shape[i] == wanted[i], where,
              "the network takes " + shapeText(in.shape) + ", which does not fit " +
                  shapeText(std::vector<std::int64_t>(wanted, wanted + 4)));
    }

    // The real session: open input dimensions fixed, full optimisation.
    auto sessionOptions = [&] {
      Ort::SessionOptions o;
      o.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
      for (int i = 0; i < 4; i++) {
        if (in.shape[i] < 0 && !in.symbols[i].empty()) {
          o.AddFreeDimensionOverrideByName(in.symbols[i].c_str(), wanted[i]);
        }
      }
      return o;
    };

    OnnxSession net;
    net.inputName = in.name;
    net.outputName = out.name;
    net.inputShape = in.shape;
    net.outputShape = out.shape;

    if (options.provider == ExecutionProvider::CoreMl &&
        executionProviderAvailable(ExecutionProvider::CoreMl)) {
      // ML Program is Core ML's newer format; the older NeuralNetwork one
      // cannot take most of a vision transformer and ran no faster than
      // the CPU.
      std::unordered_map<std::string, std::string> coreMl = {{"ModelFormat", "MLProgram"},
                                                             {"MLComputeUnits", "ALL"}};
      if (!options.coreMlCacheDir.empty()) {
        // Core ML keys its cache on the model path alone, so a second input
        // size would otherwise load a network converted for the first.
        const auto dir = std::filesystem::path(options.coreMlCacheDir) /
                         (path.stem().string() + "-" + std::to_string(inputSize.width) + "x" +
                          std::to_string(inputSize.height));
        std::filesystem::create_directories(dir, ec);
        coreMl["ModelCacheDirectory"] = dir.string();
      }
      try {
        Ort::SessionOptions o = sessionOptions();
        o.AppendExecutionProvider("CoreML", coreMl);
        net.session = Ort::Session(environment(), path.c_str(), o);
        net.provider = ExecutionProvider::CoreMl;
        return net;
      } catch (const Ort::Exception&) {
        // Core ML could not take this network; fall through to the CPU
      }
    }
    net.session = Ort::Session(environment(), path.c_str(), sessionOptions());
    net.provider = ExecutionProvider::Cpu;
    return net;
  } catch (const Ort::Exception& e) {
    fail(where, "ONNX Runtime could not load " + modelPath + ": " + e.what());
  }
}

Ort::Value runImageSession(OnnxSession& net, cv::Mat& tensor, const char* where) {
  try {
    const Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
    const std::int64_t shape[4] = {1, 3, tensor.size[2], tensor.size[3]};
    // wraps the tensor's buffer without copying it; ONNX Runtime only reads it
    Ort::Value input = Ort::Value::CreateTensor<float>(memory, tensor.ptr<float>(), tensor.total(),
                                                       shape, 4);
    const char* inputName = net.inputName.c_str();
    const char* outputName = net.outputName.c_str();
    auto outputs = net.session.Run(Ort::RunOptions{nullptr}, &inputName, &input, 1, &outputName, 1);
    return std::move(outputs.front());
  } catch (const Ort::Exception& e) {
    fail(where, std::string("ONNX Runtime failed: ") + e.what());
  }
}

}  // namespace deskscope::detail

#endif  // DESKSCOPE_HAVE_ONNX
