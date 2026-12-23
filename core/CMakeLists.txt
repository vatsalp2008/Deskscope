# deskscope_core: the vision library. No windows and no camera here, so every
# stage can be tested and benchmarked on recorded frames.

add_library(deskscope_core
  src/depth.cpp
  src/depth_stabiliser.cpp
  src/features.cpp
  src/imgproc.cpp
  src/morphology.cpp
  src/onnx_model.cpp
  src/onnx_session.cpp
  src/recognise.cpp
  src/regions.cpp
  src/retrieval.cpp
  src/shape.cpp
  src/threshold.cpp
  src/version.cpp
)
add_library(Deskscope::core ALIAS deskscope_core)

target_include_directories(deskscope_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(deskscope_core
  PUBLIC opencv_core opencv_imgproc
  PRIVATE deskscope_warnings)

target_compile_definitions(deskscope_core PRIVATE
  DESKSCOPE_VERSION="${PROJECT_VERSION}"
  DESKSCOPE_HAVE_ONNX=$<BOOL:${DESKSCOPE_HAVE_ONNX}>)

if(DESKSCOPE_HAVE_ONNX)
  target_link_libraries(deskscope_core PRIVATE onnxruntime::onnxruntime)
endif()
