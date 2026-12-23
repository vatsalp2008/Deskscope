# deskscope_core: the vision library. No windows and no camera here, so every
# stage can be tested and benchmarked on recorded frames.

# Geometry needs calib3d (calibration and pose), features2d (the picture
# target) and video (optical flow), on top of what the top level finds.
find_package(OpenCV 4.6 REQUIRED COMPONENTS calib3d features2d video)

# ArUco markers moved from the contrib aruco module into objdetect in OpenCV
# 4.7, with a different API. Use objdetect where it has them, the contrib
# module on older versions (Ubuntu 24.04 ships 4.6 with it), and otherwise
# build without markers, which then say so at run time. See
# docs/adr/0002-aruco-across-opencv-versions.md.
if(OpenCV_VERSION VERSION_GREATER_EQUAL 4.7 AND TARGET opencv_objdetect)
  set(DESKSCOPE_ARUCO 2)
  set(DESKSCOPE_ARUCO_LIB opencv_objdetect)
  message(STATUS "ArUco markers: OpenCV objdetect")
elseif(TARGET opencv_aruco)
  set(DESKSCOPE_ARUCO 1)
  set(DESKSCOPE_ARUCO_LIB opencv_aruco)
  message(STATUS "ArUco markers: OpenCV contrib aruco module")
else()
  set(DESKSCOPE_ARUCO 0)
  set(DESKSCOPE_ARUCO_LIB "")
  message(STATUS "ArUco markers: unavailable (needs OpenCV 4.7+ or the contrib aruco module)")
endif()

add_library(deskscope_core
  src/ar_scene.cpp
  src/crop.cpp
  src/dataset.cpp
  src/depth.cpp
  src/depth_stabiliser.cpp
  src/feature_target.cpp
  src/features.cpp
  src/geometry.cpp
  src/imgproc.cpp
  src/markers.cpp
  src/morphology.cpp
  src/occlusion.cpp
  src/onnx_model.cpp
  src/onnx_session.cpp
  src/overlay.cpp
  src/pipeline.cpp
  src/recognise.cpp
  src/recogniser.cpp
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
  PRIVATE opencv_calib3d opencv_features2d opencv_video ${DESKSCOPE_ARUCO_LIB}
          deskscope_warnings)

target_compile_definitions(deskscope_core PRIVATE
  DESKSCOPE_VERSION="${PROJECT_VERSION}"
  DESKSCOPE_HAVE_ONNX=$<BOOL:${DESKSCOPE_HAVE_ONNX}>
  DESKSCOPE_ARUCO=${DESKSCOPE_ARUCO})

if(DESKSCOPE_HAVE_ONNX)
  target_link_libraries(deskscope_core PRIVATE onnxruntime::onnxruntime)
endif()
