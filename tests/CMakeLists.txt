# Unit tests, with GoogleTest from the system or, failing that, downloaded at
# configure time.
find_package(GTest CONFIG QUIET)
if(NOT GTest_FOUND)
  include(FetchContent)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.17.0.tar.gz
    URL_HASH SHA256=65fab701d9829d38cb77c14acdc431d2108bfdbf8979e40eb8ae567edf10b27c
    DOWNLOAD_EXTRACT_TIMESTAMP ON)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
endif()

include(GoogleTest)

add_executable(deskscope_tests
  test_ar_scene.cpp
  test_crop.cpp
  test_dataset.cpp
  test_depth.cpp
  test_depth_stabiliser.cpp
  test_feature_target.cpp
  test_features.cpp
  test_geometry.cpp
  test_imgproc.cpp
  test_markers.cpp
  test_occlusion.cpp
  test_onnx_model.cpp
  test_pipeline.cpp
  test_recognise.cpp
  test_recogniser.cpp
  test_retrieval.cpp
  test_segment.cpp
  test_shape.cpp
  test_version.cpp
)
# calib3d: the geometry tests render their own views through a known camera.
target_link_libraries(deskscope_tests PRIVATE
  Deskscope::core opencv_calib3d opencv_imgcodecs GTest::gtest_main deskscope_warnings)
target_compile_definitions(deskscope_tests PRIVATE
  # the tests check the library reports the version CMake gave it
  DESKSCOPE_EXPECTED_VERSION="${PROJECT_VERSION}"
  # tests that need a network look for it here and skip when it is missing
  DESKSCOPE_MODELS_DIR="${PROJECT_SOURCE_DIR}/models"
  DESKSCOPE_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures")
gtest_discover_tests(deskscope_tests)
