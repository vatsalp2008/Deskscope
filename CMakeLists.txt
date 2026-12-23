cmake_minimum_required(VERSION 3.25)
project(Deskscope VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Optimised unless asked otherwise, as the presets are. Every stage is a loop
# over pixels written by hand, and unoptimised it runs several times slower:
# too slow for a live camera, and the tests take a minute.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build type" FORCE)
endif()

# Every program lands in build/bin, so there is one place to run them from.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

option(DESKSCOPE_BUILD_TESTS "Build the unit tests" ON)
option(DESKSCOPE_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
set(DESKSCOPE_WITH_ONNX AUTO CACHE STRING
    "Run the deep models with ONNX Runtime: AUTO (if installed), ON or OFF")
set_property(CACHE DESKSCOPE_WITH_ONNX PROPERTY STRINGS AUTO ON OFF)

find_package(OpenCV 4.6 REQUIRED COMPONENTS core imgproc imgcodecs videoio highgui)
message(STATUS "OpenCV ${OpenCV_VERSION} from ${OpenCV_DIR}")

# ONNX Runtime is optional: without it everything builds, and the parts that
# need a network say so at run time.
set(DESKSCOPE_HAVE_ONNX OFF)
if(DESKSCOPE_WITH_ONNX STREQUAL "ON")
  find_package(onnxruntime CONFIG REQUIRED)
  set(DESKSCOPE_HAVE_ONNX ON)
elseif(DESKSCOPE_WITH_ONNX STREQUAL "AUTO")
  find_package(onnxruntime CONFIG QUIET)
  if(onnxruntime_FOUND)
    set(DESKSCOPE_HAVE_ONNX ON)
  endif()
endif()
if(DESKSCOPE_HAVE_ONNX)
  message(STATUS "ONNX Runtime ${onnxruntime_VERSION}: deep models enabled")
else()
  message(STATUS "ONNX Runtime not used: deep models disabled")
endif()

# Warnings for Deskscope's own targets only; OpenCV's headers come in as
# system headers and stay quiet.
add_library(deskscope_warnings INTERFACE)
if(MSVC)
  target_compile_options(deskscope_warnings INTERFACE /W4
    $<$<BOOL:${DESKSCOPE_WARNINGS_AS_ERRORS}>:/WX>)
else()
  target_compile_options(deskscope_warnings INTERFACE -Wall -Wextra -Wpedantic -Wshadow
    $<$<BOOL:${DESKSCOPE_WARNINGS_AS_ERRORS}>:-Werror>)
endif()

add_subdirectory(core)
add_subdirectory(app)
add_subdirectory(tools)

if(DESKSCOPE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
