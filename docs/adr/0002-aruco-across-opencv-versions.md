# 2. ArUco markers on both OpenCV APIs, chosen at configure time

## Context

Deskscope finds ArUco markers for multi-target augmented reality. OpenCV moved ArUco from its contrib `aruco` module into the main `objdetect` module in version 4.7, and changed the API on the way: an `ArucoDetector` object and dictionaries passed by value replaced free functions taking `cv::Ptr<Dictionary>` and `cv::Ptr<DetectorParameters>`, and `generateImageMarker` replaced `drawMarker`. Neither API compiles against the other version.

The two builds Deskscope supports sit on opposite sides of that change. Homebrew ships OpenCV 4.14, where markers are in `objdetect`. Ubuntu 24.04, the CI's Linux image, ships 4.6, where they are only in the contrib module, which `libopencv-dev` happens to pull in but other distributions may not.

## Decision

- `core/CMakeLists.txt` picks the implementation and passes it to the code as `DESKSCOPE_ARUCO`: 2 for `objdetect` on OpenCV 4.7 and later, 1 for the contrib `aruco` module on earlier versions, 0 when neither is there.
- All version-specific calls live in two short `#if` blocks in `core/src/markers.cpp`: detecting markers and drawing one. Everything after detection (the pose from the four corners, sorting, filtering ids) is shared.
- `markers.h` includes no ArUco header, so nothing outside that file knows which API is in use. `markersAvailable()` and `markerBackend()` say what the build has; without either module the marker functions throw `std::runtime_error`, `deskscope-ar --target markers` says why it cannot run, and the marker tests skip.

## Alternatives considered

- **Require OpenCV 4.7.** Simplest, but Ubuntu 24.04 would need OpenCV built from source on every CI run, or a third-party package.
- **Markers only on OpenCV 4.7 and later.** Less code, but Linux builds would lose a feature their OpenCV has.
- **Detect the API with `check_cxx_source_compiles`.** More general, but slower to configure and harder to read than a version check, and there are only two APIs to tell apart.

## Consequences

- Both paths are built and tested: macOS CI on `objdetect`, Ubuntu CI on the contrib module, both against the same synthetic marker tests.
- The contrib module's API is deprecated. When Ubuntu's LTS moves past OpenCV 4.7, the `DESKSCOPE_ARUCO == 1` branch and its CMake case can go.
