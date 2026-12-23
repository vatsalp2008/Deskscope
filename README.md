# Deskscope

[![CI](https://github.com/vatsalp2008/Deskscope/actions/workflows/ci.yml/badge.svg)](https://github.com/vatsalp2008/Deskscope/actions/workflows/ci.yml)

Point a camera at your desk, and Deskscope works out what is on it. It measures each object in centimetres, recognises it three ways (hand-built shape features, an image embedding, and a small CNN trained on your own objects), learns new objects from a few frames, and draws AR labels and 3D objects that hide correctly behind real ones, using monocular depth.

The classical stages are written in C++ on raw pixels and run live; the networks are trained in PyTorch and run in C++ through ONNX Runtime. The aim is a measured, side-by-side comparison of classical and deep recognition on the same objects, in real time.

`C++17 · OpenCV · ONNX Runtime · PyTorch · CMake · GoogleTest`

> **Status: early.** The build, tests, CI and the app shell are in place. The pipeline lands stage by stage, following the roadmap below; features are listed there, not here, until they work.

## Roadmap

- [x] **Scaffold:** CMake presets, CI on macOS and Ubuntu, app shell, pinned model downloads
- [x] **Core library:** filters, segmentation, features and recognition, each tested against OpenCV
- [ ] **Live pipeline:** camera and replay, object segmentation, kNN recognition, learning new objects, unknown-object detection
- [ ] **Geometry:** calibration, the table plane, sizes in centimetres, AR labels and 3D objects, ArUco markers
- [ ] **Deep recognition:** monocular depth with stabilisation, an embedding recogniser, a CNN trained on your objects
- [ ] **Search and style:** "find similar" over a gallery, effect modes, depth-based occlusion
- [ ] **Evaluation:** accuracy per recogniser on unseen sessions, latency per stage, AR error, with every number reproducible

## Build

macOS (Homebrew):

```sh
brew install cmake opencv@4 onnxruntime
cmake --preset macos
cmake --build --preset macos -j
ctest --preset macos
```

Ubuntu:

```sh
sudo apt-get install cmake g++ libopencv-dev
cmake --preset linux
cmake --build --preset linux -j
ctest --preset linux
```

ONNX Runtime is optional. Without it, everything builds and the deep-learning stages report that they are unavailable. Download the pretrained models with `models/download_models.sh`.

## Run

```sh
./build/bin/deskscope            # camera 0
./build/bin/deskscope 1          # another camera
./build/bin/deskscope clip.mp4   # a video or an image
```

Keys: `q` quits, space pauses, `s` saves the frame to `captures/`.

## Layout

| Path | What |
|---|---|
| `core/` | The vision library: no camera, no windows, so every stage is testable on recorded frames |
| `app/` | The live program |
| `tests/` | Unit tests (GoogleTest) |
| `models/` | Download script and model sources |
| `docs/` | [Architecture](docs/architecture.md) and [decision records](docs/adr/) |

## Background

Deskscope grew out of my computer vision coursework at Northeastern University. It rebuilds that work as one system around a single question: how far do classical techniques get you on a real desk, and where do learned models earn their cost?

## Licence

MIT. See [LICENSE](LICENSE).
