# Deskscope

[![CI](https://github.com/vatsalp2008/Deskscope/actions/workflows/ci.yml/badge.svg)](https://github.com/vatsalp2008/Deskscope/actions/workflows/ci.yml)

Point a camera at your desk, and Deskscope works out what is on it. It measures each object in centimetres, recognises it three ways (hand-built shape features, an image embedding, and a small CNN trained on your own objects), learns new objects from a few frames, and draws AR labels and 3D objects that hide correctly behind real ones, using monocular depth.

The classical stages are written in C++ on raw pixels and run live; the networks are trained in PyTorch and run in C++ through ONNX Runtime. The aim is a measured, side-by-side comparison of classical and deep recognition on the same objects, in real time.

`C++17 · OpenCV · ONNX Runtime · PyTorch · CMake · GoogleTest`

> **Status: in progress.** The classical pipeline runs live: it finds the objects on the desk, recognises them, learns new ones and flags what it has never seen. The other stages land one by one, following the roadmap below; features are listed there, not here, until they work.

## Roadmap

- [x] **Scaffold:** CMake presets, CI on macOS and Ubuntu, app shell, pinned model downloads
- [x] **Core library:** filters, segmentation, features and recognition, each tested against OpenCV
- [x] **Live pipeline:** camera and replay, object segmentation, kNN recognition, learning new objects, unknown-object detection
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
./build/bin/deskscope                       # camera 0
./build/bin/deskscope 1 --db objects.csv    # another camera, with an object database
./build/bin/deskscope clip.mp4              # a video or an image
./build/bin/deskscope frames/ --fps 5       # a folder of frames, replayed in order
```

Point the camera down at objects on white paper. Each object gets its oriented box and axis and a name: green when it is recognised, orange with a question mark when it is unlike anything learned, red when it runs off the frame, which usually means a hand is still on it. `--db` loads the object database and saves what is learned back to it.

| Key | Does |
|---|---|
| `n` | Name the object under the camera: type the name in the terminal |
| `a` | Auto-learn on or off: an unknown object held still for a moment is learned as `object-N` |
| `d` | Delete the last example, or all the samples of an auto-learned object |
| `w` | Write the database |
| `[` `]` | Lower or raise the novelty threshold for calling an object unknown |
| `k` | Switch between nearest neighbour and a vote among the 3 nearest |
| `v` | Picture-in-picture: off, the binary image, the regions |
| space, `s`, `q` | Pause; save the frame and the annotated view to `captures/`; quit |

### Tools

`deskscope-db` builds the object database from labelled photos. The label is the file name without its trailing index (`bell_13.png` is a bell), or the name of the sub-folder the photo is in. `deskscope-eval` scores a database on a test set with one sub-folder of frames per object; sub-folders named `unknown_*` hold objects that were never learned.

```sh
./build/bin/deskscope-db build train/ objects.csv
./build/bin/deskscope-db show objects.csv
./build/bin/deskscope-eval objects.csv test/ --sweep --csv confusion.csv --sweep-csv sweep.csv
```

The evaluation reports accuracy overall and per object, the confusion matrix, the share of never-learned frames rejected as unknown and of known frames wrongly rejected. With `--sweep` it shows both rates across a range of thresholds and suggests the one where the two mistakes balance. `--threshold <t>` and `--knn <k>` change the settings it scores.

## Layout

| Path | What |
|---|---|
| `core/` | The vision library: no camera, no windows, so every stage is testable on recorded frames |
| `app/` | The live program |
| `tools/` | Command-line programs: build the object database, evaluate it |
| `tests/` | Unit tests (GoogleTest) |
| `models/` | Download script and model sources |
| `docs/` | [Architecture](docs/architecture.md) and [decision records](docs/adr/) |

## Background

Deskscope grew out of my computer vision coursework at Northeastern University. It rebuilds that work as one system around a single question: how far do classical techniques get you on a real desk, and where do learned models earn their cost?

## Licence

MIT. See [LICENSE](LICENSE).
