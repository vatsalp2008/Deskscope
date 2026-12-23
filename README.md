# Deskscope

[![CI](https://github.com/vatsalp2008/Deskscope/actions/workflows/ci.yml/badge.svg)](https://github.com/vatsalp2008/Deskscope/actions/workflows/ci.yml)

Point a camera at your desk, and Deskscope works out what is on it. It recognises each object three ways (hand-built shape features, an image embedding, and a small CNN trained on your own objects), learns new objects from a few frames, flags objects it has never seen, and draws augmented reality on a checkerboard, a painting or printed markers, hidden behind real things using monocular depth.

The classical stages are written in C++ on raw pixels and run live; the networks are trained in PyTorch and run in C++ through ONNX Runtime. The aim is a measured, side-by-side comparison of classical and deep recognition on the same objects, in real time.

`C++17 · OpenCV · ONNX Runtime · PyTorch · CMake · GoogleTest`

> **Status: in progress.** The pipeline runs live: it finds the objects on the desk and names them by shape, by an image embedding or by a CNN trained on them, learns new ones and flags what it has never seen. The other stages land one by one, following the roadmap below; features are listed there, not here, until they work.

## Roadmap

- [x] **Scaffold:** CMake presets, CI on macOS and Ubuntu, app shell, pinned model downloads
- [x] **Core library:** filters, segmentation, features and recognition, each tested against OpenCV
- [x] **Live pipeline:** camera and replay, object segmentation, kNN recognition, learning new objects, unknown-object detection
- [x] **Geometry:** camera calibration; target pose from a checkerboard, a painting or ArUco markers; an animated 3D scene drawn on the target
- [x] **Deep recognition:** monocular depth with stabilisation, an embedding recogniser, a CNN trained on your objects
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
./build/bin/deskscope --db objects.csv --embeddings embeddings.csv --coreml
```

Point the camera down at objects on white paper. Each object gets its oriented box and axis and a name: green when it is recognised, orange with a question mark when it is unlike anything learned, red when it runs off the frame, which usually means a hand is still on it.

Objects are named by one of three recognisers, switched with `e`: **shape**, the hand-built shape features with nearest neighbour; **embedding**, a pretrained ResNet18's description of the object's upright crop, nearest neighbour under cosine distance; and **CNN**, the same ResNet18 fine-tuned on crops of your objects. The status bar shows which is active. The shape and embedding recognisers learn at run time; `--db` and `--embeddings` load their databases and save what is learned back to them. The CNN learns only by training (see [`training/`](training/README.md)). The networks are read from `models/` (`--models` for another folder) and run on the CPU, or on Core ML with `--coreml`; a recogniser whose network is missing is skipped.

| Key | Does |
|---|---|
| `e` | Next recogniser: shape, embedding, CNN, skipping any that did not load |
| `n` | Name the object under the camera: type the name in the terminal |
| `a` | Auto-learn on or off: an unknown object held still for a moment is learned as `object-N` |
| `d` | Delete the last example, or all the samples of an auto-learned object |
| `w` | Write the active recogniser's database |
| `[` `]` | Lower or raise the threshold for calling an object unknown, in the active recogniser's units |
| `k` | Shape: switch between nearest neighbour and a vote among the 3 nearest |
| `v` | Picture-in-picture: off, the binary image, the regions |
| space, `s`, `q` | Pause; save the frame and the annotated view to `captures/`; quit |

`n`, `a`, `d` and `w` act on the shape or embedding recogniser, whichever is active; the CNN says it cannot learn.

### Tools

`deskscope-db` builds an object database from labelled photos. The label is the file name without its trailing index (`bell_13.png` is a bell), or the name of the sub-folder the photo is in. It stores shape features, or with `--recogniser embedding` the embedding of each object's crop. `deskscope-crops` cuts every photo's object out, upright and square, into one folder per label: the training data for the CNN. `deskscope-eval` scores a recogniser on a test set with one sub-folder of frames per object; sub-folders named `unknown_*` hold objects that were never learned.

```sh
./build/bin/deskscope-db build train/ objects.csv
./build/bin/deskscope-db build train/ embeddings.csv --recogniser embedding
./build/bin/deskscope-db show objects.csv
./build/bin/deskscope-crops train/ crops/train          # then train the CNN: training/README.md

./build/bin/deskscope-eval objects.csv test/ --sweep --csv confusion.csv --sweep-csv sweep.csv
./build/bin/deskscope-eval test/ --recogniser embedding --train train/ --sweep
./build/bin/deskscope-eval test/ --recogniser cnn --sweep
./build/bin/deskscope-eval test/ --compare --db objects.csv --train train/ --compare-csv compare.csv
```

The evaluation reports accuracy overall and per object, the confusion matrix, the share of never-learned frames rejected as unknown and of known frames wrongly rejected, and the time to recognise an object. With `--sweep` it shows both rates across a range of thresholds and suggests the one where the two mistakes balance. `--threshold <t>` (in the recogniser's own units) and `--knn <k>` change the settings it scores. The embedding database comes from `--embeddings` or is built from the stills in `--train`; the CNN from `models/` (`--cnn-model`). `--compare` segments each frame once, names it with all three recognisers, and prints one table: accuracy, the two rejection rates at each recogniser's default threshold and at its suggested one, and milliseconds a frame.

Calibrate a camera from views of a 9x6 checkerboard, then replay a recording with augmented reality drawn on its target:

```sh
# a folder of images or a video; --board WxH (inner corners), --square S (world units)
./build/bin/deskscope-calibrate views/ camera.yml

./build/bin/deskscope-ar clip.mp4 --calib camera.yml --target checkerboard --out ar.mp4
./build/bin/deskscope-ar clip.mp4 --calib camera.yml --target painting --reference painting.jpg --out ar.mp4
./build/bin/deskscope-ar clip.mp4 --calib camera.yml --target markers --out ar.mp4 --frames stills/
./build/bin/deskscope-ar clip.mp4 --calib camera.yml --target painting --reference painting.jpg --out ar.mp4 --occlusion --coreml
```

`deskscope-calibrate` prints the camera matrix, distortion, field of view and reprojection error. `deskscope-ar` writes the video at the recording's own frame rate (`--width W` to scale it, `--frames dir` for stills, `--from F --to L` for part of a recording) and prints how often the target was found and the reprojection error of its points. A painting, shown full screen where the checkerboard was, is found by SIFT features (`--orb` for ORB) and followed by optical flow between detections; markers are ArUco 4x4 ids 0 to 3, each carrying its own piece of the scene. `--occlusion` hides the scene behind real things in front of it, such as a hand, using the depth network (`--depth-model` if it is not in `models/`, `--coreml` to run it on Core ML); `--show-depth` puts the depth map beside the picture, with what is in front of the scene marked. Without ONNX Runtime or the network, it says so and replays without occlusion.

## Layout

| Path | What |
|---|---|
| `core/` | The vision library: no camera, no windows, so every stage is testable on recorded frames |
| `app/` | The live program |
| `tools/` | Command-line programs: crop objects for the networks, build object databases, evaluate and compare the recognisers, calibrate a camera, replay AR on a recording |
| `training/` | Python (uv): exports the image embedding and trains the object classifier, both to ONNX |
| `tests/` | Unit tests (GoogleTest) |
| `models/` | Download script and model sources |
| `docs/` | [Architecture](docs/architecture.md) and [decision records](docs/adr/) |

## Background

Deskscope grew out of my computer vision coursework at Northeastern University. It rebuilds that work as one system around a single question: how far do classical techniques get you on a real desk, and where do learned models earn their cost?

## Licence

MIT. See [LICENSE](LICENSE).
