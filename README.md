# Deskscope

[![CI](https://github.com/vatsalp2008/Deskscope/actions/workflows/ci.yml/badge.svg)](https://github.com/vatsalp2008/Deskscope/actions/workflows/ci.yml)

Point a camera at a desk, and Deskscope works out what is on it. It finds every object and names it three ways: by hand-built shape features, by a pretrained image embedding, and by a CNN fine-tuned on 65 photos. It learns a new object from a single view and flags objects it has never seen. It also finds similar objects by colour, texture or embedding, and draws an animated 3D scene on a checkerboard, a painting or printed markers, which a hand passing in front hides, using monocular depth.

The classical stages are written in C++ on raw pixels and run live. The networks are trained in PyTorch and run in C++ through ONNX Runtime, on the CPU or on Core ML. Every stage is measured side by side, to answer one question with numbers: how far do classical techniques get on a real desk, and where do learned models earn their cost?

<p align="center">
  <img src="docs/media/hero.webp" width="720" alt="Deskscope naming scissors, flagging a jar it never learned as unknown, drawing a 3D scene on The Starry Night, and hiding the scene behind a hand that passes in front of it">
</p>

`C++17 · OpenCV · ONNX Runtime · Core ML · PyTorch · CMake · GoogleTest`

## Results

The numbers below were measured by Deskscope's own tools on recorded frames from one desk in one session (see [Limits](#limits)). [docs/results.md](docs/results.md) has the full tables, the tools' output, and the command behind every number.

### Recognition: classical against learned

The test set has 937 frames of 10 learned objects and 182 frames of 3 objects that were never learned. All three recognisers name the same segmented region in every frame:

| Recogniser | Top-1 | Accuracy | Never-learned rejected | Known wrongly rejected | ms per object, CPU / Core ML |
|---|---|---|---|---|---|
| Shape features, nearest neighbour | 95.6% | 95.4% | 67.0% | 0.9% | 0.007 |
| ResNet18 embedding, nearest neighbour | 98.5% | 96.7% | **100%** | 3.3% | 11.8 / 7.0 |
| CNN fine-tuned on the objects | 98.1% | **97.5%** | 56.0% | 1.9% | 16.8 / 5.9 |

Top-1 is the classifier alone. The other three columns use each recogniser's default threshold for calling an object unknown.

- **Four hand-built numbers per object come within three points of the networks** on objects they know, and run over a thousand times faster than either network on the CPU.
- **Only the embedding reliably says "I don't know".** It rejected all 182 never-learned frames, because its test is the distance to the nearest stored view, and a new object is simply far from all of them.
- **The CNN is confidently wrong about objects it has never seen.** It called a toy car a watch in 64 of 71 frames. A softmax has to share all its probability among the objects it knows, so the CNN rejected only 56% of never-learned frames.
- **Segmentation dominates the classical cost.** Segmenting a 640×480 frame takes 17 ms, which all three recognisers share. Morphology takes 14 ms of that.

### Find similar

Each of 200 test crops (20 per object) is used to rank the 65 training crops:

| Feature | Precision at 1 | Precision at 5 |
|---|---|---|
| ResNet18 embedding | **97.5%** | **96.8%** |
| rg chromaticity histogram, the best colour feature | 90.5% | 87.2% |
| Laws texture energy, the best texture feature | 79.0% | 68.4% |
| RGB histogram | 77.0% | 64.8% |
| Chance | 10.0% | 10.0% |

### Augmented reality

The iPhone camera is calibrated from 38 checkerboard views, with 0.218 px RMS reprojection error. On three handheld 1280×720 recordings:

| Target | Found in | Mean reprojection error | Pose, median |
|---|---|---|---|
| Checkerboard | 94.3% of 662 frames | 0.218 px | 11.3 ms |
| *The Starry Night*, by SIFT matching, then optical-flow tracking | 100% of 1,412 frames | 0.283 px | 2.2 ms tracking, 39 ms matching |
| ArUco markers | 99.6% of 985 frames | 0.637 px | 3.3 ms |

**Occlusion:** in two clips a hand passes in front of the scene, and the scene is hidden only during the pass (painting frames 7–11, marker frames 322–325). In 131 frames with nothing in front of it, nothing was hidden.

### Speed

Median per frame on an Apple M3 Pro, measured by `deskscope-bench`:

| Stage | CPU | Core ML |
|---|---|---|
| Segment and measure a 640×480 frame | 17.1 ms | |
| Name one object: shape, embedding, CNN | 0.007, 11.8, 16.8 ms | –, 7.0, 5.9 ms |
| Depth Anything V2 Small, 518×294 input | 145 ms | 37 ms |
| Occlusion (plane fit, mask, composite) | 6.5 ms | |
| Depth stabiliser | 0.37 ms | |

### Depth stabiliser

When each depth map is normalised on its own, the depth flickers on video. On the stillest 20 frames of a handheld recording, the stabiliser cuts the depth map's frame-to-frame change from 2.47 to 0.74 grey levels, 70% less. The price is lag: on a typical moving stretch it keeps 59% of the change. The recordings have no truly still stretch, and `deskscope-bench` reports that rather than hiding it.

### Tests

There are 238 GoogleTest tests. They check each hand-written stage against OpenCV's own, the geometry through a synthetic camera, and the C++ preprocessing against PyTorch's. CI builds and tests on macOS with ONNX Runtime and on Ubuntu without it.

## How it works

### Segmentation and shape

<img src="docs/media/segmentation.webp" width="480" align="right" alt="Scissors on white paper, outlined by an oriented box along their axis, with the binary mask in the corner">

Objects lie on white paper. Each frame goes through these stages:

1. **Blur.**
2. **Saturation darkening.** Saturated pixels are darkened, so a bright coloured object still stands out from the paper.
3. **Threshold.** The cut is chosen per frame by ISODATA.
4. **Morphology.** It closes pinholes and removes speckle.
5. **Labelling.** Two-pass labelling with union-find splits the mask into regions.

Every stage is written on raw pixels and tested against OpenCV's equivalent.

Each region gets its moments, an oriented box along its axis of least inertia, and four features that stay the same when the object is moved, turned or scaled:

- the share of its box it fills;
- the box's aspect ratio;
- the first two Hu moments.

A region touching the frame edge is drawn red and never named or learned. It is usually an object with a hand still on it.

<br clear="right">

### Three recognisers, one interface

<img src="docs/media/recognisers.webp" alt="Top row: shape, embedding and CNN all name the scissors. Bottom row: a toy car none of them learned; shape and embedding mark it unknown, the CNN calls it a watch">

The top row shows all three recognisers naming the scissors. The bottom row shows a toy car that none of them learned: the shape and embedding recognisers mark it unknown, and the CNN calls it a watch.

| Recogniser | Looks at | Unknown when |
|---|---|---|
| **shape** | the four invariant features, nearest neighbour, each feature scaled by its spread | more than 2.5 of the nearest object's own radii away |
| **embedding** | 512 values from an ImageNet ResNet18, nearest neighbour by cosine distance | further than 0.15 from every stored view |
| **CNN** | the same ResNet18 fine-tuned on crops of the 65 stills | its top probability is below 0.5 |

The networks see each object through one function, which turns it upright on its moment axis and crops it square. Training and run time use the same crops. The shape and embedding recognisers learn a new object at run time from a key press, or automatically when an unknown object is held still. The CNN learns only by training again. The design, and why each recogniser has its own rule for unknown objects, is in [ADR 4](docs/adr/0004-recognisers-and-unknown-objects.md).

### Find similar

<img src="docs/media/search.webp" alt="One watch crop ranked against the gallery twice: by the embedding, all five matches are watches; by an RGB histogram, one watch, three toothbrushes and a knife">

Here one watch is ranked twice. The embedding (top) returns five watches. The RGB histogram (bottom) mostly sees the white paper, so it returns toothbrushes and a knife. `deskscope-search` ranks a gallery by any of 11 colour and texture features or by the embedding. Its `--evaluate` mode scores all of them.

### Calibration and AR targets

<img src="docs/media/ar_targets.webp" alt="The same animated scene, a windmill, a house, trees and a balloon, standing on a checkerboard, on The Starry Night, and on two ArUco markers each carrying one piece">

The camera is calibrated from checkerboard views with OpenCV's `calibrateCamera` (square pixels, five distortion coefficients). Each target then gives a pose for every frame:

- **Checkerboard:** from its inner corners.
- **Painting:** SIFT matches are filtered by a RANSAC homography and solved with IPPE. Lucas-Kanade tracking follows the painting between detections, with a forward-backward check, and detection runs again every few frames.
- **Markers:** each marker gets its own pose.

The scene is drawn without a 3D library. It uses the painter's algorithm, flat shading and cast shadows. Its animation runs on the recording's clock, so a replay is identical every time.

### Occlusion with monocular depth

<img src="docs/media/occlusion.webp" alt="A hand passing in front of the painting hides the virtual tree behind it; beside it, the depth map with the target outlined in yellow and the scene in white">

Depth Anything V2 returns relative inverse depth, with a scale and shift that change from frame to frame. Deskscope handles that in four steps:

1. It fits the target's plane robustly in the depth map: a least-median-of-squares search, then reweighting with Tukey's biweight.
2. It measures the network's scale against the true inverse depth that the pose gives.
3. It compares real surfaces with the virtual scene's own depth. A hand hides the scene only where the hand is nearer than the scene, not merely nearer than the screen.
4. A temporal stabiliser steadies the map.

### Style effects

<img src="docs/media/effects.webp" alt="The scissors in sepia, cartoon, quantised and colour pop, each with the recogniser's box still drawn on top">

The app can draw a style effect under its overlay: sepia, a cartoon effect (after Winnemöller et al., 2006), quantisation, colour pop, depth fog and depth edges. Colour pop keeps the colour of the object under the camera. The pipeline still segments and recognises the original frame, so an effect never changes what an object is called.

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

ONNX Runtime is optional. Without it, everything builds, and the deep-learning stages report that they are unavailable. To download the pretrained models, run `models/download_models.sh`. To train the CNN on your own objects, see [`training/`](training/README.md).

## Run

```sh
./build/bin/deskscope                       # camera 0
./build/bin/deskscope 1 --db objects.csv    # another camera, with an object database
./build/bin/deskscope clip.mp4              # a video or an image
./build/bin/deskscope frames/ --fps 5       # a folder of frames, replayed in order
./build/bin/deskscope --db objects.csv --embeddings embeddings.csv --coreml \
    --depth-model models/depth_anything_v2_small_fp16.onnx
```

Point the camera down at objects on white paper. Each object gets its oriented box, its axis and a name:

- **green** when it is recognised;
- **orange with a question mark** when it is unlike anything learned;
- **red** when it runs off the frame, which usually means a hand is still on it.

The status bar shows which recogniser is active. The networks are read from `models/` (`--models` for another folder) and run on the CPU, or on Core ML with `--coreml`. A recogniser whose network is missing is skipped. `--db` and `--embeddings` load the shape and embedding databases, and the app saves what it learns back to them.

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
| `0`–`6` | Effect: off, sepia, cartoon, quantise, colour pop, depth fog, depth edges. The depth effects need `--depth-model`, and the network runs only while one is on |
| space, `s`, `q` | Pause; save the frame and the annotated view to `captures/`; quit |

`n`, `a`, `d` and `w` act on the shape or embedding recogniser, whichever is active. The CNN cannot learn at run time.

### Tools

| Tool | Does |
|---|---|
| `deskscope-db` | Builds an object database from labelled photos: shape features, or with `--recogniser embedding` the embedding of each object's crop. The label is the file name without its trailing index (`bell_13.png`), or the sub-folder's name |
| `deskscope-crops` | Cuts every photo's object out, upright and square, one folder per label: the CNN's training data |
| `deskscope-eval` | Scores a recogniser on a test set with one sub-folder of frames per object, where `unknown_*` folders hold never-learned objects. It reports accuracy per object, the confusion matrix, both rejection rates and the time per object. `--sweep` tries a range of thresholds; `--compare` scores all three recognisers on the same regions |
| `deskscope-search` | Ranks a gallery of crops by similarity to a query and draws the query with its nearest matches. `--evaluate` reports precision at 1 and 5 for every feature |
| `deskscope-bench` | Times every stage on recorded frames (median and 90th percentile, CPU and `--coreml`) and measures the depth stabiliser's flicker. It writes both as CSV |
| `deskscope-render` | Replays a folder or video through the app's own pipeline, overlay and effects, and writes the app's view to an MP4, with stills if asked |
| `deskscope-calibrate` | Calibrates a camera from views of a 9×6 checkerboard, in a folder or a video |
| `deskscope-ar` | Replays a recording with AR on a checkerboard, a painting (`--reference`) or markers. `--occlusion` and `--show-depth` add depth; `--from` and `--to` replay part of a recording |

```sh
./build/bin/deskscope-db build train/ objects.csv
./build/bin/deskscope-crops train/ crops/train
./build/bin/deskscope-eval test/ --compare --db objects.csv --train train/
./build/bin/deskscope-search crops/test/watch/frame_0088.png crops/train --feature embedding --out similar.png
./build/bin/deskscope-bench --coreml --csv bench.csv
./build/bin/deskscope-render test/scissor --out scissor.mp4 --recogniser cnn --effect cartoon
./build/bin/deskscope-calibrate views/ camera.yml
./build/bin/deskscope-ar clip.mp4 --calib camera.yml --target painting --reference painting.jpg \
    --out ar.mp4 --occlusion --coreml
```

Every tool prints its options with `--help`.

## Reproduce the numbers

Run from the repository root, with the data laid out as in [docs/results.md](docs/results.md#the-data):

| Numbers | Command |
|---|---|
| Recogniser comparison, per-object accuracy, never-learned objects | `deskscope-eval data/objects/test --compare --db data/objects/objects.csv --train data/objects/train` |
| Confusion matrices and threshold sweeps | `deskscope-eval ... --recogniser shape\|embedding\|cnn --sweep` |
| Find-similar precision | `deskscope-search --evaluate data/crops/test data/crops/train` |
| Latency, depth stabiliser | `deskscope-bench --coreml` |
| Calibration error | `deskscope-calibrate data/ar/views_iphone out.yml` |
| AR detection rate and reprojection error | `deskscope-ar data/ar/raw_0N.mp4 --calib data/ar/iphone.yml --target ...` |
| Frames where occlusion hid the scene | `deskscope-ar ... --from F --to L --show-depth --coreml` |
| Test count | `ctest --preset macos` |

## Limits

- **One session.** The training stills and test frames were recorded at one desk, in one light, in one sitting. The accuracy here says nothing yet about another room or another day.
- **65 training photos,** 5 to 8 per object. **Three never-learned objects:** the rejection rates rest on 182 frames of a toy car, a forearm and a jar.
- **Some thresholds are tuned on the test frames.** The suggested thresholds that `deskscope-eval --sweep` reports are tuned on the test frames themselves. The headline numbers use the defaults, and the suggested ones are reported only in [docs/results.md](docs/results.md).
- **The data set isn't published.** The tools re-measure everything on anyone's own recordings, but these exact numbers can't be checked without the data.
- **One machine.** The timings are from an Apple M3 Pro.

## What's next

- Record test sessions on other days, desks and lighting, and measure how far each recogniser carries over.
- Calibrate the CNN's confidence for unknown objects, for example with the embedding's distance as a gate.
- Run depth on its own thread in the app, so the depth effects show the latest map without holding back the frame rate.
- Mount the camera and record a truly still stretch, to measure the stabiliser where nothing moves.
- Publish a small sample of the data set, so the numbers can be checked.

## Layout

| Path | What |
|---|---|
| `core/` | The vision library. It has no camera and no windows, so every stage runs on recorded frames in tests and benchmarks |
| `app/` | The live program; its session, effects and view are a library that `deskscope-render` shares |
| `tools/` | The command-line programs above |
| `training/` | Python (uv): exports the image embedding and trains the object classifier, both to ONNX |
| `tests/` | Unit tests (GoogleTest) |
| `models/` | Download script and model sources |
| `docs/` | [Architecture](docs/architecture.md), [results](docs/results.md) and [decision records](docs/adr/) |

## Background

Deskscope grew out of my computer vision coursework at Northeastern University. It rebuilds that work as one system around a single question: how far do classical techniques get you on a real desk, and where do learned models earn their cost?

## Licence

MIT. See [LICENSE](LICENSE).
