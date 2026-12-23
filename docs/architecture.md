# Architecture

Deskscope is one real-time pipeline: a camera looks at a desk, and every frame goes through the same stages, from finding the table to drawing on it.

```mermaid
flowchart LR
  SRC[Source<br/>camera, video, replay] --> SEG[Segment<br/>threshold, morphology, regions]
  SEG --> FEAT[Shape<br/>moments, oriented box, invariants]
  FEAT --> REC[Recognise<br/>shape kNN, embedding, CNN]
  FEAT --> CROP[Upright crop<br/>for the networks] --> REC
  REC --> DB[(Object database<br/>learns new objects)]
  CROP --> RET[Find similar<br/>colour, texture, embedding]
  REC --> OVL[Overlay<br/>boxes, names, unknown marks]
  SRC --> FX[Style effects<br/>sepia, cartoon, depth fog] --> OVL
  SRC --> CAL[Geometry<br/>calibration, target pose] --> AR[AR scene<br/>painter's algorithm, shadows]
  DEP[Depth<br/>network + stabiliser] --> OCC[Occlusion<br/>plane fit, mask]
  AR --> OCC
  DEP --> FX
```

## Modules

| Module | Responsibility | Status |
|---|---|---|
| `core/` | The vision library: no windows, no camera, no clock, so every stage runs on recorded frames in tests and benchmarks | done |
| `core` · imgproc | Filters written on raw pixels: blur, gradients, quantisation, cartoon, colour and depth effects | done, tested against OpenCV; the effects are the app's style layer |
| `core` · segment | Thresholding, morphology, connected regions | done, tested against OpenCV |
| `core` · shape | Moments, the oriented bounding box, invariant shape features | done, tested against OpenCV |
| `core` · features | Colour histograms, texture descriptors | done |
| `core` · recognise | The object database: scaled-Euclidean kNN and novelty for unknown objects; cosine nearest neighbour for embeddings | done |
| `core` · crop | Each object cut out upright for the networks: the moment axis levelled, a margin, padded square with the desk's own edge | done, tested on synthetic shapes |
| `core` · recogniser | One interface over three recognisers, each with its own unknown-object threshold: shape (the database above), embedding (ResNet18, cosine nearest neighbour) and CNN (ResNet18 fine-tuned on the objects). Shape and embedding learn at run time | done; the networks tested against synthetic shapes |
| `core` · retrieval | Ranking a gallery by feature distance | done; `deskscope-search` ranks object crops with it |
| `core` · pipeline | One frame through every stage to a list of detections, each named by the active recogniser or marked unknown; learning objects by name and automatically | done |
| `core` · overlay | Drawing detections: oriented boxes, names, the unknown and cut-off marks | done |
| `core` · dataset | Image folders: replay order, labels from file and folder names | done |
| `core` · geometry | Camera calibration; the pose of a checkerboard, a painting (SIFT or ORB, with optical-flow tracking) or ArUco markers; drawing axes, boxes and an animated, shaded 3D scene with shadows | done, tested on synthetic views through a known camera |
| `core` · depth | Monocular depth through ONNX Runtime, with temporal stabilisation | done ([ADR 3](adr/0003-depth-input-and-provider.md)) |
| `core` · onnx_model | Image preprocessing shared with the Python side, and a runner for the embedding and the CNN | done, outputs match PyTorch |
| `app/` | The live program: source, pipeline, overlay, controls, style effects | done: live recognition from a camera, video, image or replayed folder by shape, embedding or CNN, with learning, and style and depth effects under the overlay |
| `tools/` | Command-line programs: crop objects, build the object databases, evaluate and compare the recognisers, search a gallery, time every stage, render the app's view to video, calibrate, replay AR | done: `deskscope-crops`, `deskscope-db`, `deskscope-eval`, `deskscope-search`, `deskscope-bench`, `deskscope-render`, `deskscope-calibrate`, `deskscope-ar` |
| `training/` | Python: export the image embedding, train the object CNN in PyTorch, export both to ONNX | done; the CNN trains on crops from `deskscope-crops` |
| `tests/` | GoogleTest: each hand-written stage against OpenCV, geometry round trips, the networks against PyTorch | done: stages, crops, the recognisers and the pipeline on synthetic frames; geometry, markers, the painting target and occlusion through a synthetic camera. Recorded sessions are measured by the tools rather than unit-tested, since the recordings are not published |

## Recognition

Every detection can be named three ways, behind one interface (`recogniser.h`), so the pipeline names objects with whichever is active and the evaluation scores all three on the same regions.

| Recogniser | Looks at | Learns | Unknown when |
|---|---|---|---|
| shape | the four invariant shape features, nearest neighbour under scaled Euclidean distance | at run time, one example per view | more than a set number of category radii from every object (`ObjectDB::novelty`) |
| embedding | the 512-value ResNet18 embedding of the upright crop, nearest neighbour under cosine distance | at run time, one example per view | the nearest example is further than a set cosine distance |
| CNN | the upright crop, through ResNet18 fine-tuned on crops of the objects | only by training again in Python | the top probability is below a set value |

The networks see the object through `uprightCrop` (`crop.h`): rotated so its moment axis is horizontal, the far-reaching end to the right, with a margin, square. `deskscope-crops` makes the CNN's training crops with the same function and settings, so training and live crops match. All three learn from the same labelled stills, so the comparison is fair: the shape and embedding databases are built from them, and the CNN trains on their crops, holding out a fifth of them for validation and never seeing a test frame. Why each recogniser has its own rule for unknown objects, and what was tried instead, is in [ADR 4](adr/0004-recognisers-and-unknown-objects.md).

## Geometry

The world is attached to the target and measured in its own units: squares for the checkerboard, marker sides for a marker. A painting shown in place of the checkerboard covers the same area of the screen, so it shares the board's world and the same scene stands on either. Nothing needs the real size of a square; on the laptop screen in the recordings one square measured one inch.

| Header | What |
|---|---|
| `geometry.h` | Calibration (load, save, scale to another frame size), the checkerboard, pose, projection, drawing axes, boxes and outlines |
| `feature_target.h` | A picture as the target: feature matching, a RANSAC homography, planar pose, optical-flow tracking between detections |
| `markers.h` | ArUco markers, each with its own pose; built on whichever OpenCV API is present ([ADR 2](adr/0002-aruco-across-opencv-versions.md)) |
| `ar_scene.h` | The animated scene, drawn with the painter's algorithm, flat shading and cast shadows, using no 3D library |
| `occlusion.h` | Hiding the scene behind real things in front of it, from monocular depth: a robust fit of the target's plane in the depth map, the network's scale from the pose, a test against the scene's own depth (which `drawMesh` writes on request) rather than the plane's, and compositing |

`deskscope-calibrate` and `deskscope-ar` (in `tools/ar/`) run these on recordings; the AR replay drives the animation from the frame number, so a replay is identical every time.

## The app's view

What the live window shows is built by `app/src` as a library (`deskscope_view`): the session (the pipeline, the recognisers and what each key does), the style effects, and the drawing. The app shows it in a window; `deskscope-render` writes the same view to a video file, so a demonstration replayed from a recording is exactly what the app would have drawn.

The effects restyle only the picture under the overlay. The pipeline segments and recognises the original frame, so an effect never changes what an object is called. The depth effects run the depth network only while one is on.

## Measuring

| Tool | Measures |
|---|---|
| `deskscope-eval` | Accuracy per recogniser and per object, never-learned objects rejected, known objects wrongly rejected, a threshold sweep; `--compare` for all three on the same regions |
| `deskscope-search --evaluate` | Precision at 1 and at 5 of "find similar", per colour, texture and embedding feature |
| `deskscope-bench` | Latency of every stage, median and 90th percentile, on the CPU and Core ML; the depth stabiliser's flicker on still and moving stretches of a recording |
| `deskscope-calibrate`, `deskscope-ar` | Calibration error; how often each AR target is found and the reprojection error of its points; where occlusion hid the scene |

The commands and their full output are in [results.md](results.md).

## Rules the code keeps

- **`core` is pure.** It takes images and returns results. Time, cameras and windows belong to `app` and `tools`, which is what lets a recorded session replay identically in a test.
- **Deep models are optional at build time.** Without ONNX Runtime everything still builds; the stages that need a network report that they are unavailable.
- **Every number in the README comes from a tool in this repo**, run on data that can be recorded again.

Decisions are recorded in [`docs/adr/`](adr/).
