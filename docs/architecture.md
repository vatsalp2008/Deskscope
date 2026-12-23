# Architecture

Deskscope is one real-time pipeline: a camera looks at a desk, and every frame goes through the same stages, from finding the table to drawing on it.

```mermaid
flowchart LR
  SRC[Source<br/>camera, video, replay] --> CAL[Geometry<br/>calibration, target pose]
  SRC --> SEG[Segment<br/>threshold, morphology, regions]
  DEP[Depth<br/>monocular network + stabiliser] --> SEG
  SEG --> FEAT[Features<br/>shape moments, colour, texture]
  FEAT --> REC[Recognise<br/>shape kNN, embedding, CNN]
  FEAT --> CROP[Upright crop<br/>for the networks] --> REC
  REC --> DB[(Object database<br/>learns new objects)]
  REC --> AR[AR overlay<br/>labels, 3D objects]
  CAL --> AR
  DEP --> AR
  FEAT --> RET[Retrieval<br/>find similar]
```

## Modules

| Module | Responsibility | Status |
|---|---|---|
| `core/` | The vision library: no windows, no camera, no clock, so every stage runs on recorded frames in tests and benchmarks | classical modules, the frame pipeline, the three recognisers, geometry and network runners done |
| `core` · imgproc | Filters written on raw pixels: blur, gradients, quantisation, cartoon, colour and depth effects | done, tested against OpenCV |
| `core` · segment | Thresholding, morphology, connected regions | done, tested against OpenCV |
| `core` · shape | Moments, the oriented bounding box, invariant shape features | done, tested against OpenCV |
| `core` · features | Colour histograms, texture descriptors | done |
| `core` · recognise | The object database: scaled-Euclidean kNN and novelty for unknown objects; cosine nearest neighbour for embeddings | done |
| `core` · crop | Each object cut out upright for the networks: the moment axis levelled, a margin, padded square with the desk's own edge | done, tested on synthetic shapes |
| `core` · recogniser | One interface over three recognisers, each with its own unknown-object threshold: shape (the database above), embedding (ResNet18, cosine nearest neighbour) and CNN (ResNet18 fine-tuned on the objects). Shape and embedding learn at run time | done; the networks tested against synthetic shapes |
| `core` · retrieval | Ranking a gallery by feature distance | done |
| `core` · pipeline | One frame through every stage to a list of detections, each named by the active recogniser or marked unknown; learning objects by name and automatically | done |
| `core` · overlay | Drawing detections: oriented boxes, names, the unknown and cut-off marks | done |
| `core` · dataset | Image folders: replay order, labels from file and folder names | done |
| `core` · geometry | Camera calibration; the pose of a checkerboard, a painting (SIFT or ORB, with optical-flow tracking) or ArUco markers; drawing axes, boxes and an animated, shaded 3D scene with shadows | done, tested on synthetic views through a known camera |
| `core` · depth | Monocular depth through ONNX Runtime, with temporal stabilisation | done ([ADR 3](adr/0003-depth-input-and-provider.md)) |
| `core` · onnx_model | Image preprocessing shared with the Python side, and a runner for the embedding and the CNN | done, outputs match PyTorch |
| `app/` | The live program: source, pipeline, overlay, controls | live recognition from a camera, video, image or replayed folder by shape, embedding or CNN, with learning; depth and effects planned |
| `tools/` | Command-line programs: crop objects, build the object databases, evaluate and compare the recognisers, calibrate, replay AR, benchmark | `deskscope-crops`, `deskscope-db`, `deskscope-eval` (one recogniser, or all three compared), `deskscope-calibrate` and `deskscope-ar` done; benchmark planned |
| `training/` | Python: export the image embedding, train the object CNN in PyTorch, export both to ONNX | done; the CNN trains on crops from `deskscope-crops` |
| `tests/` | GoogleTest: each hand-written stage against OpenCV, geometry round trips, replayed sessions | stages, crops, the recognisers and the pipeline on synthetic frames; geometry and replayed sessions planned |

## Recognition

Every detection can be named three ways, behind one interface (`recogniser.h`), so the pipeline names objects with whichever is active and the evaluation scores all three on the same regions.

| Recogniser | Looks at | Learns | Unknown when |
|---|---|---|---|
| shape | the four invariant shape features, nearest neighbour under scaled Euclidean distance | at run time, one example per view | more than a set number of category radii from every object (`ObjectDB::novelty`) |
| embedding | the 512-value ResNet18 embedding of the upright crop, nearest neighbour under cosine distance | at run time, one example per view | the nearest example is further than a set cosine distance |
| CNN | the upright crop, through ResNet18 fine-tuned on crops of the objects | only by training again in Python | the top probability is below a set value |

The networks see the object through `uprightCrop` (`crop.h`): rotated so its moment axis is horizontal, the far-reaching end to the right, with a margin, square. `deskscope-crops` makes the CNN's training crops with the same function and settings, so training and live crops match. All three learn from the same labelled stills, so the comparison is fair: the shape and embedding databases are built from them, and the CNN trains on their crops, holding out a fifth of them for validation and never seeing a test frame.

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

## Rules the code keeps

- **`core` is pure.** It takes images and returns results. Time, cameras and windows belong to `app` and `tools`, which is what lets a recorded session replay identically in a test.
- **Deep models are optional at build time.** Without ONNX Runtime everything still builds; the stages that need a network report that they are unavailable.
- **Every number in the README comes from a tool in this repo**, run on data that can be recorded again.

Decisions are recorded in [`docs/adr/`](adr/).
