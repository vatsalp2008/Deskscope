# Architecture

Deskscope is one real-time pipeline: a camera looks at a desk, and every frame goes through the same stages, from finding the table to drawing on it.

```mermaid
flowchart LR
  SRC[Source<br/>camera, video, replay] --> CAL[Geometry<br/>calibration, table plane]
  SRC --> SEG[Segment<br/>threshold, morphology, regions]
  DEP[Depth<br/>monocular network + stabiliser] --> SEG
  SEG --> FEAT[Features<br/>shape moments, colour, texture]
  FEAT --> REC[Recognise<br/>kNN, embedding, CNN]
  REC --> DB[(Object database<br/>learns new objects)]
  REC --> AR[AR overlay<br/>labels, sizes, 3D objects]
  CAL --> AR
  DEP --> AR
  FEAT --> RET[Retrieval<br/>find similar]
```

## Modules

| Module | Responsibility | Status |
|---|---|---|
| `core/` | The vision library: no windows, no camera, no clock, so every stage runs on recorded frames in tests and benchmarks | classical modules and network runners done |
| `core` · imgproc | Filters written on raw pixels: blur, gradients, quantisation, cartoon, colour and depth effects | done, tested against OpenCV |
| `core` · segment | Thresholding, morphology, connected regions | done, tested against OpenCV |
| `core` · shape | Moments, the oriented bounding box, invariant shape features | done, tested against OpenCV |
| `core` · features | Colour histograms, texture descriptors | done |
| `core` · recognise | Scaled-Euclidean kNN, embedding nearest neighbour, the trained CNN; unknown-object rejection | kNN and unknown-object rejection done; embedding and CNN recognisers to wire up |
| `core` · retrieval | Ranking a gallery by feature distance | done |
| `core` · geometry | Camera calibration, target and marker pose, the table plane, measurement in centimetres | planned |
| `core` · depth | Monocular depth through ONNX Runtime, with temporal stabilisation | done ([ADR 2](adr/0003-depth-input-and-provider.md)) |
| `core` · onnx_model | Image preprocessing shared with the Python side, and a runner for the embedding and the CNN | done, outputs match PyTorch |
| `app/` | The live program: source, pipeline, overlay, controls | frame viewer |
| `tools/` | Command-line programs: calibrate, build the object database, evaluate, benchmark | planned |
| `training/` | Python: export the image embedding, train the object CNN in PyTorch, export both to ONNX | done; awaits object crops from the pipeline |
| `tests/` | GoogleTest: each hand-written stage against OpenCV, geometry round trips, replayed sessions | started |

## Rules the code keeps

- **`core` is pure.** It takes images and returns results. Time, cameras and windows belong to `app` and `tools`, which is what lets a recorded session replay identically in a test.
- **Deep models are optional at build time.** Without ONNX Runtime everything still builds; the stages that need a network report that they are unavailable.
- **Every number in the README comes from a tool in this repo**, run on data that can be recorded again.

Decisions are recorded in [`docs/adr/`](adr/).
