# 3. Depth input size and execution provider

## Context

Depth runs on every camera frame, through Depth Anything V2 Small in half precision (`models/depth_anything_v2_small_fp16.onnx`). The file declares:

| | Name | Type | Shape |
|---|---|---|---|
| Input | `pixel_values` | float32 | `[batch_size, 3, height, width]`, all open |
| Output | `predicted_depth` | float32 | `[batch_size, 14·⌊height/14⌋, 14·⌊width/14⌋]` |

The weights are half precision; the file converts at its edges, so the C++ side reads and writes ordinary floats. The network cuts its input into 14-pixel patches, so both sides should be multiples of 14. It was trained at 518 pixels, with ImageNet mean and standard deviation, and returns relative inverse depth: larger is nearer, in no fixed unit.

Two choices set the frame rate: how large an input to feed it, and where ONNX Runtime runs it.

## Measurements

Per 1280×720 frame, including preprocessing and resizing the depth map back up, averaged over 35 to 40 frames of a recorded desk video after 5 warm-up frames. Apple M3 Pro, ONNX Runtime 1.30 from Homebrew, other jobs running on the machine.

| Provider | Input | Shapes | Per frame | Load |
|---|---|---|---|---|
| CPU | 280×154 | fixed | 47 ms | 0.3 s |
| CPU | 392×224 | fixed | 86 ms | 0.3 s |
| CPU | **518×294** | fixed | **151 ms** | 0.3 s |
| CPU | 518×294 | open | 199 ms | 0.2 s |
| CPU | 518×518 | fixed | 329 ms | 0.2 s |
| CPU | 924×518 | fixed | 713 ms | 0.3 s |
| Core ML, ML Program | **518×294** | fixed | **36–38 ms** | 34 s; 6 s cached |
| Core ML, ML Program | 518×294 | open | 310 ms | 3 s |
| Core ML, NeuralNetwork | 518×294 | fixed | 155 ms | 0.2 s |

Core ML runs on all of the CPU, GPU and Neural Engine; restricted to the CPU and GPU it took 43 ms, to the CPU and Neural Engine 56 ms.

With open shapes, Core ML refuses to compile most of the network ("unbounded dimension") and ONNX Runtime falls back to the CPU partition by partition, slower than the CPU alone. The older NeuralNetwork format cannot express most of a vision transformer and runs no faster than the CPU.

On the same frames, Core ML and the CPU differ by 0.7 grey levels on average once normalised to 8 bits; the worst pixel differs by 3.8% of the depth range.

## Decision

- **Input: 518 on the long side, the short side scaled to the frame's aspect ratio**, each rounded to a multiple of 14: 518×294 for 16:9, from `depthInputSize`. 518 is the resolution the network was trained at. A square 518×518 input stretches the frame and costs twice as much for no extra detail along the short side. The reference preprocessing for this network puts 518 on the *short* side, 924×518 for 16:9, which is nearly five times slower on the CPU.
- **The input size is fixed when `DepthEstimator` is built.** Its open dimensions are pinned before the session is created, which is 20% faster on the CPU and the only way Core ML takes the network at all. The app knows its camera resolution before the first frame, so this costs nothing.
- **CPU by default; Core ML as a constructor option** (`OnnxOptions::provider`), falling back to the CPU where Core ML is not in the build or cannot take the network. The CPU loads in a fraction of a second, so tests and command-line tools use it. The live app on a Mac asks for Core ML, which is four times faster per frame.
- **Core ML compiles once per machine.** Converting the network takes about 34 s. `OnnxOptions::coreMlCacheDir` keeps the converted network, and the next load takes 6 s. Core ML keys its cache on the model's path alone, so each input size gets its own subdirectory.

## Alternatives considered

- **A smaller input on the CPU.** 280×154 reaches about 20 frames per second without Core ML, at a quarter of the resolution. Object edges, which the occlusion stage depends on, are what a smaller input loses first. Left available through `depthInputSize(frame, longSide)` for machines without Core ML.
- **Open shapes, sized from each frame.** One session would accept any frame. It is slower on the CPU and unusable with Core ML.
- **The full-precision file.** Twice the download for a network that Core ML runs in half precision anyway.

## Consequences

- At 518×294 on Core ML, depth costs 36–38 ms per frame, about 26 frames per second on its own. Depth and recognition together will not reach 30 frames per second on one thread. The live pipeline should run depth on its own thread and use the most recent map, rather than wait for it.
- The first Core ML run on a machine pauses for about half a minute. The app should say so, and keep the cache somewhere persistent.
- Temporal stabilisation (`DepthStabiliser`) costs about 0.5 ms per frame at 1280×720, so it is always on.
- A camera with another aspect ratio needs a new estimator, and with Core ML another one-time conversion.
