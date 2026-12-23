# 1. A C++ real-time core, with networks trained in Python

## Context

Deskscope processes every camera frame through classical stages (thresholding, morphology, region analysis, calibration, pose) and a few neural networks (monocular depth, an image embedding, an object classifier). The classical stages are written on raw pixels, and they need to keep up with a 30 to 60 frame-per-second camera. The networks need a training ecosystem.

## Decision

- The live pipeline is a C++17 library (`core/`) with a thin app on top, using OpenCV for image containers, I/O and reference implementations.
- Networks are trained in Python with PyTorch (`training/`) and exported to ONNX.
- The C++ side runs every network through ONNX Runtime. ONNX files are the only thing that crosses from Python to C++.

## Alternatives considered

- **Everything in Python.** Simpler to iterate on, but the hand-written pixel loops would be slow in Python, and a single runtime hides the cost of each stage.
- **A browser app.** Easiest to share with a link, but it means rewriting every stage for the web, and the camera, timing and GPU access are less predictable.
- **OpenCV's DNN module instead of ONNX Runtime.** One dependency fewer, but its support for newer operators lags behind ONNX Runtime's, and ONNX Runtime can hand work to hardware back ends such as Core ML.

## Consequences

- Two languages and two build systems. The boundary between them is narrow (a model file plus its expected input size and normalisation), and tests on both sides check the same preprocessing.
- ONNX Runtime is optional at build time, so the classical pipeline builds and runs anywhere OpenCV does.
