# Training

Python code that produces the networks Deskscope runs in C++: the image embedding, exported from a pretrained ResNet18, and the object classifier, fine-tuned on crops of your own objects. Both end up as ONNX files in `models/`, the only thing that crosses from here to C++ (see [ADR 1](../docs/adr/0001-cpp-core-python-training.md)).

Dependencies are managed with [uv](https://docs.astral.sh/uv/), on Python 3.12 or 3.13; `uv.lock` pins every version. Run everything from this folder; `uv run` creates the environment on first use.

## The image embedding

```sh
uv run export_embedding.py
```

Writes `models/resnet18_embedding.onnx`: torchvision's ResNet18 with ImageNet weights (BSD-3-Clause) and its final layer removed, so a 224×224 crop becomes the 512 values of its global average pool. Opset 17, batch 1, input `image` of 1×3×224×224, output `embedding` of 1×512. The script runs the exported file in ONNX Runtime against PyTorch and stops if they disagree.

## The object classifier

The classifier trains on upright crops of your objects, cut by `deskscope-crops` with the same function the live recognisers use, so it is trained on exactly what it will be shown. From the repository root, with the labelled stills in `data/objects/train/` (`bell_13.png`, ...) and recorded test frames in `data/objects/test/<label>/`:

```sh
./build/bin/deskscope-crops data/objects/train data/crops/train
./build/bin/deskscope-crops data/objects/test data/crops/test     # for looking at; training never reads it

cd training
uv sync
uv run python train_classifier.py --crops ../data/crops --out ../models
```

`--crops` holds one folder of images per object, and the script reads only its `train/` folder:

```
crops/train/bell/bell_13.png
crops/train/game box/game box_20.png
...
```

A fifth of each object's crops is held out for validation (`--val-fraction`). The test frames are never used, so the CNN learns from the same stills the shape and embedding recognisers are built from, and `deskscope-eval --compare` compares the three fairly. The script fine-tunes an ImageNet-pretrained ResNet18 (why ResNet18 is explained at the top of `train_classifier.py`), keeps the weights from the epoch with the best validation accuracy, and writes:

- `object_classifier.onnx`: input `image` of 1×3×224×224, output `probabilities` of 1×N, softmax included;
- `object_classifier.labels.txt`: the N labels, one per line, in output order.

`deskscope` and `deskscope-eval` pick both files up from `models/`.

Training augments every crop with a random rotation, flips, a random scale and crop, and colour jitter, which a few dozen photos per object need. It runs on Apple's GPU (MPS) when available. Seeds are fixed (`--seed`), so the split and augmentation repeat; GPU kernels can still differ slightly between runs.

## Preprocessing

`preprocess.py` is the contract with C++. It must match `imageToTensor` in [`core/include/deskscope/onnx_model.h`](../core/include/deskscope/onnx_model.h) exactly: resize to 224×224 (area averaging when shrinking both ways, bilinear otherwise), BGR to RGB, `(v / 255 - mean) / std` with ImageNet's mean and standard deviation, NCHW. Change one side and the other has to change with it.

The C++ test `OnnxImageModel.EmbeddingMatchesPyTorchOnTheFixture` checks this end to end. It runs the exported embedding through `OnnxImageModel` on `tests/fixtures/embedding_input.png` and compares with the values PyTorch computed for the same image. Regenerate the fixture after changing the embedding or the preprocessing:

```sh
uv run make_parity_fixture.py
```
