# Models

Pretrained models are downloaded, not committed. Fetch them with:

```sh
models/download_models.sh
```

The script pins each file to one upstream revision and checks its SHA-256, so every machine runs the same weights.

| File | What it does | Source | Licence |
|---|---|---|---|
| `depth_anything_v2_small_fp16.onnx` | Relative depth from a single image | [onnx-community/depth-anything-v2-small](https://huggingface.co/onnx-community/depth-anything-v2-small), `onnx/model_fp16.onnx` | Apache-2.0 |
| `resnet18_embedding.onnx` | A 512-value description of an image crop, for the embedding recogniser | torchvision ResNet18 with ImageNet weights (`IMAGENET1K_V1`), final layer removed; produced by `training/export_embedding.py` | BSD-3-Clause |
| `object_classifier.onnx`, `object_classifier.labels.txt` | One probability per object you have taught it, and the labels in output order | fine-tuned on your own object crops by `training/train_classifier.py`, from the same ResNet18 weights | yours; base weights BSD-3-Clause |

The last two are built rather than downloaded; see [`training/README.md`](../training/README.md).
