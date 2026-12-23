# Models

Pretrained models are downloaded, not committed. Fetch them with:

```sh
models/download_models.sh
```

The script pins each file to one upstream revision and checks its SHA-256, so every machine runs the same weights.

| File | What it does | Source | Licence |
|---|---|---|---|
| `depth_anything_v2_small_fp16.onnx` | Relative depth from a single image | [onnx-community/depth-anything-v2-small](https://huggingface.co/onnx-community/depth-anything-v2-small), `onnx/model_fp16.onnx` | Apache-2.0 |

The object classifier that Deskscope trains on your own objects will be exported here too, once the training code lands.
