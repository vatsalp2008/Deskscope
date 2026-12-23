"""Exporting a PyTorch image network to the ONNX file the C++ side loads.

Every network crosses over the same way: one input named by the caller, of
shape 1x3xHxW (batch fixed at 1, since the live pipeline runs one crop at a
time), one output, ONNX opset 17. The export is then run in ONNX Runtime and
compared with PyTorch on the same inputs, so a broken export fails here
rather than as quietly wrong answers in C++.
"""

from pathlib import Path

import numpy as np
import onnx
import onnx.version_converter
import onnxruntime as ort
import torch

from preprocess import INPUT_SIZE

OPSET = 17
_EXPORTER_OPSET = 18


def export(model: torch.nn.Module, path: Path, input_name: str, output_name: str,
           size: tuple[int, int] = INPUT_SIZE) -> None:
    """Exports model (in eval mode, on the CPU) to path as an opset-17 ONNX file."""
    model = model.cpu().eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    example = torch.zeros(1, 3, size[1], size[0])
    # The exporter works in opset 18 and up. Converting down only succeeds
    # after its optimiser has folded constants (opset 17 needs reduction axes
    # as constants), so export at 18 and convert the optimised graph.
    program = torch.onnx.export(model, (example,), dynamo=True, opset_version=_EXPORTER_OPSET,
                                input_names=[input_name], output_names=[output_name],
                                external_data=False, verbose=False)
    proto = onnx.version_converter.convert_version(program.model_proto, OPSET)
    _strip_debug_metadata(proto)
    onnx.checker.check_model(proto, full_check=True)
    onnx.save(proto, path)


def _strip_debug_metadata(proto: onnx.ModelProto) -> None:
    """Drops the exporter's per-node debugging notes.

    They hold Python stack traces, with the absolute paths of the machine the
    export ran on, and nothing a runtime reads.
    """
    graph = proto.graph
    for item in [*graph.node, *graph.input, *graph.output, *graph.value_info, *graph.initializer]:
        del item.metadata_props[:]
        item.doc_string = ""
    del graph.metadata_props[:]


def max_difference(model: torch.nn.Module, path: Path, inputs: list[np.ndarray]) -> float:
    """The largest absolute difference between PyTorch and ONNX Runtime outputs.

    inputs: 1x3xHxW float32 arrays, as preprocess.to_tensor returns.
    """
    model = model.cpu().eval()
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    worst = 0.0
    with torch.no_grad():
        for x in inputs:
            expected = model(torch.from_numpy(x)).numpy()
            got = session.run(None, {name: x})[0]
            if got.shape != expected.shape:
                raise RuntimeError(f"ONNX output shape {got.shape}, PyTorch {expected.shape}")
            worst = max(worst, float(np.abs(got - expected).max()))
    return worst
