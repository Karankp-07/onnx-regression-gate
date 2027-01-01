"""Generate deterministic ONNX test fixtures for OV-ORT Gate."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "fixtures" / "models"
INPUTS_DIR = ROOT / "fixtures" / "inputs"


def build_tiny_residual_model(out_path: Path) -> None:
    """Create a small deterministic residual Conv->Relu->GAP->Gemm classifier.

    Input shape:  [1, 3, 16, 16] (float32)
    Output shape: [1, 10]        (float32)
    """
    rng = np.random.default_rng(42)

    w1 = (rng.standard_normal((8, 3, 3, 3)) * 0.1).astype(np.float32)
    b1 = np.zeros(8, dtype=np.float32)
    w2 = (rng.standard_normal((8, 8, 3, 3)) * 0.1).astype(np.float32)
    b2 = np.zeros(8, dtype=np.float32)
    fc_w = (rng.standard_normal((10, 8)) * 0.1).astype(np.float32)
    fc_b = np.zeros(10, dtype=np.float32)

    initializers = [
        numpy_helper.from_array(w1, "w1"),
        numpy_helper.from_array(b1, "b1"),
        numpy_helper.from_array(w2, "w2"),
        numpy_helper.from_array(b2, "b2"),
        numpy_helper.from_array(fc_w, "fc_w"),
        numpy_helper.from_array(fc_b, "fc_b"),
    ]

    nodes = [
        helper.make_node("Conv", ["input", "w1", "b1"], ["c1"], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c1"], ["r1"]),
        helper.make_node("Conv", ["r1", "w2", "b2"], ["c2"], pads=[1, 1, 1, 1]),
        helper.make_node("Add", ["r1", "c2"], ["res"]),
        helper.make_node("Relu", ["res"], ["r2"]),
        helper.make_node("GlobalAveragePool", ["r2"], ["gap"]),
        helper.make_node("Flatten", ["gap"], ["flat"], axis=1),
        helper.make_node("Gemm", ["flat", "fc_w", "fc_b"], ["logits"], transB=1),
    ]

    graph = helper.make_graph(
        nodes,
        "resnet_tiny",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 16, 16])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 10])],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, out_path)


def generate_inputs(inputs_dir: Path) -> None:
    inputs_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    sample = rng.standard_normal((1, 3, 16, 16), dtype=np.float32)
    sample.tofile(inputs_dir / "sample_01.bin")

    # Wrong element count (16 instead of 768) for controlled exit-code-5 validation.
    malformed = np.zeros((1, 16), dtype=np.float32)
    malformed.tofile(inputs_dir / "malformed_shape.bin")


def main() -> None:
    model_path = MODELS_DIR / "resnet_tiny.onnx"
    build_tiny_residual_model(model_path)
    generate_inputs(INPUTS_DIR)
    print(f"Generated model:     {model_path}")
    print(f"Generated input:     {INPUTS_DIR / 'sample_01.bin'}")
    print(f"Generated malformed: {INPUTS_DIR / 'malformed_shape.bin'}")


if __name__ == "__main__":
    main()
