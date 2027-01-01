"""Export a deterministic ResNet-18 (224x224) ONNX benchmark model locally.

Writes to a temporary directory (default: /tmp/ov_bench) so large binaries
are not committed to git. Requires torch and torchvision.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torchvision.models as models


def main() -> None:
    parser = argparse.ArgumentParser(description="Export ResNet-18 ONNX benchmark fixture.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/tmp/ov_bench"),
        help="Output directory (default: /tmp/ov_bench)",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    model = models.resnet18(weights=None).eval()
    dummy = torch.randn(1, 3, 224, 224)

    model_path = args.out_dir / "resnet18_b1.onnx"
    torch.onnx.export(
        model,
        dummy,
        str(model_path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )

    input_path = args.out_dir / "input_b1.bin"
    rng = np.random.default_rng(123)
    rng.standard_normal((1, 3, 224, 224), dtype=np.float32).tofile(input_path)

    print(f"Exported model: {model_path}")
    print(f"Exported input: {input_path}")


if __name__ == "__main__":
    main()
