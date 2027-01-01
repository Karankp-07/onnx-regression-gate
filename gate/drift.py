"""Numerical drift metrics for comparing candidate outputs against a FP32 reference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np


@dataclass(frozen=True)
class DriftResult:
    max_abs_err: float
    cosine_similarity: float
    top1_match: bool
    topk_match: bool


def load_tensor_f32(path: Union[str, Path]) -> np.ndarray:
    """Load a raw little-endian float32 binary tensor file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Tensor file not found: {p}")
    size = p.stat().st_size
    if size == 0 or size % 4 != 0:
        raise ValueError(f"Invalid float32 binary size ({size} bytes): {p}")
    return np.fromfile(p, dtype=np.float32)


def compute_drift(
    reference: np.ndarray,
    candidate: np.ndarray,
    k: int = 1,
) -> DriftResult:
    """Compare reference and candidate float arrays.

    Metrics:
      - max_abs_err: max_i |y_i - y_hat_i|
      - cosine_similarity: (y . y_hat) / (||y||_2 * ||y_hat||_2)
      - top1_match: argmax(y) == argmax(y_hat)
      - topk_match: top-k index sets are identical (order-insensitive)
    """
    ref = np.asarray(reference, dtype=np.float64).ravel()
    cand = np.asarray(candidate, dtype=np.float64).ravel()

    if ref.size == 0 or ref.shape != cand.shape:
        raise ValueError(f"Tensor shape mismatch: ref={ref.shape}, cand={cand.shape}")
    if k < 1 or k > ref.size:
        raise ValueError(f"k must be in [1, {ref.size}], got {k}")

    max_abs_err = float(np.max(np.abs(ref - cand)))

    norm_ref = float(np.linalg.norm(ref))
    norm_cand = float(np.linalg.norm(cand))
    if norm_ref == 0.0 and norm_cand == 0.0:
        cosine_sim = 1.0
    elif norm_ref == 0.0 or norm_cand == 0.0:
        cosine_sim = 0.0
    else:
        cosine_sim = float(np.dot(ref, cand) / (norm_ref * norm_cand))

    top1_match = bool(int(np.argmax(ref)) == int(np.argmax(cand)))
    if k == 1:
        topk_match = top1_match
    else:
        ref_topk = set(np.argpartition(ref, -k)[-k:].tolist())
        cand_topk = set(np.argpartition(cand, -k)[-k:].tolist())
        topk_match = ref_topk == cand_topk

    return DriftResult(
        max_abs_err=max_abs_err,
        cosine_similarity=cosine_sim,
        top1_match=top1_match,
        topk_match=topk_match,
    )
