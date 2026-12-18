from __future__ import annotations

import numpy as np

from lota_experiments.grouping.search import _inputs, _totals


def projected_offsets(grad: np.ndarray, h: np.ndarray, ids: np.ndarray) -> np.ndarray:
    sums, mass = _totals(*_inputs(grad, h, ids))
    return -sums / mass[:, None]


def output_diagnostic(
    activations: np.ndarray, ids: np.ndarray, offsets: np.ndarray
) -> tuple[float, float]:
    x = np.asarray(activations, dtype=np.float64)
    if x.ndim != 2 or not x.size or ids.shape != (x.shape[1],):
        raise ValueError("Expected unpadded activations [tokens, inputs] and one ID per input")
    if ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= x.shape[1]:
        raise ValueError("Invalid input groups")
    counts = np.bincount(ids)
    if counts.min() == 0 or offsets.ndim != 2 or len(offsets) != len(counts):
        raise ValueError("Expected one offset vector per nonempty group")
    if not np.isfinite(x).all() or not np.isfinite(offsets).all():
        raise ValueError("Nonfinite activations or offsets")
    h = np.mean(x * x, axis=0)
    h = np.maximum(h, h.mean() * 1e-6 + 1e-20)
    diagonal = np.bincount(ids, weights=h)
    pooled = np.zeros((len(counts), len(x)), dtype=np.float64)
    np.add.at(pooled, ids, x.T)
    gram = pooled @ pooled.T / len(x)
    inner = offsets.astype(np.float64) @ offsets.astype(np.float64).T
    predicted = diagonal @ np.diag(inner)
    actual = np.sum(gram * inner)
    return float(np.sqrt(predicted)), float(np.sqrt(max(float(actual), 0.0)))


def can_fold(base: np.ndarray, patch: np.ndarray) -> bool:
    if base.ndim != 1 or not base.size or base.shape != patch.shape:
        raise ValueError("Expected matching input maps")
    if any(ids.dtype.kind not in "iu" or ids.min() < 0 for ids in (base, patch)):
        raise ValueError("Expected nonnegative integer labels")
    order = np.argsort(base, kind="stable")
    return not bool(np.any((np.diff(base[order]) == 0) & (np.diff(patch[order]) != 0)))
