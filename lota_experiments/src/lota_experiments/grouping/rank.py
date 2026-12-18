from __future__ import annotations

from functools import lru_cache
from itertools import product

import numpy as np


def repartition(ids: np.ndarray, rank: int) -> np.ndarray:
    if ids.ndim != 1 or len(ids) < 8 * rank or rank < 1:
        raise ValueError("Infeasible rank")
    labels = np.empty(len(ids), dtype=np.int64)
    labels[ids.argsort(kind="stable")] = np.arange(len(ids)) * rank // len(ids)
    return labels


def optimum(cost: np.ndarray, score: np.ndarray) -> float:
    best = {0: 0.0}
    for weight, values in zip(cost, score, strict=True):
        next_best: dict[int, float] = {}
        for used, value in best.items():
            for step in (-1, 0, 1):
                key = int(used + step * weight)
                next_best[key] = max(next_best.get(key, -np.inf), float(value + values[step + 1]))
        best = next_best
    return best[0]


@lru_cache(maxsize=512)
def _choices(weights: tuple[int, ...], total: int) -> np.ndarray:
    candidates = np.array(list(product((-1, 0, 1), repeat=len(weights))))
    return candidates[candidates @ np.array(weights) == total]


def allocate(
    cost: np.ndarray, score: np.ndarray, seed: int = 7301, iterations: int = 30000
) -> np.ndarray:
    if cost.ndim != 1 or not cost.size or cost.dtype.kind not in "iu" or iterations < 0:
        raise ValueError(
            "Expected a nonempty positive integer cost vector and nonnegative iterations"
        )
    if score.shape != (len(cost), 3) or not np.isfinite(score).all() or np.any(cost <= 0):
        raise ValueError("Invalid rank options")
    rng = np.random.default_rng(seed)
    state = np.zeros(len(cost), dtype=int)
    best = state.copy()
    idx = np.arange(len(cost))
    best_score = float(score[:, 1].sum())
    scale = max(float(np.ptp(score, axis=1).max()), 1e-20)
    for cutoff in scale * np.geomspace(1, 1e-8, iterations) * rng.exponential(size=iterations):
        pick = rng.choice(len(cost), min(5, len(cost)), replace=False)
        weights = cost[pick]
        old = state[pick]
        options = _choices(tuple(weights.tolist()), int(weights @ old))
        new = options[rng.integers(len(options))]
        if (score[pick, new + 1] - score[pick, old + 1]).sum() < -cutoff:
            continue
        state[pick] = new
        value = float(score[idx, state + 1].sum())
        if value > best_score:
            best_score = value
            best = state.copy()
    if best @ cost != 0:
        raise ValueError("Budget mismatch")
    return best
