from __future__ import annotations

import numpy as np


def _totals(grad: np.ndarray, h: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mass = np.bincount(labels, weights=h)
    sums = np.zeros((len(mass), grad.shape[1]), dtype=np.float64)
    np.add.at(sums, labels, grad)
    return sums, mass


def _score(sums: np.ndarray, mass: np.ndarray) -> float:
    return float(np.einsum("ij,ij->i", sums, sums) @ (1 / mass))


def _lloyd(grad: np.ndarray, h: np.ndarray, original: np.ndarray, minimum: int) -> np.ndarray:
    labels = original
    sums, mass = _totals(grad, h, labels)
    score = _score(sums, mass)
    rows = np.arange(len(h))
    for _ in range(10):
        centers = sums / mass[:, None]
        costs = grad @ centers.T
        costs *= -2
        costs += h[:, None] * np.einsum("ij,ij->i", centers, centers)
        candidate = costs.argmin(axis=1)
        counts = np.bincount(candidate, minlength=len(mass))
        if np.any(counts < minimum):
            penalty = costs[rows, labels] - costs[rows, candidate]
            for group in range(len(mass)):
                members = np.flatnonzero(labels == group)
                keep = members[np.argsort(penalty[members], kind="stable")[:minimum]]
                candidate[keep] = group
        if np.array_equal(candidate, labels):
            break
        sums, mass = _totals(grad, h, candidate)
        next_score = _score(sums, mass)
        if next_score <= score:
            break
        score, labels = next_score, candidate
    return labels


def _anneal(
    grad: np.ndarray,
    h: np.ndarray,
    original: np.ndarray,
    minimum: int,
    rng: np.random.Generator,
    iterations: int,
) -> np.ndarray:
    labels = original.copy()
    counts = np.bincount(labels)
    sums, mass = _totals(grad, h, labels)
    energy = np.einsum("ij,ij->i", sums, sums) / mass
    score = best_score = float(energy.sum())
    best = original
    if len(mass) == 1 or iterations == 0:
        return best
    scale = float(np.einsum("ij,ij->i", grad, grad) @ (1 / h)) / (len(h) ** 2 / len(mass))
    if scale == 0:
        return best
    pairs = rng.integers(len(labels), size=(iterations, 2))
    swaps = rng.integers(2, size=iterations)
    cutoffs = scale * np.geomspace(1.0, 0.001, iterations) * rng.exponential(size=iterations)
    for (i, j), swap, cutoff in zip(pairs, swaps, cutoffs, strict=True):
        a, b = labels[i], labels[j]
        if a == b or (not swap and counts[a] <= minimum):
            continue
        delta = grad[i] - grad[j] if swap else grad[i]
        weight = h[i] - h[j] if swap else h[i]
        ma, mb = mass[a] - weight, mass[b] + weight
        if ma <= 0 or mb <= 0:
            continue
        sa, sb = sums[a] - delta, sums[b] + delta
        ea, eb = (sa @ sa) / ma, (sb @ sb) / mb
        gain = ea + eb - energy[a] - energy[b]
        if gain < -cutoff:
            continue
        sums[a], sums[b] = sa, sb
        mass[a], mass[b] = ma, mb
        energy[a], energy[b] = ea, eb
        labels[i] = b
        if swap:
            labels[j] = a
        else:
            counts[a] -= 1
            counts[b] += 1
        score += gain
        if score > best_score:
            best_score, best = score, labels.copy()
    if _score(*_totals(grad, h, best)) > _score(*_totals(grad, h, original)):
        return best
    return original


def _inputs(
    grad: np.ndarray, h: np.ndarray, original: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    g = np.asarray(grad, dtype=np.float64)
    weights = np.asarray(h, dtype=np.float64)
    labels = np.asarray(original)
    if g.ndim != 2 or not g.size or weights.shape != (len(g),) or labels.shape != weights.shape:
        raise ValueError("Expected grad[n,m], h[n] and original[n]")
    if not np.isfinite(g).all() or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Expected finite gradients and strictly positive finite h")
    if labels.dtype.kind not in "iu" or labels.min() < 0 or labels.max() >= len(labels):
        raise ValueError("Expected integer group IDs in [0,n)")
    labels = labels.astype(np.int64, copy=True)
    if np.bincount(labels).min() == 0:
        raise ValueError("Group IDs must be contiguous and nonempty")
    return g, weights, labels


def projection_energy(grad: np.ndarray, h: np.ndarray, labels: np.ndarray) -> float:
    return _score(*_totals(*_inputs(grad, h, labels)))


def search(
    grad: np.ndarray, h: np.ndarray, original: np.ndarray, seed: int, iterations: int = 20000
) -> dict[str, np.ndarray]:
    g, weights, labels = _inputs(grad, h, original)
    minimum = min(8, int(np.bincount(labels).min()))
    if iterations < 0:
        raise ValueError("Expected nonnegative iterations, iterations nonnegative")
    rng = np.random.default_rng(seed)
    return {
        "original": labels,
        "random": rng.permutation(labels),
        "kmeans": _lloyd(g, weights, labels, minimum).copy(),
        "anneal": _anneal(g, weights, labels, minimum, rng, iterations).copy(),
    }


def direction_groups(
    grad: np.ndarray, h: np.ndarray, group_size: int, seed: int = 7301
) -> np.ndarray:
    if group_size < 1 or grad.ndim != 2 or not grad.size or len(grad) % group_size:
        raise ValueError("Expected a nonempty gradient divisible into equal groups")
    if (
        h.shape != (len(grad),)
        or not np.isfinite(grad).all()
        or not np.isfinite(h).all()
        or (h <= 0).any()
    ):
        raise ValueError("Expected finite gradients and positive moments")
    root = np.sqrt(h)
    matrix = grad.astype(np.float32) / root[:, None]
    v = np.random.default_rng(seed).normal(size=grad.shape[1]).astype(np.float32)
    for _ in range(32):
        v = matrix.T @ (matrix @ v)
        v /= max(float(np.linalg.norm(v)), 1e-30)
    values = -(matrix @ v) / root
    order = np.argsort(values, kind="stable")
    labels = np.empty(len(values), dtype=np.int64)
    labels[order] = np.arange(len(values)) // group_size
    return labels
