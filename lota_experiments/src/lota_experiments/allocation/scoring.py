from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True)
class LayerCandidates:
    name: str
    n_weights: int
    raw_damage: float
    offset_residual: float
    indices: Tensor
    deltas: Tensor
    gains: Tensor


@dataclass(frozen=True)
class LayerSelection:
    name: str
    indices: Tensor
    deltas: Tensor
    gains: Tensor


def score_layer(
    name: str,
    fp: Tensor,
    codes: Tensor,
    scales: Tensor,
    zeros: Tensor,
    groups: Tensor,
    moments: Tensor,
    bits: int,
) -> LayerCandidates:
    if bits not in (2, 3, 4):
        raise ValueError("expected 2/3/4-bit integer codes")
    if fp.shape != codes.shape or fp.ndim != 2 or scales.shape != zeros.shape:
        raise ValueError("inconsistent weight or metadata shapes")
    n_in, n_out = fp.shape
    n_groups = scales.shape[0]
    if scales.shape[1] != n_out or groups.shape != (n_in,) or moments.shape != (n_in,):
        raise ValueError("inconsistent groups, moments, or output channels")
    if groups.min().item() < 0 or groups.max().item() >= n_groups:
        raise ValueError("group index outside metadata")
    counts = torch.bincount(groups.long(), minlength=n_groups)
    if not bool((counts == counts[0]).all()) or counts[0].item() == 0:
        raise ValueError("pilot requires equal nonempty groups")
    if not bool(torch.isfinite(moments).all()) or bool((moments < 0).any()):
        raise ValueError("invalid input second moments")
    if not bool(torch.isfinite(scales).all()) or bool((scales <= 0).any()):
        raise ValueError("invalid scales")
    maxq = (1 << bits) - 1
    if bool(((codes < 0) | (codes > maxq)).any()):
        raise ValueError("codes out of range")
    order = groups.argsort().reshape(n_groups, -1)
    q = codes[order]
    h = moments.float()[order].unsqueeze(-1)
    s = scales.float().unsqueeze(1)
    e = fp.float()[order] - s * (q.float() - zeros.float().unsqueeze(1))
    total_h = h.sum(dim=1, keepdim=True)
    safe_h = torch.where(total_h > 0, total_h, torch.ones_like(total_h))
    residual = e - (h * e).sum(dim=1, keepdim=True) / safe_h
    raw_damage = float((h * e.square()).sum(dtype=torch.float64))
    offset_residual = float((h * residual.square()).sum(dtype=torch.float64))
    quadratic = h * s.square() * (1 - h / safe_h)
    linear = 2 * h * s * residual
    plus = (linear - quadratic).masked_fill(q == maxq, -torch.inf)
    minus = (-linear - quadratic).masked_fill(q == 0, -torch.inf)
    prefer_plus = plus >= minus
    scores, positions = torch.maximum(plus, minus).max(dim=1)
    signs = prefer_plus.gather(1, positions.unsqueeze(1)).squeeze(1)
    inputs = order.gather(1, positions)
    flat = inputs * n_out + torch.arange(n_out, device=fp.device)
    valid = (scores > 0) & torch.isfinite(scores)
    return LayerCandidates(
        name,
        fp.numel(),
        raw_damage,
        offset_residual,
        flat[valid].long().cpu(),
        torch.where(signs[valid], 1, -1).to(torch.int8).cpu(),
        scores[valid].cpu(),
    )


def allocate_quotas(capacities: np.ndarray, weights: np.ndarray, budget: int) -> np.ndarray:
    capacities = np.asarray(capacities, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.float64)
    if capacities.ndim != 1 or capacities.shape != weights.shape or np.any(capacities < 0):
        raise ValueError("invalid capacities")
    if (
        budget < 0
        or budget > capacities.sum()
        or np.any(weights < 0)
        or not np.all(np.isfinite(weights))
    ):
        raise ValueError("invalid budget or weights")
    quotas = np.zeros_like(capacities)
    remaining = budget
    while remaining:
        spare = capacities - quotas
        active = spare > 0
        shares = np.where(active, weights, 0.0)
        if not shares.sum():
            shares = active.astype(np.float64)
        ideal = remaining * shares / shares.sum()
        increments = np.minimum(spare, np.floor(ideal).astype(np.int64))
        quotas += increments
        remaining -= int(increments.sum())
        if remaining:
            eligible = quotas < capacities
            order = np.argsort(-np.where(eligible, ideal - np.floor(ideal), -np.inf), kind="stable")
            n = min(remaining, int(eligible.sum()))
            quotas[order[:n]] += 1
            remaining -= n
    return quotas


def _selection(layer: LayerCandidates, chosen: Tensor) -> LayerSelection:
    return LayerSelection(
        layer.name, layer.indices[chosen], layer.deltas[chosen], layer.gains[chosen]
    )


def select_flips(
    layers: list[LayerCandidates], budget: int, method: str, seed: int = 42
) -> list[LayerSelection]:
    caps = np.array([len(layer.gains) for layer in layers], dtype=np.int64)
    if budget <= 0 or budget > caps.sum():
        raise ValueError("budget exceeds positive candidate pool or is not positive")
    ends = np.cumsum(caps)
    starts = ends - caps
    if method == "marginal":
        chosen = torch.cat([layer.gains for layer in layers]).topk(budget, sorted=False).indices
        chosen = chosen.sort().values.numpy()
        return [
            _selection(layer, torch.from_numpy(chosen[(chosen >= start) & (chosen < end)] - start))
            for layer, start, end in zip(layers, starts, ends, strict=True)
        ]
    if method == "random":
        rng = np.random.default_rng(seed)
        chosen = np.sort(rng.choice(int(caps.sum()), size=budget, replace=False))
        return [
            _selection(layer, torch.from_numpy(chosen[(chosen >= start) & (chosen < end)] - start))
            for layer, start, end in zip(layers, starts, ends, strict=True)
        ]
    if method not in {"uniform", "damage"}:
        raise ValueError(f"unknown allocation: {method}")
    weights = (
        np.ones_like(caps, dtype=np.float64)
        if method == "uniform"
        else np.array([layer.raw_damage for layer in layers], dtype=np.float64)
    )
    quotas = allocate_quotas(caps, weights, budget)
    return [
        _selection(layer, layer.gains.topk(int(quota), sorted=False).indices)
        for layer, quota in zip(layers, quotas, strict=True)
    ]


def recenter_mu(
    mu: Tensor, groups: Tensor, moments: Tensor, indices: Tensor, deltas: Tensor
) -> Tensor:
    n_out = mu.shape[1]
    row, col = indices.long() // n_out, indices.long() % n_out
    group = groups[row].long()
    if (group * n_out + col).unique().numel() != indices.numel():
        raise ValueError("expected at most one flip per group/output")
    total = torch.zeros(mu.shape[0], dtype=moments.dtype, device=moments.device)
    total.index_add_(0, groups.long(), moments)
    if bool((total[group] <= 0).any()):
        raise ValueError("selected group has no positive input moment")
    result = mu.clone()
    result[group, col] -= moments[row] / total[group] * deltas.to(moments.dtype)
    return result
