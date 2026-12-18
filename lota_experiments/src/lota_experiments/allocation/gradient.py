from __future__ import annotations

import torch
from torch import Tensor

from lota_experiments.allocation.scoring import LayerCandidates


def score_task_layer(
    name: str,
    gradient: Tensor,
    codes: Tensor,
    scales: Tensor,
    groups: Tensor,
    moments: Tensor,
    bits: int,
    *,
    projected: bool,
) -> LayerCandidates:
    if (
        bits not in (2, 3, 4)
        or gradient.shape != codes.shape
        or gradient.ndim != 2
        or scales.ndim != 2
    ):
        raise ValueError("invalid code/gradient/scale shapes")
    n_in, n_out = gradient.shape
    n_groups = scales.shape[0]
    if scales.shape[1] != n_out or groups.shape != (n_in,) or moments.shape != (n_in,):
        raise ValueError("inconsistent group mapping or moments")
    if groups.min().item() < 0 or groups.max().item() >= n_groups:
        raise ValueError("group index outside metadata")
    counts = torch.bincount(groups.long(), minlength=n_groups)
    if not bool((counts == counts[0]).all()) or counts[0].item() == 0:
        raise ValueError("equal nonempty groups required")
    if (
        not bool(torch.isfinite(gradient).all())
        or not bool(torch.isfinite(scales).all())
        or bool((scales <= 0).any())
    ):
        raise ValueError("invalid gradient or scale")
    if not bool(torch.isfinite(moments).all()) or bool((moments < 0).any()):
        raise ValueError("invalid activation moments")
    maxq = (1 << bits) - 1
    if bool(((codes < 0) | (codes > maxq)).any()):
        raise ValueError("codes out of range")
    order = groups.argsort().reshape(n_groups, -1)
    h = moments.float()[order].unsqueeze(-1)
    total = h.sum(dim=1, keepdim=True)
    safe_total = torch.where(total > 0, total, torch.ones_like(total))
    grad = gradient.float()[order]
    if projected:
        grad = grad - (h / safe_total) * grad.sum(dim=1, keepdim=True)
    q = codes[order]

    derivative = scales.float().unsqueeze(1) * grad
    plus = (-derivative).masked_fill(q == maxq, -torch.inf)
    minus = derivative.masked_fill(q == 0, -torch.inf)
    scores, positions = torch.maximum(plus, minus).max(dim=1)
    positive = (plus >= minus).gather(1, positions.unsqueeze(1)).squeeze(1)
    coordinates = order.gather(1, positions) * n_out + torch.arange(n_out, device=gradient.device)
    valid = (scores > 0) & torch.isfinite(scores) & (total.squeeze(1) > 0)

    return LayerCandidates(
        name,
        gradient.numel(),
        0.0,
        0.0,
        coordinates[valid].long().cpu(),
        torch.where(positive[valid], 1, -1).to(torch.int8).cpu(),
        scores[valid].cpu(),
    )
