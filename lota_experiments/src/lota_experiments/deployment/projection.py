from __future__ import annotations

import torch
from torch import Tensor


def unpack_zeros(words: Tensor, bits: int, *, v1: bool = False) -> Tensor:
    if bits not in (2, 4) or words.dtype != torch.int32 or words.ndim != 2:
        raise ValueError("expected 2/4-bit int32 packed zero points")
    shifts = torch.arange(0, 32, bits, device=words.device)
    if v1:
        words = (words.long() + sum(1 << i for i in range(0, 32, bits))).to(torch.int32)
    return ((words.long().unsqueeze(-1) >> shifts) & ((1 << bits) - 1)).flatten(1)


def pack_zeros(zeros: Tensor, bits: int) -> Tensor:
    if bits not in (2, 4) or zeros.ndim != 2 or zeros.shape[1] % (32 // bits):
        raise ValueError("invalid shape or bits")
    if not bool(((zeros >= 0) & (zeros <= (1 << bits) - 1) & (zeros == zeros.round())).all()):
        raise ValueError("zero points must be in-range integers")
    shifts = torch.arange(0, 32, bits, device=zeros.device)
    return (zeros.long().reshape(zeros.shape[0], -1, len(shifts)) << shifts).sum(-1).to(torch.int32)


def code_moments(
    words: Tensor, groups: Tensor, group_count: int, bits: int
) -> tuple[Tensor, Tensor, Tensor]:
    if words.dtype != torch.int32 or words.ndim != 2 or bits not in (2, 4):
        raise ValueError("invalid packed weights")
    shifts = torch.arange(0, 32, bits, device=words.device)
    q = (
        ((words.long().unsqueeze(1) >> shifts[None, :, None]) & ((1 << bits) - 1))
        .flatten(0, 1)
        .float()
    )
    g = groups.long()
    if g.shape != (q.shape[0],) or not bool(((g >= 0) & (g < group_count)).all()):
        raise ValueError("invalid group mapping")
    n = torch.bincount(g, minlength=group_count).float().unsqueeze(1)
    if not bool((n > 0).all()):
        raise ValueError("empty group")
    sums = torch.zeros((group_count, q.shape[1]), device=q.device).index_add_(0, g, q)
    sq = torch.zeros_like(sums).index_add_(0, g, q.square())
    mean = sums / n
    var = (sq / n - mean.square()).clamp_min(0)
    return n, mean, var


def projection_error(
    scale: Tensor,
    zero: Tensor,
    target_scale: Tensor,
    target_zero: Tensor,
    mean: Tensor,
    var: Tensor,
    n: Tensor,
) -> Tensor:
    return n * (
        (scale - target_scale).square() * var
        + (scale * (mean - zero) - target_scale * (mean - target_zero)).square()
    )


def project(
    scale: Tensor, zero: Tensor, mu: Tensor, mean: Tensor, var: Tensor, n: Tensor, bits: int
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if (
        bits not in (2, 4)
        or not bool((torch.isfinite(scale) & (scale > 0)).all())
        or not bool(torch.isfinite(mu).all())
    ):
        raise ValueError("invalid scale, offset or bits")
    s = scale.float()
    target = zero.float() - mu.float()
    best_z = target.round().clamp(0, (1 << bits) - 1)
    best_s = s.clone()
    rounded_error = projection_error(best_s, best_z, s, target, mean, var, n)
    best_error = rounded_error.clone()
    limits = torch.finfo(scale.dtype)
    for z in range(1 << bits):
        d = mean - z
        denom = var + d.square()
        optimum = s * (var + d * (mean - target)) / denom.clamp_min(1e-20)

        candidate = (
            torch.where(denom > 0, optimum, s)
            .clamp(limits.tiny, limits.max)
            .to(scale.dtype)
            .float()
        )
        zeros = torch.full_like(best_z, z)
        error = projection_error(candidate, zeros, s, target, mean, var, n)
        take = error < best_error
        best_s = torch.where(take, candidate, best_s)
        best_z = torch.where(take, zeros, best_z)
        best_error = torch.where(take, error, best_error)
    return best_s.to(scale.dtype), best_z.long(), rounded_error, best_error
