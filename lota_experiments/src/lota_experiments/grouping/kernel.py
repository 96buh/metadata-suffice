from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _dual_group(
    X: tl.tensor,
    Q: tl.tensor,
    S: tl.tensor,
    Z: tl.tensor,
    G: tl.tensor,
    H: tl.tensor,
    B: tl.tensor,
    Y: tl.tensor,
    M: tl.tensor,
    N: tl.constexpr,
    K: tl.constexpr,
    BITS: tl.constexpr,
    WORD_ADD: tl.constexpr,
) -> None:
    rows = tl.program_id(0) * 16 + tl.arange(0, 16)
    cols = tl.program_id(1) * 64 + tl.arange(0, 64)
    factor: tl.constexpr = 32 // BITS
    mask: tl.constexpr = 2**BITS - 1
    acc = tl.full((16, 64), 0, tl.float32)
    for start in range(0, K, 32):
        k = start + tl.arange(0, 32)
        x = tl.load(X + rows[:, None] * K + k[None, :], (rows[:, None] < M) & (k[None, :] < K), 0)
        group = tl.load(G + k, k < K, 0)
        patch = tl.load(H + k, k < K, 0)
        valid = (k[:, None] < K) & (cols[None, :] < N)
        qw = tl.load(Q + (k[:, None] // factor) * N + cols[None, :], valid, 0)
        q = (qw >> ((k[:, None] % factor) * BITS)) & mask
        zw = tl.load(Z + group[:, None] * (N // factor) + cols[None, :] // factor, valid, 0)
        z = ((zw + WORD_ADD) >> ((cols[None, :] % factor) * BITS)) & mask
        scale = tl.load(S + group[:, None] * N + cols[None, :], valid, 0).to(tl.float32)
        delta = tl.load(B + patch[:, None] * N + cols[None, :], valid, 0).to(tl.float32)
        weight = scale * (q - z).to(tl.float32) + delta
        acc = tl.dot(x, weight.to(x.dtype), acc)
    tl.store(Y + rows[:, None] * N + cols[None, :], acc, (rows[:, None] < M) & (cols[None, :] < N))


def dual_group_linear(
    x: Tensor,
    qweight: Tensor,
    scales: Tensor,
    qzeros: Tensor,
    base_ids: Tensor,
    patch_ids: Tensor,
    offsets: Tensor,
    bits: int,
    *,
    v1: bool,
) -> Tensor:
    if bits not in (2, 4) or qweight.ndim != 2 or x.ndim != 2:
        raise ValueError("Expected 2D inputs and 2-bit or 4-bit GPTQ weights")
    factor = 32 // bits
    m, k = x.shape
    n = qweight.shape[1]
    if not n or n % factor or k != qweight.shape[0] * factor:
        raise ValueError("Invalid packed dimensions")
    if scales.ndim != 2 or offsets.ndim != 2 or scales.shape[1] != n or offsets.shape[1] != n:
        raise ValueError("Inconsistent metadata width")
    if qzeros.shape != (scales.shape[0], n // factor):
        raise ValueError("Invalid packed zeros")
    if any(t.dtype != torch.int32 for t in (qweight, qzeros, base_ids, patch_ids)):
        raise ValueError("Weights, zeros and maps must be int32")
    if scales.dtype != torch.float16 or offsets.dtype != torch.float16:
        raise ValueError("Expected FP16 scales and physical offsets")
    if not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("Expected CUDA FP16 or BF16 activations")
    tensors = (x, qweight, scales, qzeros, base_ids, patch_ids, offsets)
    if any(t.device != x.device or not t.is_contiguous() for t in tensors):
        raise ValueError("All tensors must be contiguous on the same device")
    for ids, metadata in ((base_ids, scales), (patch_ids, offsets)):
        if ids.shape != (k,) or not bool(((ids >= 0) & (ids < metadata.shape[0])).all()):
            raise ValueError("Invalid group map")
    y = x.new_empty((m, n))
    if m:
        word_add = (0x55555555 if bits == 2 else 0x11111111) if v1 else 0
        _dual_group.run(
            *tensors,
            y,
            m,
            n,
            k,
            bits,
            word_add,
            grid=(triton.cdiv(m, 16), triton.cdiv(n, 64)),
            warmup=False,
        )
    return y
