from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor, nn


@triton.jit
def _packed_matmul(
    X: tl.tensor,
    Q: tl.tensor,
    S: tl.tensor,
    Z: tl.tensor,
    G: tl.tensor,
    Y: tl.tensor,
    M: tl.tensor,
    N: tl.constexpr,
    K: tl.constexpr,
    BITS: tl.constexpr,
    SPLIT: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
) -> None:
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    split = tl.program_id(2)
    k = tl.arange(0, BK)
    factor: tl.constexpr = 32 // BITS
    blocks: tl.constexpr = (K + BK * SPLIT - 1) // (BK * SPLIT)
    acc = tl.full((BM, BN), 0, tl.float32)
    for i in range(blocks):
        rk = (split * blocks + i) * BK + k
        a = tl.load(X + rows[:, None] * K + rk[None, :], (rows[:, None] < M) & (rk[None, :] < K), 0)
        group = tl.load(G + rk, rk < K, 0)
        mask = (rk[:, None] < K) & (cols[None, :] < N)
        word = tl.load(Q + (rk[:, None] // factor) * N + cols[None, :], mask, 0)
        q = (word >> ((rk[:, None] % factor) * BITS)) & ((2**BITS) - 1)
        mi = group[:, None] * N + cols[None, :]
        s = tl.load(S + mi, mask, 0).to(tl.float32)
        z = tl.load(Z + mi, mask, 0).to(tl.float32)
        w = (s * (q.to(tl.float32) - z)).to(a.dtype)
        acc = tl.dot(a, w, acc)
    tl.store(
        Y + split * M * N + rows[:, None] * N + cols[None, :],
        acc,
        (rows[:, None] < M) & (cols[None, :] < N),
    )


class PackedFloatZeroLinear(nn.Module):
    def __init__(
        self,
        qweight: Tensor,
        scales: Tensor,
        zeros: Tensor,
        g_idx: Tensor,
        bits: int,
        bias: Tensor | None = None,
    ) -> None:
        super().__init__()
        if bits not in (2, 4) or qweight.dtype != torch.int32 or qweight.ndim != 2:
            raise ValueError("requires 2/4-bit packed int32 weights")
        k, n = qweight.shape[0] * (32 // bits), qweight.shape[1]
        if (
            scales.shape != zeros.shape
            or scales.ndim != 2
            or scales.shape[1] != n
            or g_idx.shape != (k,)
        ):
            raise ValueError("incompatible quantized layer shapes")
        if not (
            scales.is_floating_point() and zeros.is_floating_point() and g_idx.dtype == torch.int32
        ):
            raise ValueError("invalid metadata dtype")
        if not bool(((g_idx >= 0) & (g_idx < scales.shape[0])).all()):
            raise ValueError("group index out of bounds")
        if not bool((torch.isfinite(scales) & (scales > 0)).all() and torch.isfinite(zeros).all()):
            raise ValueError("nonfinite or nonpositive metadata")
        if bias is not None and bias.shape != (n,):
            raise ValueError("invalid bias shape")
        if any(t.device != qweight.device for t in (zeros, scales, g_idx, bias) if t is not None):
            raise ValueError("layer tensors must share a device")
        self.bits, self.in_features, self.out_features = bits, k, n
        self.register_buffer("qweight", qweight.detach().contiguous())
        self.register_buffer("scales", scales.detach().contiguous())
        self.register_buffer("zeros", zeros.detach().contiguous())
        self.register_buffer("g_idx", g_idx.detach().contiguous())
        self.register_buffer("bias", None if bias is None else bias.detach().contiguous())

    def forward(self, x: Tensor) -> Tensor:
        if (
            x.device.type != "cuda"
            or x.device != self.qweight.device
            or x.dtype not in (torch.float16, torch.bfloat16)
            or x.shape[-1] != self.in_features
        ):
            raise ValueError("expected CUDA FP16/BF16 input of matching width")
        a = x.reshape(-1, self.in_features).contiguous()
        m, k = a.shape
        n = self.out_features
        if m == 0:
            return x.new_empty((*x.shape[:-1], n))
        split = 4 if m <= 16 and k >= 1024 else 1
        bm = 16 if m <= 16 else 32
        bn, bk = 64, 32
        y = torch.empty(
            (split, m, n), device=x.device, dtype=torch.float32 if split > 1 else x.dtype
        )
        _packed_matmul.run(
            a,
            self.qweight,
            self.scales,
            self.zeros,
            self.g_idx,
            y,
            m,
            n,
            k,
            self.bits,
            split,
            bm,
            bn,
            bk,
            grid=(triton.cdiv(m, bm), triton.cdiv(n, bn), split),
            warmup=False,
            num_warps=4,
            num_stages=2,
        )
        out = y.sum(0).to(x.dtype) if split > 1 else y[0]
        if self.bias is not None:
            out = out + self.bias.to(x.dtype)
        return out.reshape(*x.shape[:-1], n)


def dense_reference(layer: PackedFloatZeroLinear, dtype: torch.dtype) -> Tensor:
    shifts = torch.arange(0, 32, layer.bits, device=layer.qweight.device)
    q = (
        (layer.qweight.long().unsqueeze(1) >> shifts[None, :, None]) & ((1 << layer.bits) - 1)
    ).flatten(0, 1)
    g = layer.g_idx.long()
    return (layer.scales[g].float() * (q.float() - layer.zeros[g].float())).to(dtype)
