"""Two-plane quantized linear layer.

Code plane      q   : integer codes, uint8 [out, in]                        (frozen; code flips = E3)
Metadata plane  s, z: per-(output, group) scale and zero-point, fp32 [out, G]

    W_base = s * (q - z)                      (GPTQ asym dequantisation; or the dense fp weight for bits=16)
    W      = W_base * (1 + gamma) + unit * mu (gamma, mu broadcast over the 64 inputs of a group)

* mu    : zero-point offset (LoTA's mu / "metadata-only").  Native storage: z' = z - unit*mu / s'
* gamma : multiplicative scale delta (PEQA).                Native storage: s' = s * (1 + gamma)
Both keep the deployed model in the native GPTQ layout (integer codes + fp16 scale / fp16 zero-point).

`unit` fixes the weight-space size of one unit of mu:
    "grid": unit = s            (mu counted in grid steps of *this* bit-width — the LoTA-QAF / reproduction
                                 parametrisation; one Adam step moves a 3-bit weight ~2.1x further than a 4-bit one)
    "ref4": unit = (max-min)/15 of the original fp group (bit-width independent; = one 4-bit step)

Training uses a custom autograd function that never stores the dequantised weight (it is rebuilt in the
backward pass), so a 1.7B model trains in a few GB. In eval mode the weight is materialised once (bf16).
An optional 16-bit LoRA branch (GPTQ+LoRA baseline) is added outside the function.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _expand(t, gs):  # [out, G] -> [out, G*gs]
    return t.repeat_interleave(gs, dim=1)


def build_weight(base, gamma, mu_u, gs, dtype, g_idx=None):
    """base: [out, in] fp32; gamma / mu_u (= unit*mu): [out, G] fp32 or None. g_idx [in]: any column partition
    (dynamic grouping); None = contiguous groups of gs."""
    ex = (lambda t: _expand(t, gs)) if g_idx is None else (lambda t: t[:, g_idx])
    W = base
    if gamma is not None:
        W = W * (1.0 + ex(gamma))
    if mu_u is not None:
        W = W + ex(mu_u)
    return W.to(dtype)


class _QLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, mod, gamma, mu):
        base = mod.base_weight()
        mu_u = mu * mod.unit if mu is not None else None
        W = build_weight(base, gamma, mu_u, mod.gs, x.dtype, mod.g_idx)
        ctx.mod = mod
        ctx.has_gamma, ctx.has_mu = gamma is not None, mu is not None
        ctx.save_for_backward(x, gamma if gamma is not None else torch.empty(0), mu if mu is not None else torch.empty(0))
        return F.linear(x, W, mod.bias)

    @staticmethod
    def backward(ctx, g):
        x, gamma, mu = ctx.saved_tensors
        mod = ctx.mod
        gamma = gamma if ctx.has_gamma else None
        mu = mu if ctx.has_mu else None
        base = mod.base_weight()
        W = build_weight(base, gamma, mu * mod.unit if mu is not None else None, mod.gs, x.dtype, mod.g_idx)
        gx = g @ W if ctx.needs_input_grad[0] else None
        out_f, in_f = W.shape
        G = mod.unit.shape[1]
        g2 = g.reshape(-1, out_f).float()
        x2 = x.reshape(-1, in_f).float()
        ggamma = gmu = None
        if mu is not None and ctx.needs_input_grad[3]:
            if mod.g_idx is None:
                xs = x2.view(-1, G, mod.gs).sum(-1)                     # [T, G] group sums
            else:
                xs = x2.new_zeros(x2.shape[0], G).index_add_(1, mod.g_idx, x2)
            gmu = (g2.t() @ xs) * mod.unit                              # [out, G]
        if getattr(mod, "gw", None) is not None:                        # E3 flip scoring: accumulate dL/dW
            mod.gw.addmm_(g2.t(), x2)
            if getattr(mod, "fd", None) is not None:                    # exact per-token diagonal Fisher
                mod.fd.add_((g2 * g2).t() @ (x2 * x2))                # bf16 store, fp32 product
            else:                                                       # K-FAC diagonal factors
                mod.ax.add_((x2 * x2).sum(0))
                mod.bg.add_((g2 * g2).sum(0))
                mod.nt += x2.shape[0]                                    # tokens, for the K-FAC 1/N
        if gamma is not None and ctx.needs_input_grad[2]:
            gW = g2.t() @ x2                                            # [out, in]
            assert mod.g_idx is None, "gamma with dynamic grouping not implemented"
            ggamma = (gW * base).view(out_f, G, mod.gs).sum(-1)         # dL/dgamma = sum_k gW * W_base
        return gx, None, ggamma, gmu


class QLinear(nn.Module):
    def __init__(self, out_features, in_features, gs, bias=None, *, q=None, scale=None, zero=None,
                 dense=None, ref4=None, unit="ref4", train_mu=False, train_scale=False,
                 lora_r=0, lora_alpha=0, lora_dropout=0.0, lora_fa=None, fa_seed=0, g_idx=None, mu_tie=1):
        """lora_fa: None | "pool" | "random" -- LoRA with a FROZEN down-projection A of rank G = in/gs, only B trains.
        "pool": A = group-pooling matrix (row g = 1/sqrt(gs) on the columns of group g), i.e. mu re-parameterised
        (B A x = per-(row, group) offset times the group sum of x). "random": unit-norm Gaussian rows, same rank.
        mu_tie k > 1: mu has one trainable value per (row, k consecutive groups), shared by those groups (X15: separates
        "finer quantization" from "more trainable mu"; the deployed zero-points still differ per group, so it is native)."""
        super().__init__()
        self.out_features, self.in_features, self.gs = out_features, in_features, gs
        self.register_buffer("g_idx", None if g_idx is None else g_idx.long().contiguous())
        G = in_features // gs if g_idx is None else int(g_idx.max()) + 1
        self.dense = dense is not None
        if self.dense:
            self.register_buffer("w0", dense.to(torch.bfloat16).contiguous())
        else:
            self.register_buffer("q", q.to(torch.uint8).contiguous())
            self.register_buffer("scale", scale.float().contiguous())
            self.register_buffer("zero", zero.float().contiguous())
        if ref4 is None:
            ref4 = self._ref4_from(dense.float()) if self.dense else self.scale
        if unit == "grid" and not self.dense:
            u = self.scale.clone()
        elif unit in ("grid", "ref4"):
            u = ref4.float().clone()
        else:
            raise ValueError(unit)
        self.register_buffer("unit", u.clamp_min(1e-8).contiguous())
        self.bias = None if bias is None else nn.Parameter(bias.detach().to(torch.bfloat16), requires_grad=False)
        self.mu_tie = int(mu_tie)
        self.register_buffer("mu_map", torch.arange(G) // self.mu_tie if self.mu_tie > 1 else None)
        Gm = -(-G // self.mu_tie)
        self.mu = nn.Parameter(torch.zeros(out_features, Gm)) if train_mu else None
        self.gamma = nn.Parameter(torch.zeros(out_features, G)) if train_scale else None
        self.lora_fa = lora_fa
        if lora_fa is not None:
            lora_r = G
        self.lora_r = lora_r
        if lora_fa is not None:
            if lora_fa == "pool":
                A = torch.zeros(G, in_features)
                A[torch.arange(in_features) // gs, torch.arange(in_features)] = 1.0 / math.sqrt(gs)
            elif lora_fa == "random":
                gen = torch.Generator().manual_seed(fa_seed)
                A = torch.randn(G, in_features, generator=gen)
                A = A / A.norm(dim=1, keepdim=True)
            else:
                raise ValueError(lora_fa)
            self.lora_A = nn.Parameter(A, requires_grad=False)
            self.lora_B = nn.Parameter(torch.zeros(out_features, G))
            self.lora_scaling = 1.0
            self.lora_drop = nn.Identity()
        elif lora_r > 0:
            self.lora_A = nn.Parameter(torch.empty(lora_r, in_features))
            self.lora_B = nn.Parameter(torch.zeros(out_features, lora_r))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            self.lora_scaling = lora_alpha / lora_r
            self.lora_drop = nn.Dropout(lora_dropout)
        self._cache = None

    def _ref4_from(self, w):
        G = self.in_features // self.gs
        v = w.view(self.out_features, G, self.gs)
        return ((v.amax(-1) - v.amin(-1)) / 15.0).clamp_min(1e-8)

    # ---- weights
    def base_weight(self):
        if self.dense:
            return self.w0.float()
        if self.g_idx is not None:
            return self.scale[:, self.g_idx] * (self.q.float() - self.zero[:, self.g_idx])
        return _expand(self.scale, self.gs) * (self.q.float() - _expand(self.zero, self.gs))

    def mu_eff(self):
        """[out, G] per-group mu (tied values repeated)."""
        if self.mu is None or self.mu_map is None:
            return self.mu
        return self.mu[:, self.mu_map]

    def merged_weight(self, dtype=torch.bfloat16):
        mu_u = self.mu_eff().detach() * self.unit if self.mu is not None else None
        gamma = self.gamma.detach() if self.gamma is not None else None
        return build_weight(self.base_weight(), gamma, mu_u, self.gs, dtype, self.g_idx)

    def native_metadata(self):
        """(scale', zero') of the deployed native layer: W = s' * (q - z')  (fp16 scale / fp16 zero-point)."""
        assert not self.dense
        s = self.scale * (1.0 + (self.gamma.detach() if self.gamma is not None else 0.0))
        z = self.zero - (self.mu_eff().detach() * self.unit / s if self.mu is not None else 0.0)
        return s, z

    def train(self, mode=True):
        self._cache = None
        return super().train(mode)

    def forward(self, x):
        if self.training and (self.mu is not None or self.gamma is not None):
            y = _QLinearFn.apply(x, self, self.gamma, self.mu_eff())
        elif self.dense and self.mu is None and self.gamma is None and x.dtype == self.w0.dtype:
            y = F.linear(x, self.w0, self.bias)              # dense frozen weight: no second copy
        else:  # frozen weight (eval, or LoRA-only training): materialise once
            if self._cache is None or self._cache.dtype != x.dtype:
                self._cache = self.merged_weight(x.dtype)
            y = F.linear(x, self._cache, self.bias)
        if self.lora_r > 0:
            A, B = self.lora_A.to(x.dtype), self.lora_B.to(x.dtype)
            y = y + (self.lora_drop(x) @ A.t() @ B.t()) * self.lora_scaling
        return y

    def trainable(self):
        if self.lora_fa is not None:
            return [p for p in (self.mu, self.gamma) if p is not None] + [self.lora_B]
        return [p for p in (self.mu, self.gamma) if p is not None] + (
            [self.lora_A, self.lora_B] if self.lora_r > 0 else [])

    def extra_repr(self):
        return (f"in={self.in_features}, out={self.out_features}, gs={self.gs}, dense={self.dense}, "
                f"mu={self.mu is not None}, gamma={self.gamma is not None}, lora_r={self.lora_r}, lora_fa={self.lora_fa}")
