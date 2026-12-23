"""Load an HF model and swap every decoder linear for a QLinear built from a GPTQ checkpoint (or dense fp)."""
import os

import torch
import torch.nn as nn

from . import common
from .gptq import LINEAR_NAMES, load_qstate
from .qlinear import QLinear


def load_tokenizer(model_key):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(common.MODELS[model_key]["tok"])
    if tok.pad_token is None:
        tok.pad_token = "<|endoftext|>"
    return tok


def load_hf(model_key, device="cpu"):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(common.MODELS[model_key]["hf"], torch_dtype=torch.bfloat16,
                                                attn_implementation="sdpa", low_cpu_mem_usage=True).to(device)


def build(model_key, bits, gs=64, *, method="none", unit="ref4", lora_r=64, lora_alpha=128, lora_dropout=0.05,
          device="cuda", qdir=None, fa_seed=0, mu_tie=1, mu_init="off"):
    """method: none | mu | peqa | mu_peqa | lora | fa_pool | fa_rand.  bits: 2/3/4/8 (GPTQ checkpoint) or 16 (dense bf16).
    fa_pool / fa_rand: LoRA with a frozen rank-G down-projection (group pooling / random), only B trains (msuff/qlinear.py).
    qdir: explicit checkpoint dir (E3m mixed precision; per-linear bits / group size come from its meta)."""
    model = load_hf(model_key, "cpu")
    qs = None
    if bits < 16:
        qd = qdir or common.quant_dir(model_key, bits, gs)
        if not os.path.exists(os.path.join(qd, "qstate.safetensors")):
            raise FileNotFoundError(f"missing quantized checkpoint {qd} (run scripts/quantize.py)")
        qs, meta = load_qstate(qd)
    train_mu = method in ("mu", "mu_peqa")
    train_scale = method in ("peqa", "mu_peqa")
    r = lora_r if method == "lora" else 0
    fa = {"fa_pool": "pool", "fa_rand": "random"}.get(method)
    n = 0
    for li, layer in enumerate(model.model.layers):
        for pn, sub in layer.named_children():
            for cn, lin in list(sub.named_children()):
                if cn not in LINEAR_NAMES:
                    continue
                name = f"model.layers.{li}.{pn}.{cn}"
                kw = dict(bias=lin.bias, unit=unit, train_mu=train_mu, train_scale=train_scale,
                          lora_r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                          lora_fa=fa, fa_seed=fa_seed * 100_003 + n, mu_tie=mu_tie)
                if qs is None:
                    m = QLinear(lin.out_features, lin.in_features, gs, dense=lin.weight.data, **kw)
                else:
                    d = qs[name]
                    m = QLinear(lin.out_features, lin.in_features, d["gs"], q=d["q"], scale=d["scale"],
                                zero=d["zero"], ref4=d["ref4"], g_idx=d.get("g_idx"), **kw)
                    m.bits, m.upgraded = d["bits"], (d["bits"], d["gs"]) != (bits, gs)
                    if "off" in d and m.mu is not None and mu_init == "off" and mu_tie == 1:   # X16: mu-aware GPTQ init
                        m.mu.data.copy_(d["off"].float() / m.unit)
                m.name = name
                m.maxq = (1 << m.bits) - 1 if qs is not None else None
                setattr(sub, cn, m)
                n += 1
    assert n == 7 * len(model.model.layers), n
    del qs
    for p in model.parameters():
        p.requires_grad_(False)
    for m in qlinears(model):
        for p in m.trainable():
            p.requires_grad_(True)
    model.config.use_cache = False
    return model.to(device)


def qlinears(model):
    return [m for m in model.modules() if isinstance(m, QLinear)]


def trainable_state(model):
    return {f"{m.name}.{k}": p.detach().float().cpu().clone()
            for m in qlinears(model) for k, p in (("mu", m.mu), ("gamma", m.gamma),
                                                  ("lora_A", getattr(m, "lora_A", None)),
                                                  ("lora_B", getattr(m, "lora_B", None))) if p is not None}


@torch.no_grad()
def load_trainable_state(model, state):
    for m in qlinears(model):
        m._cache = None
        for k in ("mu", "gamma", "lora_A", "lora_B"):
            p = getattr(m, k, None)
            if p is not None:
                p.copy_(state[f"{m.name}.{k}"].to(p.device, p.dtype))


def patch_stats(model, method, code_flips=0, upgrade_bytes=0):
    """Bytes of a deployable task patch relative to the shared base (fp16 metadata, fp16 LoRA,
    code flips as a sparse diff: 4 bytes per flip = 31-bit flat index + sign)."""
    qls = qlinears(model)
    n_meta = sum(m.mu.numel() if m.mu is not None else 0 for m in qls) + \
        sum(m.gamma.numel() if m.gamma is not None else 0 for m in qls)
    # a frozen A (fa_*) is regenerated from the group layout / seed, so only B is stored
    n_lora = sum((m.lora_A.numel() if m.lora_fa is None else 0) + m.lora_B.numel() for m in qls if m.lora_r > 0)
    n_w = sum(m.out_features * m.in_features for m in qls)
    return dict(meta_params=n_meta, lora_params=n_lora, code_flips=code_flips, upgrade_bytes=upgrade_bytes,
                patch_bytes=2 * (n_meta + n_lora) + 4 * code_flips + upgrade_bytes,
                linear_weights=n_w, native=(method not in ("lora", "fa_rand")))
