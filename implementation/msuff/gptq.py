"""GPTQ (Frantar et al. 2023) — asymmetric, per-(output, group) min-max grid, no act-order, static groups.

Same configuration as the LoTA-QAF reproduction (asym, group 64); calibration = 128 random 2048-token
windows of the C4 shard en/c4-train.00001-of-01024 (seed 0). Layers are processed sequentially: the inputs
of layer l+1 are produced by the already-quantised layer l.

Checkpoint = quant/<model>/w<bits>g<gs>/qstate.safetensors with, for every decoder linear `name`:
    name.q      codes (bits<=4: two codes per byte, low nibble = even column; else uint8)   [out, in(/2)]
    name.scale  fp32 [out, G]      name.zero  fp32 [out, G] (integer-valued)
    name.ref4   fp32 [out, G]      (max-min)/15 of the ORIGINAL fp group — the bit-independent mu unit
"""
import gzip
import json
import math
import os
import random
import time

import torch
import torch.nn as nn

LINEAR_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def pack(q, bits):
    if bits <= 4:
        return (q[:, 0::2] | (q[:, 1::2] << 4)).to(torch.uint8)
    return q.to(torch.uint8)


def unpack(p, bits):
    if bits <= 4:
        out = torch.empty(p.shape[0], p.shape[1] * 2, dtype=torch.uint8, device=p.device)
        out[:, 0::2] = p & 0xF
        out[:, 1::2] = p >> 4
        return out
    return p


def minmax_params(w, maxq):
    """w: [out, gs] -> scale, zero [out] (asym min-max grid that always contains 0, GPTQ reference)."""
    xmin = torch.clamp(w.min(1).values, max=0)
    xmax = torch.clamp(w.max(1).values, min=0)
    same = (xmin == 0) & (xmax == 0)
    xmin[same], xmax[same] = -1, 1
    scale = (xmax - xmin) / maxq
    zero = torch.round(-xmin / scale)
    return scale, zero


def gptq_layer(W, H, bits, gs, damp=0.01, blocksize=128):
    """W [out, in] fp32, H [in, in] -> codes uint8 [out, in], scale [out, G], zero [out, G]."""
    W = W.clone().float()
    out_f, in_f = W.shape
    maxq = 2 ** bits - 1
    H = H.clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += damp * torch.mean(torch.diag(H)) * torch.eye(in_f, device=W.device)
    H = torch.linalg.cholesky(H)
    H = torch.cholesky_inverse(H)
    Hinv = torch.linalg.cholesky(H, upper=True)
    Q = torch.zeros(out_f, in_f, dtype=torch.uint8, device=W.device)
    G = in_f // gs
    S = torch.zeros(out_f, G, device=W.device)
    Z = torch.zeros(out_f, G, device=W.device)
    for i1 in range(0, in_f, blocksize):
        i2 = min(i1 + blocksize, in_f)
        W1 = W[:, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if col % gs == 0:
                s, z = minmax_params(W1[:, i:i + gs], maxq)
                S[:, col // gs], Z[:, col // gs] = s, z
            s, z = S[:, col // gs], Z[:, col // gs]
            w = W1[:, i]
            q = torch.clamp(torch.round(w / s) + z, 0, maxq)
            Q[:, col] = q.to(torch.uint8)
            err = (w - s * (q - z)) / Hinv1[i, i]
            W1[:, i:] -= err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return Q, S, Z


def h_order(g_idx, h):
    """GPTQ visiting order for a partition: groups by decreasing sum of diag(H), columns inside by decreasing diag(H)
    (for contiguous groups this is act-order with static groups)."""
    G = int(g_idx.max()) + 1
    gsum = torch.zeros(G, dtype=h.dtype, device=h.device).index_add_(0, g_idx, h)
    key = torch.argsort(torch.argsort(gsum, descending=True))[g_idx].double() * (h.numel() + 1)
    within = torch.argsort(torch.argsort(h, descending=True)).double()
    return torch.argsort(key + within)


def gptq_layer_gidx(W, H, bits, g_idx, damp=0.01):
    """GPTQ for any column partition g_idx [in] (G groups, any sizes): columns visited in h_order, each group's
    (scale, zero) fixed at its first visited column from the error-updated weights, as in gptq_layer."""
    W = W.clone().float()
    out_f, in_f = W.shape
    maxq = 2 ** bits - 1
    G = int(g_idx.max()) + 1
    H = H.clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    perm = h_order(g_idx, torch.diag(H))
    W, H, gp = W[:, perm], H[perm][:, perm], g_idx[perm]
    H += damp * torch.mean(torch.diag(H)) * torch.eye(in_f, device=W.device)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    Q = torch.zeros(out_f, in_f, dtype=torch.uint8, device=W.device)
    S = torch.zeros(out_f, G, device=W.device)
    Z = torch.zeros(out_f, G, device=W.device)
    gl = gp.tolist()
    for i in range(in_f):
        g = gl[i]
        if i == 0 or gl[i - 1] != g:
            s, z = minmax_params(W[:, i:i + int((gp == g).sum())], maxq)   # group's columns are contiguous in h_order
            S[:, g], Z[:, g] = s, z
        s, z = S[:, g], Z[:, g]
        w = W[:, i]
        q = torch.clamp(torch.round(w / s) + z, 0, maxq)
        Q[:, i] = q.to(torch.uint8)
        err = (w - s * (q - z)) / Hinv[i, i]
        W[:, i:] -= err.unsqueeze(1) @ Hinv[i, i:].unsqueeze(0)
    out = torch.empty_like(Q)
    out[:, perm] = Q
    return out, S, Z


def ref4_gidx(W, g_idx):
    G = int(g_idx.max()) + 1
    idx = g_idx[None, :].expand(W.shape[0], -1)
    mx = torch.full((W.shape[0], G), -float("inf"), device=W.device).scatter_reduce(1, idx, W.float(), "amax")
    mn = torch.full((W.shape[0], G), float("inf"), device=W.device).scatter_reduce(1, idx, W.float(), "amin")
    return ((mx - mn) / 15.0).clamp_min(1e-8)


def ref4_unit(W, gs):
    v = W.float().view(W.shape[0], -1, gs)
    return ((v.amax(-1) - v.amin(-1)) / 15.0).clamp_min(1e-8)


def c4_calibration(tok, n=128, seqlen=2048, seed=0):
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("allenai/c4", "en/c4-train.00001-of-01024.json.gz", repo_type="dataset")
    with gzip.open(path, "rt") as f:
        texts = [json.loads(l)["text"] for l in f]
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        ids = tok(texts[rng.randrange(len(texts))], add_special_tokens=False).input_ids
        if len(ids) <= seqlen:
            continue
        s = rng.randrange(len(ids) - seqlen)
        out.append(torch.tensor(ids[s:s + seqlen]))
    return torch.stack(out)


def task_calibration(tok, task, n=128, seqlen=2048, seed=0):
    """X17 task-calibrated GPTQ: n windows of seqlen tokens cut from the task's TRAIN split (prompt + answer, chat
    template, as the model sees them in fine-tuning), examples shuffled (seed) and concatenated; cycles if short."""
    from msuff import data as D
    rows = D.load_split(task, "train")
    rng = random.Random(seed)
    stream = []
    while len(stream) < n * seqlen:
        order = list(range(len(rows)))
        rng.shuffle(order)
        for i in order:
            stream += D.encode_example(tok, task, rows[i])["input_ids"]
            if len(stream) >= n * seqlen:
                break
    return torch.tensor(stream[:n * seqlen]).view(n, seqlen)


def calibration(tok, spec, n=128, seqlen=2048, seed=0):
    """spec: c4 | <task> | mix:<task> (half C4, half task windows)."""
    if spec == "c4":
        return c4_calibration(tok, n, seqlen, seed)
    if spec.startswith("mix:"):
        return torch.cat([c4_calibration(tok, n // 2, seqlen, seed),
                          task_calibration(tok, spec[4:], n - n // 2, seqlen, seed)])
    return task_calibration(tok, spec, n, seqlen, seed)


def _first(o):
    return o[0] if isinstance(o, tuple) else o


@torch.no_grad()
def fit_offsets(W, Wq, H, g_idx, damp=0.01):
    """X16 offset fit: the per-(row, group) constant C that mu can add, chosen to minimise (E - C A) H (E - C A)^T
    with E = W - Wq and A the group one-hot [G, in] (full H, damped as in GPTQ).  Returns C [out, G], err before, after."""
    G = int(g_idx.max()) + 1
    Hd = H + damp * torch.mean(torch.diag(H)) * torch.eye(H.shape[0], device=H.device)
    A = torch.zeros(G, H.shape[0], device=H.device)
    A[g_idx, torch.arange(H.shape[0], device=H.device)] = 1.0
    E = (W - Wq).float()
    AH = A @ Hd                                              # [G, in]
    C = torch.linalg.solve((AH @ A.t()).double(), (AH @ E.t()).double()).t().float()   # [out, G]
    E2 = E - C[:, g_idx]
    return C, float((E @ H * E).sum()), float((E2 @ H * E2).sum())


@torch.no_grad()
def quantize_model(model, calib, bits, gs, dev="cuda", override=None, grouping=None, fit_offset=False):
    """Sequential GPTQ over model.model.layers. Returns {name: dict(q, scale, zero, ref4)} on CPU.

    override: {name: (bits, gs)} for linears quantized differently (E3m mixed precision); the later layers
    are calibrated on the outputs of the already mixed-quantized earlier layers, as in a normal GPTQ run.
    fit_offset (X16, mu-aware): after each linear, fit the mu-reachable per-group offset with the full H, store it
    as "off" (the init of mu) and use Wq + offset as that linear's weight, so later layers are calibrated on it."""
    override = override or {}
    layers = model.model.layers
    model.model.embed_tokens.to(dev)
    model.model.rotary_emb.to(dev)
    layers[0].to(dev)
    cache = {"inps": [], "kw": None}

    class Catcher(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
            self.attention_type = getattr(m, "attention_type", "full_attention")

        def forward(self, x, *a, **kw):
            cache["inps"].append(x)
            cache["kw"] = kw
            raise ValueError

    layers[0] = Catcher(layers[0])
    for i in range(calib.shape[0]):
        try:
            model(calib[i:i + 1].to(dev), use_cache=False)
        except ValueError:
            pass
    layers[0] = layers[0].m
    model.model.embed_tokens.cpu()
    torch.cuda.empty_cache()
    kw = {k: v for k, v in cache["kw"].items() if k not in ("past_key_value", "past_key_values", "use_cache")}
    inps = cache["inps"]
    result = {}
    offlog = []
    t0 = time.time()
    for li, layer in enumerate(layers):
        layer.to(dev)
        mods = {f"model.layers.{li}.{pn}.{cn}": m for pn, sub in layer.named_children()
                for cn, m in sub.named_children() if cn in LINEAR_NAMES}
        H = {n: torch.zeros(m.in_features, m.in_features, device=dev) for n, m in mods.items()}
        cnt = {n: 0 for n in mods}

        def mk(n):
            def hook(m, inp, out):
                x = inp[0].reshape(-1, inp[0].shape[-1]).float()
                t = x.shape[0]
                H[n].mul_(cnt[n] / (cnt[n] + t))
                cnt[n] += t
                x = math.sqrt(2 / cnt[n]) * x
                H[n].add_(x.t() @ x)
            return hook

        hs = [m.register_forward_hook(mk(n)) for n, m in mods.items()]
        for x in inps:
            layer(x, **kw)
        for h in hs:
            h.remove()
        for n, m in mods.items():
            W = m.weight.data.float()
            b, g = override.get(n, (bits, gs))
            gi = grouping(n, W, torch.diag(H[n])) if grouping is not None else None
            if gi is None:
                q, s, z = gptq_layer(W, H[n], b, g)
                result[n] = dict(q=pack(q, b).cpu(), scale=s.cpu(), zero=z.cpu(), ref4=ref4_unit(W, g).cpu())
                m.weight.data = (s.repeat_interleave(g, 1) * (q.float() - z.repeat_interleave(g, 1))).to(m.weight.dtype)
                gi_fit = torch.arange(W.shape[1], device=W.device) // g
            else:
                gi = gi.to(W.device)
                q, s, z = gptq_layer_gidx(W, H[n], b, gi)
                result[n] = dict(q=pack(q, b).cpu(), scale=s.cpu(), zero=z.cpu(), ref4=ref4_gidx(W, gi).cpu(),
                                 g_idx=gi.to(torch.int32).cpu())
                m.weight.data = (s[:, gi] * (q.float() - z[:, gi])).to(m.weight.dtype)
                gi_fit = gi
            if fit_offset:
                C, e0, e1 = fit_offsets(W, m.weight.data.float(), H[n], gi_fit)
                result[n]["off"] = C.cpu()
                m.weight.data = (m.weight.data.float() + C[:, gi_fit]).to(m.weight.dtype)
                offlog.append((n, e0, e1))
        del H
        inps = [_first(layer(x, **kw)) for x in inps]
        layer.cpu()
        torch.cuda.empty_cache()
        msg = ""
        if offlog:
            r = [e1 / max(e0, 1e-20) for _, e0, e1 in offlog[-len(mods):]]
            msg = f", offset fit err ratio mean {sum(r) / len(r):.3f} (min {min(r):.3f})"
        print(f"[gptq] layer {li + 1}/{len(layers)} done ({time.time() - t0:.0f}s){msg}", flush=True)
    return result


def save_qstate(result, bits, gs, out_dir, meta, override=None):
    from safetensors.torch import save_file
    os.makedirs(out_dir, exist_ok=True)
    flat = {}
    for n, d in result.items():
        for k, v in d.items():
            flat[f"{n}.{k}"] = v.contiguous()
    save_file(flat, os.path.join(out_dir, "qstate.safetensors.tmp"))
    os.replace(os.path.join(out_dir, "qstate.safetensors.tmp"), os.path.join(out_dir, "qstate.safetensors"))
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(dict(meta, bits=bits, group_size=gs, n_linear=len(result),
                       override={n: list(v) for n, v in (override or {}).items()}), f, indent=2)


def load_qstate(qdir):
    from safetensors.torch import load_file
    with open(os.path.join(qdir, "meta.json")) as f:
        meta = json.load(f)
    flat = load_file(os.path.join(qdir, "qstate.safetensors"))
    out = {}
    for k, v in flat.items():
        n, f_ = k.rsplit(".", 1)
        out.setdefault(n, {})[f_] = v
    ov = meta.get("override") or {}
    for n in out:
        b, g = ov.get(n, (meta["bits"], meta["group_size"]))
        out[n]["q"] = unpack(out[n]["q"], b)
        out[n]["bits"], out[n]["gs"] = b, g
        if "g_idx" in out[n]:
            out[n]["g_idx"] = out[n]["g_idx"].long()
    return out, meta
