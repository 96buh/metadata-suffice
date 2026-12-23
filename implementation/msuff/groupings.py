"""Column groupings (g_idx) for dynamic-grouping checkpoints.  spec:
    g64              None everywhere (plain GPTQ, contiguous groups, natural order)
    g64h             contiguous groups, visited in act-order (static groups): the fair baseline for any g_idx run
    hmass:<beta>     sort columns by diag(H), cut into in/gs groups of equal sum h**beta (important columns share
                     small groups); found from the annealing paths (scripts/grouping_paths.py)
    <spec>@<names>   apply only to linears whose name ends with one of the comma-separated names, g64h elsewhere
    gsz:<t=gs,...>   contiguous groups visited in act-order (as g64h) but with a group SIZE per linear type t
                     (q,k,v,o,gate,up,down; default the run's gs), e.g. gsz:down=32,gate=128,up=128.  The number of
                     groups = the metadata (scale, zero, mu) of that linear, so this moves the budget between types;
                     a value "x<m>" instead gives that type round(m * in/gs) near-equal contiguous groups, and the
                     type "all" sets every type (X14 budget ladder: gsz:all=x1.5 = uniform 1.5x metadata);
                     mu = LoRA with a frozen pooling A, so the group count is that linear's rank (X13).
    fn:<theta>       parametric family (X10 search), theta = "k=v,k=v|type:k=v,...|type:off" with
                       gamma  sort key = log h + gamma * log mag   (mag = mean |W| of the column; 0 = sort by h)
                       beta   groups of equal sum h**beta * mag**delta (0 = equal sizes = act-order)
                       delta  see beta
                       smin, smax   group size bounds (default 8 and in)
                       gb     gradient key (X12): >0 = cut the h-sorted columns into gb buckets and sort each bucket by
                              the column's score on the top singular direction of the task gradient dL/dW, so columns
                              whose gradients agree in sign share a group (mu's gradient sum stops cancelling);
                              -1 = sort all columns by that score; 0 (default) = off.  Needs MSUFF_GRAD = a file
                              from scripts/grad_capture.py.
                     a "|type:..." segment overrides the defaults for linears ending in <type>_proj (q,k,v,o,gate,
                     up,down); "type:off" keeps that type contiguous g64h. g64h and hmass:<b> are special cases.
"""
import hashlib
import os

import torch

_GRAD = {}


def grad_score(name):
    """Per-column score on the top right-singular direction of the captured task gradient (sign-fixed)."""
    if "g" not in _GRAD:
        _GRAD["g"] = torch.load(os.environ["MSUFF_GRAD"], map_location="cpu")["grad"]
    G = _GRAD["g"][name].float()
    torch.manual_seed(0)
    _, S, V = torch.svd_lowrank(G, q=6)
    v = V[:, 0] * S[0]
    return v if v.sum() >= 0 else -v


def hmass(h, G, beta, min_size=8):
    order = torch.argsort(h, descending=True)
    m = h[order].double().clamp_min(1e-20) ** beta
    cum = torch.cumsum(m, 0) / m.sum()
    cuts, prev = [], 0
    for k in range(1, G):
        c = int(torch.searchsorted(cum, k / G)) + 1
        c = min(max(c, prev + min_size), len(h) - (G - k) * min_size)
        cuts.append(c)
        prev = c
    g_idx = torch.empty(len(h), dtype=torch.long, device=h.device)
    for gi, idx in enumerate(torch.tensor_split(order, cuts)):
        g_idx[idx] = gi
    return g_idx


def cut(order, mass, G, smin=8, smax=None):
    """Split columns `order` (already sorted) into G consecutive groups of ~equal sum `mass`, sizes in [smin, smax]."""
    n = len(order)
    smax = n if smax is None else max(smax, -(-n // G))
    smin = min(smin, n // G)
    cum = torch.cumsum(mass.double(), 0) / mass.double().sum()
    cuts, prev = [], 0
    for k in range(1, G):
        c = int(torch.searchsorted(cum, k / G)) + 1
        c = min(max(c, prev + smin, n - (G - k) * smax), prev + smax, n - (G - k) * smin)
        cuts.append(c)
        prev = c
    g_idx = torch.empty(n, dtype=torch.long, device=order.device)
    for gi, idx in enumerate(torch.tensor_split(order, cuts)):
        g_idx[idx] = gi
    return g_idx


TYPES = ("q", "k", "v", "o", "gate", "up", "down")


def parse_theta(theta):
    segs = theta.split("|")
    base = dict(gamma=0.0, beta=0.25, delta=0.0, smin=8, smax=0, gb=0)
    out = {}

    def kv(txt, d):
        d = dict(d)
        for item in filter(None, txt.split(",")):
            k, v = item.split("=")
            d[k] = float(v)
        return d
    base = kv(segs[0], base)
    for t in TYPES:
        out[t] = base
    for seg in segs[1:]:
        t, _, rest = seg.partition(":")
        assert t in TYPES, seg
        out[t] = None if rest == "off" else kv(rest, base)
    return out


def fn_gidx(W, h, G, p, name=None):
    if p is None:
        return torch.arange(W.shape[1], device=W.device) // (W.shape[1] // G)
    h = h.float().clamp_min(1e-20)
    mag = W.float().abs().mean(0).clamp_min(1e-20)
    order = torch.argsort(h.log() + p["gamma"] * mag.log(), descending=True)
    gb = int(p.get("gb", 0))
    if gb:
        key = grad_score(name).to(order.device)
        if gb < 0:
            order = torch.argsort(key)
        else:
            order = torch.cat([b[torch.argsort(key[b])] for b in torch.tensor_split(order, gb)])
    mass = h[order] ** p["beta"] * mag[order] ** p["delta"]
    return cut(order, mass, G, int(p["smin"]), int(p["smax"]) or None)


def tag(spec):
    if spec.startswith("gsz:"):
        return "gsz" + "-".join(f"{t}{v}" for t, v in (x.split("=") for x in filter(None, spec[4:].split(","))))\
            .replace(".", "p")
    if spec.startswith("fn:"):
        return "fn" + hashlib.sha1(spec.encode()).hexdigest()[:8]
    return spec.replace(":", "").replace("@", "_at_").replace(",", "-").replace("_proj", "")


def parse_gsz(spec, gs):
    """{type: group size (int) or 'x<m>' group-count multiplier}; 'all' first sets every type."""
    d = {t: gs for t in TYPES}
    for item in filter(None, spec[4:].split(",")):
        t, v = item.split("=")
        v = v if v.startswith("x") else int(v)
        if t == "all":
            d = {k: v for k in TYPES}
        else:
            assert t in TYPES, item
            d[t] = v
    return d


def ltype(name):
    return name.rsplit(".", 1)[-1].replace("_proj", "")


def make(spec, gs):
    if spec == "g64":
        return None
    if spec.startswith("gsz:"):
        d = parse_gsz(spec, gs)

        def gszf(name, W, h):
            g, n = d[ltype(name)], W.shape[1]
            if isinstance(g, str):                     # x<m>: round(m * n/gs) near-equal contiguous groups
                G = max(1, round(float(g[1:]) * n / gs))
                return torch.arange(n, device=W.device) * G // n
            assert n % g == 0, (name, W.shape, g)
            return torch.arange(n, device=W.device) // g
        return gszf
    if spec.startswith("fn:"):
        th = parse_theta(spec[3:])

        def fnp(name, W, h):
            t = name.rsplit(".", 1)[-1].replace("_proj", "")
            return fn_gidx(W, h, W.shape[1] // gs, th[t], name)
        return fnp
    base, _, only = spec.partition("@")
    only = tuple(only.split(",")) if only else None

    def fn(name, W, h):
        n = W.shape[1]
        if base == "g64h" or (only and not name.endswith(only)):
            return torch.arange(n, device=W.device) // gs
        if base.startswith("hmass:"):
            return hmass(h, n // gs, float(base.split(":")[1]))
        raise ValueError(spec)
    return fn
