"""Column groupings (g_idx) for dynamic-grouping checkpoints.  spec:
    g64              None everywhere (plain GPTQ, contiguous groups, natural order)
    g64h             contiguous groups, visited in act-order (static groups): the fair baseline for any g_idx run
    hmass:<beta>     sort columns by diag(H), cut into in/gs groups of equal sum h**beta (important columns share
                     small groups); found from the annealing paths (scripts/grouping_paths.py)
    <spec>@<names>   apply only to linears whose name ends with one of the comma-separated names, g64h elsewhere
"""
import torch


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


def tag(spec):
    return spec.replace(":", "").replace("@", "_at_").replace(",", "-").replace("_proj", "")


def make(spec, gs):
    if spec == "g64":
        return None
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
