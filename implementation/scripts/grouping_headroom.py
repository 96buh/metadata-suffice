"""Headroom check for dynamic grouping: at the SAME metadata budget, does a smarter column grouping lower the
quantization error of the base, before any training?

    python scripts/grouping_headroom.py --model q3-1.7b --bits 2 --layers 2,13,25 --out results/grouping/w2.json

GPTQ's format allows it: g_idx maps every input column to a group, shared by all output rows; each (row, group) has
its own scale / zero (and mu). So a grouping is a partition of the input columns into G = in/64 groups (same metadata
as uniform g64), of any order and, in the format, any sizes. Schemes, all with G = in/64 groups unless noted:
    g64        contiguous blocks of 64 (the current base)
    g32 / g128 contiguous, 2x / 0.5x the metadata (reference points)
    actorder   columns sorted by diag(H), cut into equal groups (GPTQ act-order with g_idx, known prior art)
    magsort    columns sorted by their max |w| over rows, equal groups (value-based)
    anneal     simulated annealing from the better of actorder/magsort; moves = swap two columns between groups,
               or move one column (sizes become unequal, min 8); objective = diag(H)-weighted RTN error
Metric: relative output error of the layer, tr(E H E^T) / tr(W H W^T), E = W - Wq, with H = E[x x^T] on C4.
Both RTN (min-max per group) and GPTQ (the columns permuted so groups are contiguous, error feedback as usual).
GPTQ's error depends strongly on the order it visits the columns (2-16x at 2 bits for the SAME grouping), so every
grouping is also run as gptq_h: groups visited by decreasing sum of diag(H), columns inside a group by decreasing
diag(H) (for g64 this is GPTQ act-order with static groups, a known option).
Runs on CPU (no GPU share needed): H comes from the fp model on a few C4 windows, for the chosen decoder layers.
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="q3-1.7b")
ap.add_argument("--bits", type=int, default=2)
ap.add_argument("--gs", type=int, default=64)
ap.add_argument("--layers", default="2,13,25")
ap.add_argument("--linears", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
ap.add_argument("--nsamples", type=int, default=16)
ap.add_argument("--seqlen", type=int, default=2048)
ap.add_argument("--anneal_iters", type=int, default=20000)
ap.add_argument("--threads", type=int, default=16)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
ap.add_argument("--synthetic", action="store_true", help="random small matrices instead of the model (code check)")
ap.add_argument("--hmass", default="", help="betas of the hmass rule to add, e.g. 0.25,0.5,1")
ap.add_argument("--no_anneal", action="store_true")
A = ap.parse_args()

import torch  # noqa: E402

torch.set_num_threads(A.threads)
MAXQ = 2 ** A.bits - 1


# ---------------------------------------------------------------- quantizers on a column grouping
def minmax(w):  # w [out, k] -> scale, zero [out]   (same grid as msuff/gptq.py)
    xmin = torch.clamp(w.min(1).values, max=0)
    xmax = torch.clamp(w.max(1).values, min=0)
    same = (xmin == 0) & (xmax == 0)
    xmin[same], xmax[same] = -1, 1
    s = (xmax - xmin) / MAXQ
    return s, torch.round(-xmin / s)


def rtn(W, groups):
    Q = torch.empty_like(W)
    for idx in groups:
        w = W[:, idx]
        s, z = minmax(w)
        Q[:, idx] = s[:, None] * (torch.clamp(torch.round(w / s[:, None]) + z[:, None], 0, MAXQ) - z[:, None])
    return Q


def gptq(W, H, groups, damp=0.01):
    """GPTQ with an arbitrary partition: permute so groups are contiguous, params fixed at each group's start."""
    perm = torch.cat(groups)
    starts, c = {}, 0
    for g in groups:
        starts[c] = len(g)
        c += len(g)
    W = W[:, perm].clone()
    H = H[perm][:, perm].clone()
    n = W.shape[1]
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += damp * torch.mean(torch.diag(H)) * torch.eye(n)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    Q = torch.zeros_like(W)
    s = z = None
    for i in range(n):
        if i in starts:
            s, z = minmax(W[:, i:i + starts[i]])
        w = W[:, i]
        q = s * (torch.clamp(torch.round(w / s) + z, 0, MAXQ) - z)
        Q[:, i] = q
        err = (w - q) / Hinv[i, i]
        W[:, i:] -= err[:, None] * Hinv[i, i:][None, :]
    out = torch.empty_like(Q)
    out[:, perm] = Q
    return out


def h_ordered(groups, h):
    """Same partition, visited in GPTQ by decreasing group importance, columns inside by decreasing diag(H)."""
    gs = [g[torch.argsort(h[g], descending=True)] for g in groups]
    return [gs[i] for i in torch.argsort(torch.stack([h[g].sum() for g in gs]), descending=True)]


def rel_err(W, Q, H):
    E = W - Q
    return float(torch.einsum("oi,ij,oj->", E, H, E) / torch.einsum("oi,ij,oj->", W, H, W))


# ---------------------------------------------------------------- groupings (lists of column index tensors)
def contiguous(n, gs):
    return [torch.arange(i, min(i + gs, n)) for i in range(0, n, gs)]


def hmass(h, G, beta, min_size=8):
    """Rule guessed from the annealing paths: sort columns by diag(H), cut into G groups of equal sum h**beta, so
    important columns share small groups and unimportant ones large groups (beta=0: equal sizes = actorder)."""
    order = torch.argsort(h, descending=True)
    m = h[order].double().clamp_min(1e-20) ** beta
    cum = torch.cumsum(m, 0) / m.sum()
    cuts, prev = [], 0
    for k in range(1, G):
        c = int(torch.searchsorted(cum, k / G)) + 1
        c = min(max(c, prev + min_size), len(h) - (G - k) * min_size)
        cuts.append(c)
        prev = c
    return list(torch.tensor_split(order, cuts))


def sorted_equal(key, G):
    order = torch.argsort(key, descending=True)
    return list(order.chunk(G))


def anneal(W, h, groups, iters, seed, min_size=8):
    """Simulated annealing on the diag(H)-weighted RTN error, sum over groups (local, so a move re-scores 2 groups)."""
    gen = torch.Generator().manual_seed(seed)
    groups = [g.clone() for g in groups]

    def cost(idx):
        w = W[:, idx]
        s, z = minmax(w)
        q = s[:, None] * (torch.clamp(torch.round(w / s[:, None]) + z[:, None], 0, MAXQ) - z[:, None])
        return float((((w - q) ** 2) * h[idx][None, :]).sum())

    cs = [cost(g) for g in groups]
    total0 = cur = sum(cs)
    T0 = 0.02 * cur / len(groups)                  # temperature scale ~ a few % of a group's cost
    acc = 0
    for t in range(iters):
        T = T0 * (1 - t / iters) + 1e-12
        a, b = torch.randint(len(groups), (2,), generator=gen).tolist()
        if a == b:
            continue
        ga, gb = groups[a], groups[b]
        if torch.rand(1, generator=gen).item() < 0.5 or len(ga) <= min_size:   # swap
            i = torch.randint(len(ga), (1,), generator=gen).item()
            j = torch.randint(len(gb), (1,), generator=gen).item()
            na, nb = ga.clone(), gb.clone()
            na[i], nb[j] = gb[j], ga[i]
        else:                                                                  # move one column a -> b
            i = torch.randint(len(ga), (1,), generator=gen).item()
            na = torch.cat([ga[:i], ga[i + 1:]])
            nb = torch.cat([gb, ga[i:i + 1]])
        ca, cb = cost(na), cost(nb)
        d = ca + cb - cs[a] - cs[b]
        if d < 0 or torch.rand(1, generator=gen).item() < math.exp(-d / T):
            groups[a], groups[b], cs[a], cs[b] = na, nb, ca, cb
            cur += d
            acc += 1
    sizes = torch.tensor([len(g) for g in groups])
    return groups, dict(obj_start=total0, obj_end=cur, accepted=acc, size_min=int(sizes.min()),
                        size_max=int(sizes.max()), size_std=float(sizes.float().std()))


# ---------------------------------------------------------------- data: W and H per linear
def load_targets():
    if A.synthetic:
        g = torch.Generator().manual_seed(1)
        out = {}
        for k, (o, n) in {"syn.a": (64, 256), "syn.b": (48, 512)}.items():
            W = torch.randn(o, n, generator=g) * torch.linspace(0.2, 3, n)[torch.randperm(n, generator=g)]
            X = torch.randn(4096, n, generator=g) * torch.rand(n, generator=g) * 2
            out[k] = (W, X.t() @ X / X.shape[0])
        return out
    from msuff import gptq as GQ, model as M
    tok = M.load_tokenizer(A.model)
    hf = M.load_hf(A.model, "cpu").float()
    hf.config.use_cache = False
    calib = GQ.c4_calibration(tok, A.nsamples, A.seqlen, seed=0)
    layers = [int(x) for x in A.layers.split(",")]
    names = A.linears.split(",")
    H, cnt, hooks, Ws = {}, {}, [], {}
    for li in layers:
        L = hf.model.layers[li]
        for pn, sub in L.named_children():
            for cn, m in sub.named_children():
                if cn in names:
                    key = f"model.layers.{li}.{pn}.{cn}"
                    Ws[key] = m.weight.data.float().clone()
                    H[key] = torch.zeros(m.in_features, m.in_features)
                    cnt[key] = 0

                    def hook(mod, inp, out_, key=key):
                        x = inp[0].reshape(-1, inp[0].shape[-1]).float()
                        H[key].mul_(cnt[key] / (cnt[key] + x.shape[0]))
                        cnt[key] += x.shape[0]
                        x = math.sqrt(2 / cnt[key]) * x
                        H[key].add_(x.t() @ x)
                    hooks.append(m.register_forward_hook(hook))
    last = max(layers)
    hf.model.layers = hf.model.layers[:last + 1]        # nothing after the last chosen layer is needed
    t0 = time.time()
    with torch.no_grad():
        for i in range(calib.shape[0]):
            try:
                hf.model(calib[i:i + 1], use_cache=False)
            except Exception as e:  # noqa: BLE001
                raise e
            print(f"[calib] {i + 1}/{calib.shape[0]} ({time.time() - t0:.0f}s)", flush=True)
    for h in hooks:
        h.remove()
    return {k: (Ws[k], H[k]) for k in Ws}


def main():
    t0 = time.time()
    targets = load_targets()
    res = {}
    for key, (W, H) in targets.items():
        n = W.shape[1]
        G = n // A.gs
        h = torch.diag(H)
        cand = {"g64": contiguous(n, A.gs), "g32": contiguous(n, A.gs // 2), "g128": contiguous(n, A.gs * 2),
                "actorder": sorted_equal(h, G),
                "magsort": sorted_equal(W.abs().amax(0), G)}
        for b in [float(x) for x in A.hmass.split(",") if x]:
            cand[f"hmass{b:g}"] = hmass(h, G, b)
        r = {}
        for name, gr in cand.items():
            r[name] = dict(rtn=rel_err(W, rtn(W, gr), H))
        start = min(("actorder", "magsort", "g64"), key=lambda k: r[k]["rtn"])
        if not A.no_anneal:
            t_a = time.time()
            ag, info = anneal(W, h, cand[start], A.anneal_iters, A.seed)
            cand["anneal"] = ag
            r["anneal"] = dict(rtn=rel_err(W, rtn(W, ag), H), start=start, anneal_s=time.time() - t_a, **info)
        for name, gr in cand.items():
            r[name]["gptq"] = rel_err(W, gptq(W, H, gr), H)
            r[name]["gptq_h"] = rel_err(W, gptq(W, H, h_ordered(gr, h)), H)
        res[key] = r
        print(f"[{key}] {W.shape} " + "  ".join(f"{k}: rtn {v['rtn']:.4f} gptq {v['gptq']:.4f} gptq_h {v['gptq_h']:.4f}" for k, v in r.items()),
              flush=True)
    names = list(next(iter(res.values())).keys())
    summ = {m: dict(rtn_vs_g64=sum(res[k][m]["rtn"] / res[k]["g64"]["rtn"] for k in res) / len(res),
                    gptq_vs_g64=sum(res[k][m]["gptq"] / res[k]["g64"]["gptq"] for k in res) / len(res),
                    gptq_h_vs_g64=sum(res[k][m]["gptq_h"] / res[k]["g64"]["gptq"] for k in res) / len(res),
                    gptq_h_vs_g64h=sum(res[k][m]["gptq_h"] / res[k]["g64"]["gptq_h"] for k in res) / len(res))
            for m in names}
    print("[summary] mean error ratio (lower is better); gptq_h/g64h = both visited in the h order:")
    for m, v in summ.items():
        print(f"  {m:9s} rtn {v['rtn_vs_g64']:.3f}   gptq {v['gptq_vs_g64']:.3f}   gptq_h {v['gptq_h_vs_g64']:.3f}"
              f"   gptq_h/g64h {v['gptq_h_vs_g64h']:.3f}")
    os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True)
    common.dump_json(dict(args=vars(A), per_linear=res, summary=summ, wall_s=time.time() - t0), A.out)


if __name__ == "__main__":
    main()
