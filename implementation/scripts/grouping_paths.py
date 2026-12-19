"""Which way do improving grouping moves go?  Annealing is local, so instead of reading its final partition (which is
one of many near-equal optima), log every move it proposes and accepts, starting from the current base (g64), and
ask what the improving moves have in common. A direction that keeps paying off is a candidate grouping rule.

    python scripts/grouping_paths.py --model q3-1.7b --bits 2 --layers 2,13,25 --out results/grouping/paths_w2.json

Objective = diag(H)-weighted RTN error of the layer (the cheap proxy of grouping_headroom.py), same moves
(swap two columns between groups / move one column, min group size 8), started from contiguous g64.
Per move and per moved column c (from group a to group b) we record, BEFORE the move:
    h_pct     percentile of diag(H)[c] in the matrix               (input importance)
    mag_pct   percentile of max_i |W[i, c]|                        (column magnitude)
    ext_src   share of rows in which c is the min or max of group a (does c set a's range?)
    dmag      |log mag_c - median log mag of b| - |... of a|       (< 0: c joins columns of its own magnitude)
    dh        same with log h                                      (< 0: c joins columns of its own importance)
    size_a, size_b
Enrichment = mean over improving accepted moves (weight = -delta) / mean over all proposals: which features the
search prefers, per matrix type. At the end: group size vs group importance / magnitude, and how the best moves
are spread over the matrix. diag(H) for every decoder layer is cached so later runs (and held-out layers) are cheap.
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
ap.add_argument("--iters", type=int, default=20000)
ap.add_argument("--threads", type=int, default=16)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--cache", default="", help="file with diag(H) of every linear (made if missing)")
ap.add_argument("--out", required=True)
ap.add_argument("--synthetic", action="store_true")
A = ap.parse_args()

import torch  # noqa: E402

torch.set_num_threads(A.threads)
MAXQ = 2 ** A.bits - 1
FEATS = ["h_pct", "mag_pct", "ext_src", "dmag", "dh", "size_a", "size_b"]


def minmax(w):
    xmin = torch.clamp(w.min(1).values, max=0)
    xmax = torch.clamp(w.max(1).values, min=0)
    same = (xmin == 0) & (xmax == 0)
    xmin[same], xmax[same] = -1, 1
    s = (xmax - xmin) / MAXQ
    return s, torch.round(-xmin / s)


def cost(W, h, idx):
    w = W[:, idx]
    s, z = minmax(w)
    q = s[:, None] * (torch.clamp(torch.round(w / s[:, None]) + z[:, None], 0, MAXQ) - z[:, None])
    return float((((w - q) ** 2) * h[idx][None, :]).sum())


def pct(x):
    r = torch.empty_like(x)
    r[torch.argsort(x)] = torch.arange(len(x), dtype=x.dtype)
    return r / (len(x) - 1)


def col_feats(W, h, logmag, logh, hp, mp, c, a, b):
    """Features of column c leaving group a (index tensor, contains c) for group b (does not contain c)."""
    w = W[:, a]
    pos = int((a == c).nonzero()[0])
    ext = ((w.argmax(1) == pos) | (w.argmin(1) == pos)).float().mean()
    others = a[a != c]
    dmag = abs(logmag[c] - logmag[b].median()) - abs(logmag[c] - logmag[others].median())
    dh = abs(logh[c] - logh[b].median()) - abs(logh[c] - logh[others].median())
    return [float(hp[c]), float(mp[c]), float(ext), float(dmag), float(dh), len(a), len(b)]


def paths(W, h, iters, seed, min_size=8):
    gen = torch.Generator().manual_seed(seed)
    n = W.shape[1]
    groups = [torch.arange(i, min(i + A.gs, n)) for i in range(0, n, A.gs)]
    mag = W.abs().amax(0)
    logmag, logh = mag.clamp_min(1e-12).log(), h.clamp_min(1e-20).log()
    hp, mp = pct(h), pct(mag)
    cs = [cost(W, h, g) for g in groups]
    total0 = cur = sum(cs)
    T0 = 0.02 * cur / len(groups)
    prop, good = [], []            # features of all proposed moves / improving accepted moves (+ weight -d)
    for t in range(iters):
        T = T0 * (1 - t / iters) + 1e-12
        a, b = torch.randint(len(groups), (2,), generator=gen).tolist()
        if a == b:
            continue
        ga, gb = groups[a], groups[b]
        if torch.rand(1, generator=gen).item() < 0.5 or len(ga) <= min_size:
            i = torch.randint(len(ga), (1,), generator=gen).item()
            j = torch.randint(len(gb), (1,), generator=gen).item()
            na, nb = ga.clone(), gb.clone()
            na[i], nb[j] = gb[j], ga[i]
            moved = [(int(ga[i]), ga, gb[torch.arange(len(gb)) != j]), (int(gb[j]), gb, ga[torch.arange(len(ga)) != i])]
            kind = 0
        else:
            i = torch.randint(len(ga), (1,), generator=gen).item()
            na = torch.cat([ga[:i], ga[i + 1:]])
            nb = torch.cat([gb, ga[i:i + 1]])
            moved = [(int(ga[i]), ga, gb)]
            kind = 1
        ca, cb = cost(W, h, na), cost(W, h, nb)
        d = ca + cb - cs[a] - cs[b]
        f = [col_feats(W, h, logmag, logh, hp, mp, c, src, dst) + [kind] for c, src, dst in moved]
        prop += f
        if d < 0 or torch.rand(1, generator=gen).item() < math.exp(-d / T):
            if d < 0:
                good += [x + [-d / total0] for x in f]
            groups[a], groups[b], cs[a], cs[b] = na, nb, ca, cb
            cur += d
    return groups, total0, cur, torch.tensor(prop), torch.tensor(good)


def summarize(groups, total0, cur, prop, good, W, h):
    w = good[:, -1]
    names = FEATS + ["is_move"]
    enrich = {}
    for k, nm in enumerate(names):
        mp_, mg = float(prop[:, k].mean()), float((good[:, k] * w).sum() / w.sum())
        enrich[nm] = dict(proposed=mp_, improving=mg)
    sizes = torch.tensor([len(g) for g in groups], dtype=torch.float)
    gh = torch.stack([h[g].mean() for g in groups]).log()
    gm = torch.stack([W[:, g].abs().amax(0).mean() for g in groups]).log()
    gspread = torch.stack([W[:, g].abs().amax(0).log().std() for g in groups])

    def corr(x, y):
        x, y = x - x.mean(), y - y.mean()
        return float((x * y).sum() / (x.norm() * y.norm() + 1e-12))
    # who owns the improvement: share of total gain from columns in the top 1% / 10% of h and of magnitude
    gain = {}
    for nm, k in (("h", 0), ("mag", 1)):
        for q in (0.99, 0.9):
            gain[f"{nm}_top{int(round((1 - q) * 100))}"] = float(w[good[:, k] >= q].sum() / w.sum())
    return dict(obj_ratio=cur / total0, n_prop=len(prop), n_good=len(good), enrich=enrich, gain_share=gain,
                end=dict(size_min=int(sizes.min()), size_max=int(sizes.max()), size_cv=float(sizes.std() / sizes.mean()),
                         corr_size_logh=corr(sizes, gh), corr_size_logmag=corr(sizes, gm),
                         mag_spread_in_group=float(gspread.mean()),
                         mag_spread_g64=float(torch.stack([W[:, i:i + A.gs].abs().amax(0).log().std()
                                                           for i in range(0, W.shape[1], A.gs)]).mean())))


def load(layers):
    names = A.linears.split(",")
    if A.synthetic:
        g = torch.Generator().manual_seed(1)
        out = {}
        for k, (o, n) in {"syn.q_proj": (64, 256), "syn.down_proj": (48, 512)}.items():
            W = torch.randn(o, n, generator=g) * torch.linspace(0.2, 3, n)[torch.randperm(n, generator=g)]
            out[k] = (W, torch.rand(n, generator=g) ** 3 + 1e-3)
        return out
    from msuff import gptq as GQ, model as M
    hf = M.load_hf(A.model, "cpu").float()
    if A.cache and os.path.exists(A.cache):
        hd = torch.load(A.cache)
    else:
        tok = M.load_tokenizer(A.model)
        hf.config.use_cache = False
        calib = GQ.c4_calibration(tok, A.nsamples, A.seqlen, seed=0)
        hd, cnt, hooks = {}, {}, []
        for li, L in enumerate(hf.model.layers):
            for pn, sub in L.named_children():
                for cn, m in sub.named_children():
                    if cn in names:
                        key = f"model.layers.{li}.{pn}.{cn}"
                        hd[key], cnt[key] = torch.zeros(m.in_features, dtype=torch.float64), 0

                        def hook(mod, inp, out_, key=key):
                            x = inp[0].reshape(-1, inp[0].shape[-1]).double()
                            hd[key] += (x * x).sum(0)
                            cnt[key] += x.shape[0]
                        hooks.append(m.register_forward_hook(hook))
        t0 = time.time()
        with torch.no_grad():
            for i in range(calib.shape[0]):
                hf.model(calib[i:i + 1], use_cache=False)
                print(f"[calib] {i + 1}/{calib.shape[0]} ({time.time() - t0:.0f}s)", flush=True)
        for hk in hooks:
            hk.remove()
        hd = {k: (2 * v / cnt[k]).float() for k, v in hd.items()}   # same scale as diag of gptq's H
        if A.cache:
            os.makedirs(os.path.dirname(os.path.abspath(A.cache)), exist_ok=True)
            torch.save(hd, A.cache)
    out = {}
    for li in layers:
        for pn, sub in hf.model.layers[li].named_children():
            for cn, m in sub.named_children():
                if cn in names:
                    key = f"model.layers.{li}.{pn}.{cn}"
                    out[key] = (m.weight.data.float().clone(), hd[key])
    return out


def main():
    t0 = time.time()
    targets = load([int(x) for x in A.layers.split(",")])
    res = {}
    for key, (W, h) in targets.items():
        t1 = time.time()
        groups, total0, cur, prop, good = paths(W, h, A.iters, A.seed)
        r = summarize(groups, total0, cur, prop, good, W, h)
        r["time_s"] = time.time() - t1
        res[key] = r
        e = r["enrich"]
        print(f"[{key}] obj {r['obj_ratio']:.3f} good {r['n_good']}/{r['n_prop']}  "
              + " ".join(f"{k} {e[k]['proposed']:.2f}->{e[k]['improving']:.2f}" for k in ("h_pct", "mag_pct", "ext_src", "dmag", "dh"))
              + f"  gain top1%h {r['gain_share']['h_top1']:.2f} top1%mag {r['gain_share']['mag_top1']:.2f}"
              + f"  corr(size,logh) {r['end']['corr_size_logh']:.2f} corr(size,logmag) {r['end']['corr_size_logmag']:.2f}",
              flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True)
    common.dump_json(dict(args=vars(A), per_linear=res, wall_s=time.time() - t0), A.out)


if __name__ == "__main__":
    main()
