"""X11: annealing paths in a redesigned space -- start from the strong base, score what mu training needs.

    python scripts/grouping_paths2.py --model q25-1.5b --layers 2,13,25 --grad <grad.pt> --cache <hdiag.pt> --out x.json

The first paths run (grouping_paths.py) started from g64 and scored only the diag(H)-weighted RTN error; the rule it
suggested (hmass) lowers that error on 4 models but loses to act-order g64h after mu training on Qwen2.5. Changes:
  start      contiguous g64 = the g_idx of g64h (what training compares against)
  objective  J = err / err0 - lam * coh / coh0, per matrix, summed over groups (local: a move re-scores 2 groups)
               err = diag(H)-weighted RTN error (as before)
               coh = sum_{r,g} unit[r,g] * |sum_{i in g} dL/dW[r,i]| = |dL/dmu|_1 at mu = 0, i.e. how much a sign-like
                     (Adam) mu step lowers the task loss under this grouping (unit = group range / 15, as ref4)
             lam sweeps 0 (old objective) .. 3; which lam matches the trained ranking is read off X10.
  features   the old ones (h_pct, mag_pct, ext_src, dh, dmag, sizes) plus
               g_pct  percentile of the column's gradient norm
               dgal   cos(g_c, sum of g over dst) - cos(g_c, sum over src without c)  (> 0: joins columns whose
                      task gradient points the same way)
               dpos   |c - median index of dst| - |c - median index of src| over n  (< 0: stays near its neighbours;
                      contiguity matters if adjacent columns, e.g. one attention head, share a gradient pattern)
             and per improving move the split of the gain into its error part and its coherence part.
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
ap.add_argument("--model", required=True)
ap.add_argument("--bits", type=int, default=2)
ap.add_argument("--gs", type=int, default=64)
ap.add_argument("--layers", default="2,13,25")
ap.add_argument("--linears", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
ap.add_argument("--lams", default="0,0.3,1,3")
ap.add_argument("--iters", type=int, default=20000)
ap.add_argument("--threads", type=int, default=16)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--grad", required=True)
ap.add_argument("--cache", required=True)
ap.add_argument("--out", required=True)
A = ap.parse_args()

import torch  # noqa: E402

torch.set_num_threads(A.threads)
MAXQ = 2 ** A.bits - 1
FEATS = ["h_pct", "mag_pct", "g_pct", "ext_src", "dh", "dmag", "dgal", "dpos", "size_a", "size_b", "is_move"]


def minmax(w):
    xmin = torch.clamp(w.min(1).values, max=0)
    xmax = torch.clamp(w.max(1).values, min=0)
    same = (xmin == 0) & (xmax == 0)
    xmin[same], xmax[same] = -1, 1
    s = (xmax - xmin) / MAXQ
    return s, torch.round(-xmin / s)


def gterms(W, h, G, idx):
    """(err, coh) of one group."""
    w = W[:, idx]
    s, z = minmax(w)
    q = s[:, None] * (torch.clamp(torch.round(w / s[:, None]) + z[:, None], 0, MAXQ) - z[:, None])
    err = float((((w - q) ** 2) * h[idx][None, :]).sum())
    unit = ((w.amax(1) - w.amin(1)) / 15.0).clamp_min(1e-8)
    coh = float((unit * G[:, idx].sum(1).abs()).sum())
    return err, coh


def pct(x):
    r = torch.empty_like(x)
    r[torch.argsort(x)] = torch.arange(len(x), dtype=x.dtype)
    return r / (len(x) - 1)


def cos(a, b):
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-20))


def feats(W, G, logmag, logh, hp, mp, gp, n, c, a, b):
    w = W[:, a]
    pos = int((a == c).nonzero()[0])
    ext = ((w.argmax(1) == pos) | (w.argmin(1) == pos)).float().mean()
    others = a[a != c]
    dh = abs(logh[c] - logh[b].median()) - abs(logh[c] - logh[others].median())
    dmag = abs(logmag[c] - logmag[b].median()) - abs(logmag[c] - logmag[others].median())
    gc = G[:, c]
    dgal = cos(gc, G[:, b].sum(1)) - cos(gc, G[:, others].sum(1))
    dpos = (abs(c - float(b.float().median())) - abs(c - float(others.float().median()))) / n
    return [float(hp[c]), float(mp[c]), float(gp[c]), float(ext), float(dh), float(dmag), dgal, dpos, len(a), len(b)]


def paths(W, h, G, lam, iters, seed, min_size=8):
    gen = torch.Generator().manual_seed(seed)
    n = W.shape[1]
    groups = [torch.arange(i, min(i + A.gs, n)) for i in range(0, n, A.gs)]
    mag = W.abs().amax(0)
    logmag, logh = mag.clamp_min(1e-12).log(), h.clamp_min(1e-20).log()
    hp, mp, gp = pct(h), pct(mag), pct(G.norm(dim=0))
    t = [gterms(W, h, G, g) for g in groups]
    es, cs = [x[0] for x in t], [x[1] for x in t]
    E0, C0 = sum(es), sum(cs)

    def J(e, c):
        return e / E0 - lam * c / C0
    cur_e, cur_c = E0, C0
    T0 = 0.02 / len(groups) * (1 + lam)
    prop, good = [], []
    for it in range(iters):
        T = T0 * (1 - it / iters) + 1e-12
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
        (ea, ca), (eb, cb) = gterms(W, h, G, na), gterms(W, h, G, nb)
        de, dc = ea + eb - es[a] - es[b], ca + cb - cs[a] - cs[b]
        d = J(de, dc)
        f = [feats(W, G, logmag, logh, hp, mp, gp, n, c, src, dst) + [kind] for c, src, dst in moved]
        prop += f
        if d < 0 or torch.rand(1, generator=gen).item() < math.exp(-d / T):
            if d < 0:
                good += [x + [-d, -de / E0, dc / C0] for x in f]
            groups[a], groups[b], es[a], es[b], cs[a], cs[b] = na, nb, ea, eb, ca, cb
            cur_e, cur_c = cur_e + de, cur_c + dc
    return groups, cur_e / E0, cur_c / C0, torch.tensor(prop), torch.tensor(good)


def corr(x, y):
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / (x.norm() * y.norm() + 1e-12))


def summarize(groups, er, cr, prop, good, W, h, G):
    r = dict(err_ratio=er, coh_ratio=cr, n_prop=len(prop), n_good=len(good))
    if len(good):
        w = good[:, len(FEATS)]
        r["enrich"] = {nm: dict(proposed=float(prop[:, k].mean()), improving=float((good[:, k] * w).sum() / w.sum()))
                       for k, nm in enumerate(FEATS)}
        r["gain_from_err"] = float(good[:, len(FEATS) + 1].sum() / w.sum())
    sizes = torch.tensor([len(g) for g in groups], dtype=torch.float)
    gh = torch.stack([h[g].mean() for g in groups]).log()
    gg = torch.stack([G[:, g].norm(dim=0).mean() for g in groups]).log()
    n = W.shape[1]
    spread = torch.tensor([float(g.float().std()) for g in groups]).mean() / (A.gs / math.sqrt(12))
    r["end"] = dict(size_min=int(sizes.min()), size_max=int(sizes.max()), size_cv=float(sizes.std() / sizes.mean()),
                    corr_size_logh=corr(sizes, gh), corr_size_loggrad=corr(sizes, gg),
                    index_spread_vs_contig=float(spread), n=n)
    return r


def load(layers, names):
    from msuff import model as M
    hf = M.load_hf(A.model, "cpu")
    hd = torch.load(A.cache)
    grad = torch.load(A.grad)["grad"]
    out = {}
    for li in layers:
        for pn, sub in hf.model.layers[li].named_children():
            for cn, m in sub.named_children():
                if cn in names:
                    key = f"model.layers.{li}.{pn}.{cn}"
                    out[key] = (m.weight.data.float().clone(), hd[key].float(), grad[key].float())
    return out


def main():
    t0 = time.time()
    targets = load([int(x) for x in A.layers.split(",")], set(A.linears.split(",")))
    res = {}
    for lam in [float(x) for x in A.lams.split(",")]:
        for key, (W, h, G) in targets.items():
            t1 = time.time()
            groups, er, cr, prop, good = paths(W, h, G, lam, A.iters, A.seed)
            r = summarize(groups, er, cr, prop, good, W, h, G)
            r["time_s"] = time.time() - t1
            res[f"{lam:g}|{key}"] = r
            e = r.get("enrich", {})
            print(f"[lam {lam:g} {key}] err {er:.3f} coh {cr:.3f} good {r['n_good']}  "
                  + " ".join(f"{k} {e[k]['proposed']:.2f}->{e[k]['improving']:.2f}" for k in ("h_pct", "g_pct", "dh", "dgal", "dpos") if k in e)
                  + f"  gain_err {r.get('gain_from_err', float('nan')):.2f} corr(size,logh) {r['end']['corr_size_logh']:.2f}"
                  + f" spread {r['end']['index_spread_vs_contig']:.2f}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True)
    with open(A.out, "w") as f:
        json.dump(dict(args=vars(A), per_linear=res, wall_s=time.time() - t0), f)


if __name__ == "__main__":
    main()
