"""E6 check (from the lota_experiments PR): does a trained mu survive export into a native checkpoint?

    python scripts/export_eval.py --src RUN_DIR --out RUN_DIR [--modes fp32,fp16z,intz,intz_s]

mu shifts the zero-point by a fraction of a grid step: z' = z - mu*unit/s. Export modes (all without any mu hook):
    fp32    z' kept in fp32 (= the training-time model, reference)
    fp16z   z' stored as fp16 (formats / kernels with a floating zero-point or bias: HQQ, MLX, llama.cpp K-quant min)
    intz    z' rounded to an integer in [0, 2^b - 1] (standard GPTQ qzeros), scale unchanged
    intz_s  integer z' in {floor, ceil}, and the scale refit by least squares per (row, group) to the merged weights
            (the projection tried in the PR), keeping whichever of floor / ceil reconstructs better
    nomu    mu removed (the plain base), for reference
Reports task accuracy and the relative weight error of each export against the fp32 merged weights.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True, help="train.py run with --save_patch (absolute, or under $MSUFF_ROOT/runs)")
ap.add_argument("--out", required=True)
ap.add_argument("--modes", default="fp32,fp16z,intz,intz_s,nomu")
ap.add_argument("--eval_n", type=int, default=-1)
ap.add_argument("--eval_bs", type=int, default=16)
A = ap.parse_args()

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch  # noqa: E402

if os.environ.get("MSUFF_MEM_FRACTION") and torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(float(os.environ["MSUFF_MEM_FRACTION"]))

from msuff import data as D  # noqa: E402
from msuff import evaluate as E  # noqa: E402
from msuff import model as M  # noqa: E402
from msuff.qlinear import _expand  # noqa: E402


@torch.no_grad()
def export(m, mode, s0, z0, mu):
    """(scale, zero) for one QLinear under an export mode; s0/z0 the base, mu the trained offsets (ref4 units)."""
    if mode == "nomu":
        return s0, z0
    zf = z0 - mu * m.unit / s0                         # exact fractional zero-point
    if mode == "fp32":
        return s0, zf
    if mode == "fp16z":
        return s0, zf.half().float()
    maxq = m.maxq
    if mode == "intz":
        return s0, zf.round().clamp(0, maxq)
    if mode == "intz_s":                               # refit the scale to the merged weights for z in {floor, ceil}
        G, gs = s0.shape[1], m.gs
        q = m.q.float().view(m.out_features, G, gs)
        target = (s0 * (0.0 - zf))[..., None] + s0[..., None] * q     # s0 * (q - zf), per (row, group, col)
        best_s, best_z, best_e = None, None, None
        for z in (zf.floor().clamp(0, maxq), zf.ceil().clamp(0, maxq)):
            d = q - z[..., None]
            s = (target * d).sum(-1) / (d * d).sum(-1).clamp_min(1e-12)
            e = ((s[..., None] * d - target) ** 2).sum(-1)
            if best_e is None:
                best_s, best_z, best_e = s, z, e
            else:
                k = e < best_e
                best_s, best_z, best_e = torch.where(k, s, best_s), torch.where(k, z, best_z), torch.minimum(e, best_e)
        return best_s, best_z
    raise ValueError(mode)


def main():
    from safetensors.torch import load_file
    t0 = time.time()
    src = A.src if os.path.isabs(A.src) else os.path.join(common.RUNS, A.src)
    OUT = os.path.abspath(A.out)
    os.makedirs(OUT, exist_ok=True)
    scfg = common.load_json(os.path.join(src, "config.json"))
    assert scfg["method"] == "mu", scfg["method"]
    mk, task = scfg["model"], scfg["task"]
    common.dump_json(dict(vars(A), src=src, model=mk, task=task, bits=scfg["bits"], gs=scfg["gs"]),
                     os.path.join(OUT, "config.json"))
    tok = M.load_tokenizer(mk)
    model = M.build(mk, scfg["bits"], scfg["gs"], method="mu", unit=scfg.get("unit", "ref4"))
    M.load_trainable_state(model, load_file(os.path.join(src, "patch_best.safetensors")))
    model.generation_config.pad_token_id = tok.pad_token_id
    model.eval()
    qls = M.qlinears(model)
    base = {m.name: (m.scale.clone(), m.zero.clone(), m.mu.detach().float().clone()) for m in qls}
    ref = {m.name: m.merged_weight(torch.float32) for m in qls[:14]}      # weight error on the first two layers
    rows = D.load_split(task, "test")
    if A.eval_n > 0:
        rows = D.subsample(rows, A.eval_n, seed=0)
    res = {}
    for mode in [x.strip() for x in A.modes.split(",") if x.strip()]:
        with torch.no_grad():
            for m in qls:
                s0, z0, mu = base[m.name]
                s, z = export(m, mode, s0, z0, mu)
                m.scale.copy_(s)
                m.zero.copy_(z)
                m.mu.zero_()
                m._cache = None
            werr = []
            for m in qls[:14]:
                w = _expand(m.scale, m.gs) * (m.q.float() - _expand(m.zero, m.gs))
                werr.append(float((w - ref[m.name]).norm() / ref[m.name].norm()))
            frac = sum(float(((m.zero - m.zero.round()).abs() > 1e-6).float().mean()) for m in qls) / len(qls)
        r = E.generate_eval(model, tok, task, rows, A.eval_bs, os.path.join(OUT, f"preds_{mode}.jsonl"), print)
        res[mode] = dict(r, weight_rel_err=sum(werr) / len(werr), frac_nonint_zero=frac)
        common.dump_json(res[mode], os.path.join(OUT, f"eval_{mode}.json"))
        print(f"[{mode}] acc {r['acc']:.4f} extract {r.get('acc_extract', 0):.4f} werr {res[mode]['weight_rel_err']:.2e}",
              flush=True)
    common.dump_json(dict(modes=list(res), wall_s=time.time() - t0), os.path.join(OUT, "summary.json"))
    open(os.path.join(OUT, "DONE"), "w").close()


if __name__ == "__main__":
    main()
