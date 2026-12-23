"""Score quantized checkpoints (any grouping) by the two things a mu grouping has to serve, without training:

    python scripts/score_groupings.py --model q25-1.5b --grad <grad.pt> --hd <hdiag.pt> --qtags g64,g64h,fn... --out x.json

    err   sum_i h_i * ||W[:, i] - Wq[:, i]||^2     diag(H)-weighted error of the ACTUAL GPTQ weight (lower = better base)
    gL1   sum_{r,g} |unit[r,g] * sum_{i in g} dL/dW[r,i]|   = |dL/dmu|_1 at mu = 0: the first-step loss drop of a
          sign-like (Adam) update, i.e. how much mu can learn right away under this grouping (higher = better)
    gL2   same with squares (an SGD step)
    gsum  sum_{r,i} |unit[r,g(i)] * dL/dW[r,i]|  (the most gL1 could be: no cancellation inside groups); gL1/gsum = coherence
Per linear, per checkpoint. dL/dW comes from scripts/grad_capture.py (task gradient at the g64h model).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--bits", type=int, default=2)
ap.add_argument("--gs", type=int, default=64)
ap.add_argument("--grad", required=True)
ap.add_argument("--hd", required=True)
ap.add_argument("--qtags", required=True, help="comma list of quant dir suffixes; g64 = plain")
ap.add_argument("--threads", type=int, default=16)
ap.add_argument("--out", required=True)
A = ap.parse_args()

import torch  # noqa: E402

from msuff import gptq as GQ  # noqa: E402
from msuff import model as M  # noqa: E402

torch.set_num_threads(A.threads)
grad = torch.load(A.grad)["grad"]
hd = torch.load(A.hd)
hf = M.load_hf(A.model, "cpu")
W0 = {n: mod.weight.data for n, mod in hf.named_modules() if n in grad}
res = {}
for t in A.qtags.split(","):
    qd = common.quant_dir(A.model, A.bits, A.gs) + ("" if t == "g64" else "_" + t)
    qs, _ = GQ.load_qstate(qd)
    res[t] = {}
    for n, G in grad.items():
        d = qs[n]
        gi = d.get("g_idx")
        if gi is None:
            gi = torch.arange(d["q"].shape[1]) // d["gs"]
        Wq = d["scale"][:, gi] * (d["q"].float() - d["zero"][:, gi])
        W = W0[n].float()
        h = hd[n].float()
        err = float((((W - Wq) ** 2).sum(0) * h).sum())
        unit = d.get("ref4", d["scale"]).float()
        Gf = G.float()
        S = Gf.new_zeros(Gf.shape[0], unit.shape[1]).index_add_(1, gi, Gf) * unit
        gsum = float((Gf.abs() * unit[:, gi]).sum())
        res[t][n] = dict(err=err, gL1=float(S.abs().sum()), gL2=float((S ** 2).sum()), gsum=gsum)
    print(t, "err %.4g gL1 %.4g coh %.3f" % (sum(v["err"] for v in res[t].values()), sum(v["gL1"] for v in res[t].values()),
                                          sum(v["gL1"] for v in res[t].values()) / sum(v["gsum"] for v in res[t].values())),
          flush=True)
    del qs
with open(A.out, "w") as f:
    json.dump(dict(args=vars(A), per_ckpt=res), f)
