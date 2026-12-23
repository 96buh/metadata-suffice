"""Task gradient dL/dW of every decoder linear at the quantized model (mu = 0), for the X11 grouping objective.

    python scripts/grad_capture.py --model q25-1.5b --qtag g64h --task viggo --nbatch 32 --out <file.pt>

Why: mu is a per-(row, group) offset, so its gradient is unit[r, g] * sum_{i in g} dL/dW[r, i]. Whether a grouping lets
mu learn depends on whether the columns it pools have gradients that add up or cancel; dL/dW (one per column) lets us
score any grouping without training. Mean over --nbatch train batches of --bs examples (response-token mean loss).
Runs on CPU by default (fp32), so it needs no GPU share. Saves {name: fp16 [out, in]} and the args.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--bits", type=int, default=2)
ap.add_argument("--gs", type=int, default=64)
ap.add_argument("--qtag", default="g64h")
ap.add_argument("--task", default="viggo")
ap.add_argument("--nbatch", type=int, default=32)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--layers", default="", help="comma list of decoder layers to keep (default all)")
ap.add_argument("--threads", type=int, default=16)
ap.add_argument("--device", default="cpu")
ap.add_argument("--out", required=True)
A = ap.parse_args()

import torch  # noqa: E402

from msuff import data as D  # noqa: E402
from msuff import evaluate as E  # noqa: E402
from msuff import model as M  # noqa: E402

torch.set_num_threads(A.threads)
qd = common.quant_dir(A.model, A.bits, A.gs) + ("_" + A.qtag if A.qtag and A.qtag != "g64" else "")
t0 = time.time()
model = M.build(A.model, A.bits, A.gs, method="mu", device=A.device, qdir=qd)
if A.device == "cpu":
    model = model.float()
keep = {int(x) for x in A.layers.split(",")} if A.layers else None
qls = [m for m in M.qlinears(model) if keep is None or int(m.name.split(".")[2]) in keep]
for m in qls:
    m.gw = torch.zeros(m.out_features, m.in_features, device=A.device)
    m.ax, m.bg, m.nt = torch.zeros(m.in_features, device=A.device), torch.zeros(m.out_features, device=A.device), 0
tok = M.load_tokenizer(A.model)
rows = D.load_split(A.task, "train")
g = torch.Generator().manual_seed(A.seed)
idx = torch.randperm(len(rows), generator=g)[:A.nbatch * A.bs].tolist()
exs = [D.encode_example(tok, A.task, rows[i]) for i in idx]
model.train()
for bi in range(A.nbatch):
    b = {k: v.to(A.device) for k, v in D.collate(exs[bi * A.bs:(bi + 1) * A.bs], tok.pad_token_id).items()}
    lg, tg, _ = E.response_logits(model, b)
    torch.nn.functional.cross_entropy(lg, tg).backward()
    model.zero_grad(set_to_none=True)
    if bi % 8 == 0:
        print(f"[grad] batch {bi + 1}/{A.nbatch} ({time.time() - t0:.0f}s)", flush=True)
out = {m.name: (m.gw / A.nbatch).half().cpu() for m in qls}
os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True)
torch.save(dict(grad=out, args=vars(A), qdir=qd), A.out)
print(f"[grad] saved {len(out)} matrices to {A.out} ({time.time() - t0:.0f}s)")
