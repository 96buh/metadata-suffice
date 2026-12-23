"""General-ability cost: perplexity on held-out C4 text (the validation shard, never used for calibration).

    python scripts/c4_ppl.py --out RUN_DIR --model q3-1.7b --bits 2 --qtag g64h_calviggo [--patch runs/<id>/patch_best.safetensors]

bits 16 = the dense bf16 model.  With --patch the trained mu is loaded first (the deployed task model).
Writes RUN_DIR/ppl.json and RUN_DIR/DONE.
"""
import argparse
import gzip
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common  # noqa: E402
from msuff.common import dump_json  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--model", required=True, choices=list(common.MODELS))
ap.add_argument("--bits", type=int, required=True)
ap.add_argument("--gs", type=int, default=64)
ap.add_argument("--qtag", default="")
ap.add_argument("--patch", default=None, help="patch_best.safetensors of a mu run (path relative to MSUFF_ROOT ok)")
ap.add_argument("--n", type=int, default=64)
ap.add_argument("--seqlen", type=int, default=2048)
ap.add_argument("--bs", type=int, default=1)
A = ap.parse_args()

import torch  # noqa: E402

if os.environ.get("MSUFF_MEM_FRACTION") and torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(float(os.environ["MSUFF_MEM_FRACTION"]))

from msuff import model as M  # noqa: E402


def c4_val(tok, n, seqlen, seed=0):
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("allenai/c4", "en/c4-validation.00000-of-00008.json.gz", repo_type="dataset")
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


t0 = time.time()
tok = M.load_tokenizer(A.model)
qdir = common.quant_dir(A.model, A.bits, A.gs) + "_" + A.qtag if (A.qtag and A.bits < 16) else None
model = M.build(A.model, A.bits, A.gs, method="mu" if A.patch else "none", qdir=qdir)
if A.patch:
    from safetensors.torch import load_file
    p = A.patch if os.path.isabs(A.patch) else os.path.join(common.ROOT, A.patch)
    M.load_trainable_state(model, load_file(p))
model.eval()
data = c4_val(tok, A.n, A.seqlen)
nll, cnt = 0.0, 0
with torch.no_grad():
    for i in range(0, A.n, A.bs):
        x = data[i:i + A.bs].cuda()
        logits = model(x).logits[:, :-1].float()
        nll += float(torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1),
                                                       reduction="sum"))
        cnt += x[:, 1:].numel()
res = dict(model=A.model, bits=A.bits, gs=A.gs, qtag=A.qtag, patch=A.patch, n=A.n, seqlen=A.seqlen,
           nll=nll / cnt, ppl=math.exp(nll / cnt), time_s=time.time() - t0)
print(res, flush=True)
os.makedirs(A.out, exist_ok=True)
dump_json(res, os.path.join(A.out, "ppl.json"))
open(os.path.join(A.out, "DONE"), "w").close()
