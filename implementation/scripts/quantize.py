"""GPTQ-quantize a model:  python scripts/quantize.py --model q3-1.7b --bits 4 [--gs 64]"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=list(common.MODELS))
ap.add_argument("--bits", type=int, required=True)
ap.add_argument("--gs", type=int, default=64)
ap.add_argument("--nsamples", type=int, default=128)
ap.add_argument("--seqlen", type=int, default=2048)
ap.add_argument("--grouping", default="g64", help="g64 (plain GPTQ) | g64h (act-order, static groups) | "
                "hmass:<beta> (sort by diag(H), equal sum h**beta per group), optional @<linear,...> to apply only there")
ap.add_argument("--out", default=None, help="job run dir (DONE marker); the checkpoint goes to quant/")
A = ap.parse_args()

import torch  # noqa: E402

if os.environ.get("MSUFF_MEM_FRACTION") and torch.cuda.is_available():  # shared lab cards: cap our share of the GPU
    torch.cuda.set_per_process_memory_fraction(float(os.environ["MSUFF_MEM_FRACTION"]))

from msuff import gptq, model as M  # noqa: E402

from msuff import groupings  # noqa: E402

qd = common.quant_dir(A.model, A.bits, A.gs) + ("" if A.grouping == "g64" else "_" + groupings.tag(A.grouping))
if not os.path.exists(os.path.join(qd, "qstate.safetensors")):
    t0 = time.time()
    torch.manual_seed(0)
    tok = M.load_tokenizer(A.model)
    model = M.load_hf(A.model, "cpu")
    model.config.use_cache = False
    calib = gptq.c4_calibration(tok, A.nsamples, A.seqlen, seed=0)
    res = gptq.quantize_model(model, calib, A.bits, A.gs, grouping=groupings.make(A.grouping, A.gs))
    gptq.save_qstate(res, A.bits, A.gs, qd, dict(model=A.model, hf=common.MODELS[A.model]["hf"], sym=False,
                                                 calib="c4 en/c4-train.00001-of-01024", nsamples=A.nsamples,
                                                 seqlen=A.seqlen, grouping=A.grouping, time_s=time.time() - t0))
    print(f"[quantize] {A.model} w{A.bits}g{A.gs} -> {qd} ({time.time() - t0:.0f}s)", flush=True)
else:
    print(f"[quantize] exists: {qd}")
if A.out:
    os.makedirs(A.out, exist_ok=True)
    open(os.path.join(A.out, "DONE"), "w").close()
