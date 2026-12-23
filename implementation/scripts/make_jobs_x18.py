"""X18: does task-calibrated GPTQ (X17) carry over to GSM8K, and what does it cost in general ability?

  t  GSM8K full training (--eval best, seed 1) on the GSM8K-calibrated act-order base, q25-1.5b / q3-1.7b, 2- and 3-bit.
     Baselines (C4-calibrated g64h, X7/X8): q25-1.5b 15.2 / 41.8, q3-1.7b 25.2 / 55.3.
  p  C4 perplexity (validation shard, 64 x 2048) of the quantized bases: bf16, g64h (C4 calib), ViGGO / mix / GSM8K calib;
     and of the deployed ViGGO models (base + trained mu): g64h (X8/X7) vs ViGGO-calibrated (X17f).

    python scripts/make_jobs_x18.py     (writes queue/x18.jsonl)
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common  # noqa: E402

GS = 64
LR = {("q25-1.5b", 2): "3e-2", ("q25-1.5b", 3): "1e-2", ("q3-1.7b", 2): "1e-1", ("q3-1.7b", 3): "1e-2"}
MODELS = ("q25-1.5b", "q3-1.7b")
jobs, qids = [], set()


def quant(mk, b, cal):
    tag = "g64h_cal" + cal.replace(":", "")
    qid = f"quant_{mk}_w{b}g{GS}_{tag}"
    if os.path.exists(os.path.join(common.ROOT, "quant", mk, f"w{b}g{GS}_{tag}", "qstate.safetensors")):
        return tag, []
    if qid not in qids:
        qids.add(qid)
        jobs.append(dict(id=qid, script="quantize.py", args=["--model", mk, "--bits", str(b), "--gs", str(GS),
                                                             "--grouping", "g64h", "--calib", cal], after=[], needs=[]))
    return tag, [qid]


def ppl(jid, mk, b, qtag, after=(), patch=None):
    a = ["--model", mk, "--bits", str(b), "--gs", str(GS)] + (["--qtag", qtag] if qtag else []) + \
        (["--patch", patch] if patch else [])
    jobs.append(dict(id=jid, script="c4_ppl.py", args=a, after=list(after), needs=[]))


# GSM8K training on the GSM8K-calibrated base
for mk in MODELS:
    for b in (2, 3):
        tag, dep = quant(mk, b, "gsm8k")
        jobs.append(dict(id=f"X18t_{mk}_gsm8k_w{b}g{GS}_{tag}_mu_s1", script="train.py",
                         args=["--model", mk, "--task", "gsm8k", "--bits", str(b), "--gs", str(GS), "--seed", "1",
                               "--method", "mu", "--lr", LR[(mk, b)], "--qtag", tag, "--eval", "best", "--save_patch",
                               "--micro_bs", "4", "--val_bs", "4", "--eval_bs", "16"], after=dep, needs=[]))

# C4 perplexity of the bases
for mk in MODELS:
    ppl(f"X18p_{mk}_bf16", mk, 16, "")
    for b in (2, 3):
        ppl(f"X18p_{mk}_w{b}g{GS}_g64h", mk, b, "g64h")
        tag, dep = quant(mk, b, "gsm8k")
        ppl(f"X18p_{mk}_w{b}g{GS}_{tag}", mk, b, tag, dep)
    for cal in ("viggo", "mix:viggo"):
        tag, dep = quant(mk, 2, cal)
        ppl(f"X18p_{mk}_w2g{GS}_{tag}", mk, 2, tag, dep)

# C4 perplexity of the deployed ViGGO models (base + trained mu)
BASE_RUN = {"q25-1.5b": "X8_q25-1.5b_viggo_w2g64_g64h_mu_s1", "q3-1.7b": "X7_q3-1.7b_viggo_w2g64_g64h_mu_s1"}
for mk in MODELS:
    ppl(f"X18p_{mk}_w2g{GS}_g64h_viggopatch", mk, 2, "g64h", patch=f"runs/{BASE_RUN[mk]}/patch_best.safetensors")
    r = f"X17f_{mk}_viggo_w2g{GS}_g64h_calviggo_mu_s1"
    ppl(f"X18p_{mk}_w2g{GS}_g64h_calviggo_viggopatch", mk, 2, "g64h_calviggo", patch=f"runs/{r}/patch_best.safetensors")

if __name__ == "__main__":
    p = os.path.join(common.ROOT, "queue", "x18.jsonl")
    with open(p, "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(f"{len(jobs)} jobs -> {p}")
