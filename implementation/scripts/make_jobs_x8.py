"""X8: the hmass grouping rule (found on Qwen3-1.7B, X7) on a second model, Qwen2.5-1.5B-Instruct, unchanged.

    python scripts/make_jobs_x8.py     (writes queue/x8.jsonl)

Same cells as X7 (ViGGO 2-bit, GSM8K 2- and 3-bit), mu, seed 1. Bases: plain g64 (the traditional mu; ViGGO 2-bit is
X6's run), g64h (act-order, static groups) and hmass0.25. lr: 3e-2 at 2 bits (E0b2 for this model), 1e-2 at 3 bits.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common, groupings  # noqa: E402

GS, SEED, MK = 64, 1, "q25-1.5b"
CELLS = [("viggo", 2), ("gsm8k", 2), ("gsm8k", 3)]
VARIANTS = ["g64", "g64h", "hmass:0.25"]


def qid(b, v):
    return f"quant_{MK}_w{b}g{GS}" + ("" if v == "g64" else "_" + groupings.tag(v))


jobs = []
for b in sorted({b for _, b in CELLS}):
    for v in VARIANTS:
        jobs.append(dict(id=qid(b, v), script="quantize.py", args=["--model", MK, "--bits", str(b), "--gs", str(GS),
                                                                   "--grouping", v], after=[], needs=[]))
for v in VARIANTS:
    for task, b in CELLS:
        if v == "g64" and (task, b) == ("viggo", 2):
            continue                                   # X6_q25-1.5b_viggo_w2g64_mu_s1
        args = ["--model", MK, "--task", task, "--bits", b, "--gs", GS, "--seed", SEED, "--method", "mu",
                "--lr", "3e-2" if b == 2 else "1e-2", "--eval", "best", "--save_patch"]
        if v != "g64":
            args += ["--qtag", groupings.tag(v)]
        if task == "gsm8k":
            args += ["--micro_bs", 4, "--val_bs", 4, "--eval_bs", 16]
        tag = "" if v == "g64" else "_" + groupings.tag(v)
        jobs.append(dict(id=f"X8_{MK}_{task}_w{b}g{GS}{tag}_mu_s{SEED}", script="train.py",
                         args=[str(a) for a in args], after=[qid(b, v)], needs=[]))

if __name__ == "__main__":
    os.makedirs(common.QUEUE, exist_ok=True)
    with open(os.path.join(common.QUEUE, "x8.jsonl"), "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(f"x8: {len(jobs)} jobs")
