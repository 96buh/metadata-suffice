"""X14: metadata-accuracy curve.  Where should extra metadata (groups = scale, zero, mu = LoRA rank) go?

    python scripts/make_jobs_x14.py [--seed 1] [--models q25-1.5b,q3-1.7b] [--queue x14]

X13 found that at equal metadata no per-type reallocation beats act-order g64h, but giving up_proj 2x groups (+29%
metadata on Qwen2.5-1.5B) cut the step-100 val CE from 0.189 to 0.141.  The fair question is whether that beats spending
the same extra metadata uniformly.  Ladder per model (budget = groups / g64 groups):
    uniform   gsz:all=x<m>  m = 0.5, b_up, b_upd, 2     (near-equal contiguous groups, act-order visit)
    targeted  gsz:up=32 (b_up), gsz:up=32,down=32 (b_upd)
b_up / b_upd = 1 + up's share (+ down's share) of all groups: 1.294 / 1.588 on Qwen2.5-1.5B, 1.25 / 1.5 on Qwen3-1.7B.
Budget 1 = the X13 control (gsz:, = g64h).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common, groupings  # noqa: E402

BUD = {"q25-1.5b": (1.294, 1.588), "q3-1.7b": (1.25, 1.5), "q25-3b": None, "q3-4b": None}


def cands(mk):
    bu, bd = BUD[mk]
    return [f"gsz:all=x{m}" for m in (0.5, bu, bd, 2)] + ["gsz:up=32", "gsz:up=32,down=32"]
LR = {"q25-1.5b": "3e-2", "q3-1.7b": "1e-1", "q25-3b": "3e-2", "q3-4b": "3e-2"}
GS, BITS, TASK, STOP = 64, 2, "viggo", 100

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--models", default="q25-1.5b,q3-1.7b")
ap.add_argument("--only", default="", help="'|'-free list of specs separated by ';' (default: all candidates + refs)")
ap.add_argument("--queue", default="x14")
A = ap.parse_args()


def qtag(v):
    return "" if v == "g64" else groupings.tag(v)


jobs = []
for mk in A.models.split(","):
    have = {d for d in os.listdir(os.path.join(common.ROOT, "quant", mk))} if os.path.isdir(
        os.path.join(common.ROOT, "quant", mk)) else set()
    for v in (A.only.split(";") if A.only else cands(mk)):
        qd = f"w{BITS}g{GS}" + ("_" + qtag(v) if qtag(v) else "")
        qid = f"quant_{mk}_{qd}"
        after = []
        if qd not in have:
            jobs.append(dict(id=qid, script="quantize.py", args=["--model", mk, "--bits", str(BITS), "--gs", str(GS),
                                                                 "--grouping", v] + (["--grad", f"grouping/grad_{mk}_viggo_w2.pt"] if "gb=" in v else []),
                             after=[], needs=[]))
            after = [qid]
        args = ["--model", mk, "--task", TASK, "--bits", BITS, "--gs", GS, "--seed", A.seed, "--method", "mu",
                "--lr", LR[mk], "--stop_at", STOP, "--val_every", 50, "--eval", "none"]
        if qtag(v):
            args += ["--qtag", qtag(v)]
        jobs.append(dict(id=f"X14_{mk}_{TASK}_{qd}_s{A.seed}", script="train.py", args=[str(a) for a in args],
                         after=after, needs=[], spec=v))

if __name__ == "__main__":
    os.makedirs(common.QUEUE, exist_ok=True)
    with open(os.path.join(common.QUEUE, f"{A.queue}.jsonl"), "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(f"{A.queue}: {len(jobs)} jobs")
