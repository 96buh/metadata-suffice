"""X13: move the metadata budget between linear types (msuff/groupings.py "gsz:"), short-train proxy.

    python scripts/make_jobs_x13.py [--seed 1] [--models q25-1.5b,q3-1.7b] [--only spec;spec] [--queue x13]

Why: no column regrouping beats act-order g64h on 3 of 4 models (X6-X12), so keep its contiguous act-order groups and
change the other free choice: how many groups each linear gets.  A linear's group count is its metadata (scale, zero,
mu) and, with mu = LoRA(A = frozen pooling), its rank.  Probe: one type at a time to group size 32 (2x its groups) or
128 (half), others 64; the step-100 val CE change per group moved is that type's marginal value.  Reference: the X10
g64h runs (same quantization as gsz with every type at 64).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common, groupings  # noqa: E402

CANDS = [f"gsz:{t}={g}" for t in ("q", "k", "v", "o", "gate", "up", "down") for g in (32, 128)]
LR = {"q25-1.5b": "3e-2", "q3-1.7b": "1e-1", "q25-3b": "3e-2", "q3-4b": "3e-2"}
GS, BITS, TASK, STOP = 64, 2, "viggo", 100

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--models", default="q25-1.5b,q3-1.7b")
ap.add_argument("--only", default="", help="'|'-free list of specs separated by ';' (default: all candidates + refs)")
ap.add_argument("--queue", default="x13")
A = ap.parse_args()
specs = A.only.split(";") if A.only else CANDS


def qtag(v):
    return "" if v == "g64" else groupings.tag(v)


jobs = []
for mk in A.models.split(","):
    have = {d for d in os.listdir(os.path.join(common.ROOT, "quant", mk))} if os.path.isdir(
        os.path.join(common.ROOT, "quant", mk)) else set()
    for v in specs:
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
        jobs.append(dict(id=f"X13_{mk}_{TASK}_{qd}_s{A.seed}", script="train.py", args=[str(a) for a in args],
                         after=after, needs=[], spec=v))

if __name__ == "__main__":
    os.makedirs(common.QUEUE, exist_ok=True)
    with open(os.path.join(common.QUEUE, f"{A.queue}.jsonl"), "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(f"{A.queue}: {len(jobs)} jobs")
