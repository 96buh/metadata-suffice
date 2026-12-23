"""X12: gradient-aware groupings (fn:...gb=<k>, msuff/groupings.py) with the X10 short-train proxy.

    python scripts/make_jobs_x12.py [--seed 1] [--models q25-1.5b,q3-1.7b] [--only spec;spec]   (writes queue/x12*.jsonl)

Why (X11): the redesigned annealing (start contiguous, objective = layer error - lam * mu-gradient coherence) found
that putting columns whose task gradients agree in sign into one group raises the first-step mu gain 2.5-3.5x at
almost no error cost, and a rank-1 sort of the columns by the top singular direction of dL/dW gets most of it
(coherence 2.9x on Qwen2.5-1.5B layers 2/13/25). Bold guess: this, not the error, is what training rewards.
---- X10 notes ----
Why: hmass0.25 lowers the layer error on all 4 Qwen models but loses to act-order g64h after mu training on
Qwen2.5-1.5B (X8/X9), so the target is the trained result, not the layer error. Proxy: val CE at step 100 of the full
ViGGO 2-bit schedule (--stop_at 100); on the X6-X9/E2 runs it ranks the final accuracy (Spearman 0.83 on
q25-1.5b, 1.0 on q3-1.7b). Candidates probe group-size bounds, which linear types to regroup, the exponent beta,
the sort key (h vs h*mag) and the reverse direction (beta < 0).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common, groupings  # noqa: E402

CANDS = [
    "fn:beta=0,gb=-1",      # pure gradient sort, equal sizes
    "fn:beta=0,gb=4",       # 4 h-buckets, gradient sort inside, equal sizes
    "fn:beta=0.25,gb=4",    # same order, hmass sizes
]
REFS = ["g64h", "hmass:0.25"]
LR = {"q25-1.5b": "3e-2", "q3-1.7b": "1e-1", "q25-3b": "3e-2", "q3-4b": "3e-2"}
GS, BITS, TASK, STOP = 64, 2, "viggo", 100

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--models", default="q25-1.5b,q3-1.7b")
ap.add_argument("--only", default="", help="'|'-free list of specs separated by ';' (default: all candidates + refs)")
ap.add_argument("--queue", default="x12")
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
        jobs.append(dict(id=f"X12_{mk}_{TASK}_{qd}_s{A.seed}", script="train.py", args=[str(a) for a in args],
                         after=after, needs=[], spec=v))

if __name__ == "__main__":
    os.makedirs(common.QUEUE, exist_ok=True)
    with open(os.path.join(common.QUEUE, f"{A.queue}.jsonl"), "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(f"{A.queue}: {len(jobs)} jobs")
