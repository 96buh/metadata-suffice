"""X9: is the hmass rule's X8 loss (Qwen2.5-1.5B ViGGO 2-bit) a seed effect, and does the rule hold on bigger models?

    python scripts/make_jobs_x9.py     (writes queue/x9.jsonl)

The multi-model annealing paths (4 Qwen models) and the held-out layer error both favor hmass0.25 on every model, so
X8's loss is at the training stage. Earlier E2 runs show ViGGO 2-bit seeds differ by ~4 points, so:
  - q25-1.5b ViGGO 2-bit: g64 / g64h / hmass0.25, seeds 2 and 3 (seed 1 is X8/X6)
  - q25-3b   ViGGO 2-bit: g64h / hmass0.25 seeds 1 and 2, g64 seed 2 (g64 seed 1 is E2_q25-3b_viggo_w2g64_mu_s1)
  - q3-4b    ViGGO 2-bit: g64 / g64h / hmass0.25, seed 1
lr 3e-2 everywhere (the 2-bit lr of X8 and E2 for Qwen2.5; Qwen3-4B diverged at 3e-1).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common, groupings  # noqa: E402

GS, BITS, TASK, LR = 64, 2, "viggo", "3e-2"
RUNS = [("q25-1.5b", v, s) for s in (2, 3) for v in ("g64", "g64h", "hmass:0.25")] + \
       [("q25-3b", v, s) for s in (1, 2) for v in ("g64h", "hmass:0.25")] + [("q25-3b", "g64", 2)] + \
       [("q3-4b", v, 1) for v in ("g64", "g64h", "hmass:0.25")]
HAVE_QUANT = {("q25-1.5b", v) for v in ("g64", "g64h", "hmass:0.25")} | {("q25-3b", "g64")}


def qid(mk, v):
    return f"quant_{mk}_w{BITS}g{GS}" + ("" if v == "g64" else "_" + groupings.tag(v))


jobs = []
for mk, v in dict.fromkeys((mk, v) for mk, v, _ in RUNS):
    if (mk, v) not in HAVE_QUANT:
        jobs.append(dict(id=qid(mk, v), script="quantize.py", args=["--model", mk, "--bits", str(BITS), "--gs", str(GS),
                                                                    "--grouping", v], after=[], needs=[]))
qids = {j["id"] for j in jobs}
for mk, v, s in RUNS:
    args = ["--model", mk, "--task", TASK, "--bits", BITS, "--gs", GS, "--seed", s, "--method", "mu", "--lr", LR,
            "--eval", "best", "--save_patch"]
    tag = "" if v == "g64" else "_" + groupings.tag(v)
    if v != "g64":
        args += ["--qtag", groupings.tag(v)]
    jobs.append(dict(id=f"X9_{mk}_{TASK}_w{BITS}g{GS}{tag}_mu_s{s}", script="train.py", args=[str(a) for a in args],
                     after=[q for q in [qid(mk, v)] if q in qids], needs=[]))

if __name__ == "__main__":
    os.makedirs(common.QUEUE, exist_ok=True)
    with open(os.path.join(common.QUEUE, "x9.jsonl"), "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(f"x9: {len(jobs)} jobs")
