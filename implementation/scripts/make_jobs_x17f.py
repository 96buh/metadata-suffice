"""X17f: full training (--eval best) of mu on the task-calibrated (ViGGO train split) act-order GPTQ base, 4 models,
ViGGO 2-bit, seed 1.  Compare with the C4-calibrated g64h full runs (q25-1.5b 83.4, q25-3b 89.8, q3-1.7b 87.1, q3-4b 94.3).

    python scripts/make_jobs_x17f.py     (writes queue/x17f.jsonl)
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common  # noqa: E402

GS, BITS, TASK, TAG = 64, 2, "viggo", "g64h_calviggo"
LR = {"q25-1.5b": "3e-2", "q3-1.7b": "1e-1", "q25-3b": "3e-2", "q3-4b": "3e-2"}
SMALL = {"q3-4b": ["--micro_bs", "4", "--val_bs", "4", "--eval_bs", "4"]}
jobs = []
for mk in ("q25-1.5b", "q3-1.7b", "q25-3b", "q3-4b"):
    qid = f"quant_{mk}_w{BITS}g{GS}_{TAG}"
    done = os.path.exists(os.path.join(common.ROOT, "quant", mk, f"w{BITS}g{GS}_{TAG}", "qstate.safetensors"))
    if not done:
        jobs.append(dict(id=qid, script="quantize.py", args=["--model", mk, "--bits", str(BITS), "--gs", str(GS),
                                                             "--grouping", "g64h", "--calib", TASK], after=[], needs=[]))
    jobs.append(dict(id=f"X17f_{mk}_{TASK}_w{BITS}g{GS}_{TAG}_mu_s1", script="train.py",
                     args=["--model", mk, "--task", TASK, "--bits", str(BITS), "--gs", str(GS), "--seed", "1",
                           "--method", "mu", "--lr", LR[mk], "--qtag", TAG, "--eval", "best", "--save_patch"]
                     + SMALL.get(mk, []), after=[] if done else [qid], needs=[]))

if __name__ == "__main__":
    p = os.path.join(common.ROOT, "queue", "x17f.jsonl")
    with open(p, "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(f"{len(jobs)} jobs -> {p}")
