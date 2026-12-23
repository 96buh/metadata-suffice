"""X17: task-calibrated GPTQ.  Same act-order GPTQ (g64h), same metadata, only the calibration data changes:
C4 (baseline) -> the task's train split (prompt + answer windows) or a half/half mix.  Proxy: step-100 val CE, seeds 1-3,
q25-1.5b / q3-1.7b, ViGGO 2-bit.  Baseline g64h (C4): q25 0.184-0.189, q3 0.168-0.178.

    python scripts/make_jobs_x17.py     (writes queue/x17.jsonl)
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common  # noqa: E402

GS, BITS, TASK = 64, 2, "viggo"
LR = {"q25-1.5b": "3e-2", "q3-1.7b": "1e-1"}
jobs = []
for mk in ("q25-1.5b", "q3-1.7b"):
    for cal in (TASK, "mix:" + TASK):
        tag = "g64h_cal" + cal.replace(":", "")
        qid = f"quant_{mk}_w{BITS}g{GS}_{tag}"
        done = os.path.exists(os.path.join(common.ROOT, "quant", mk, f"w{BITS}g{GS}_{tag}", "qstate.safetensors"))
        if not done:
            jobs.append(dict(id=qid, script="quantize.py", args=["--model", mk, "--bits", str(BITS), "--gs", str(GS),
                                                                 "--grouping", "g64h", "--calib", cal], after=[], needs=[]))
        for s in (1, 2, 3):
            jobs.append(dict(id=f"X17_{mk}_{TASK}_w{BITS}g{GS}_{tag}_s{s}", script="train.py",
                             args=["--model", mk, "--task", TASK, "--bits", str(BITS), "--gs", str(GS), "--seed", str(s),
                                   "--method", "mu", "--lr", LR[mk], "--qtag", tag,
                                   "--stop_at", "100", "--val_every", "50", "--eval", "none"],
                             after=[] if done else [qid], needs=[]))

if __name__ == "__main__":
    os.makedirs(os.path.join(common.ROOT, "queue"), exist_ok=True)
    p = os.path.join(common.ROOT, "queue", "x17.jsonl")
    with open(p, "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(f"{len(jobs)} jobs -> {p}")

