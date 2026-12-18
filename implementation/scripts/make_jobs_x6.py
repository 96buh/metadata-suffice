"""X6: does a trained mu survive export into a native checkpoint? (the E6 question of the lota_experiments PR, on msuff)

    python scripts/make_jobs_x6.py     (writes queue/x6.jsonl)

mu runs with a saved patch, then scripts/export_eval.py evaluates every export mode (fp32 / fp16 zero / integer zero /
integer zero + refit scale / no mu). Qwen3-1.7B ViGGO and GSM8K at 4 / 3 / 2 bits g64, plus the PR's own setting
(Qwen2.5-1.5B ViGGO 2-bit g64). mu lr 1e-2 at 3/4 bits (E0); at 2 bits g64 1e-1 for Qwen3, 3e-2 for Qwen2.5 (E0b2). Seed 1.
The Qwen2.5-1.5B w2g64 base is quantized first if missing on the host (scripts/quantize.py).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common  # noqa: E402

GS, SEED = 64, 1
CELLS = [("q3-1.7b", t, b) for t in ("viggo", "gsm8k") for b in (4, 3, 2)] + [("q25-1.5b", "viggo", 2)]


def tid(mk, task, b):
    return f"X6_{mk}_{task}_w{b}g{GS}_mu_s{SEED}"


QJ = "quant_q25-1.5b_w2g64"
jobs = [dict(id=QJ, script="quantize.py", args=["--model", "q25-1.5b", "--bits", "2", "--gs", str(GS)], after=[], needs=[])]
for mk, task, b in CELLS:
    lr = "1e-2" if b > 2 else ("1e-1" if mk.startswith("q3") else "3e-2")
    args = ["--model", mk, "--task", task, "--bits", b, "--gs", GS, "--seed", SEED, "--method", "mu",
            "--lr", lr, "--eval", "best", "--save_patch"]
    if task == "gsm8k":
        args += ["--micro_bs", 4, "--val_bs", 4, "--eval_bs", 16]
    jobs.append(dict(id=tid(mk, task, b), script="train.py", args=[str(a) for a in args],
                     after=[QJ] if mk == "q25-1.5b" else [], needs=[]))
    jobs.append(dict(id=tid(mk, task, b).replace("_mu_", "_export_"), script="export_eval.py",
                     args=["--src", tid(mk, task, b)], after=[tid(mk, task, b)], needs=[]))

if __name__ == "__main__":
    os.makedirs(common.QUEUE, exist_ok=True)
    with open(os.path.join(common.QUEUE, "x6.jsonl"), "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(f"x6: {len(jobs)} jobs")
