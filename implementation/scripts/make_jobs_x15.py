"""X15: is "metadata suffices" a property of the model?  Full training on the X14 budget ladder + a decoupling control.

    python scripts/make_jobs_x15.py     (writes queue/x15.jsonl)

X14 (step-100 proxy) found that at 2-bit, Qwen2.5-1.5B keeps gaining from more groups up to 2x (0.189 -> 0.106 val CE)
while Qwen3-1.7B is flat from 1x (0.168 -> 0.157), and that spreading extra groups evenly is as good or better than
targeting one linear type.  Two checks before any claim:
  p  decoupling (proxy, q25-1.5b / q3-1.7b, seeds 1-3): quantize at 2x groups (gsz:all=x2 = g32) but share one mu per
     2 groups (--mu_tie 2), so the trainable mu matches g64 while the base quantization is the finer one.  Close to the
     untied 2x run = the gain is finer quantization; close to g64h = the gain is mu capacity.
  f  full training (--eval best) on all 4 models at budgets 0.5x and 2x (uniform near-equal contiguous groups, act-order
     visit), seed 1; budget 1x = the existing g64h runs (X6/X9/X9c/X7).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common, groupings  # noqa: E402

GS, BITS, TASK = 64, 2, "viggo"
LR = {"q25-1.5b": "3e-2", "q3-1.7b": "1e-1", "q25-3b": "3e-2", "q3-4b": "3e-2"}
SMALL = {"q3-4b": ["--micro_bs", "4", "--val_bs", "4", "--eval_bs", "4"]}


def qdir_exists(mk, v):
    return os.path.exists(os.path.join(common.ROOT, "quant", mk, f"w{BITS}g{GS}_{groupings.tag(v)}", "qstate.safetensors"))


jobs, qids = [], set()


def quant(mk, v):
    qid = f"quant_{mk}_w{BITS}g{GS}_{groupings.tag(v)}"
    if qdir_exists(mk, v):
        return []
    if qid not in qids:
        qids.add(qid)
        jobs.append(dict(id=qid, script="quantize.py", args=["--model", mk, "--bits", str(BITS), "--gs", str(GS),
                                                             "--grouping", v], after=[], needs=[]))
    return [qid]


def base(mk, s, v):
    return ["--model", mk, "--task", TASK, "--bits", str(BITS), "--gs", str(GS), "--seed", str(s), "--method", "mu",
            "--lr", LR[mk], "--qtag", groupings.tag(v)] + SMALL.get(mk, [])


v2 = "gsz:all=x2"
for mk in ("q25-1.5b", "q3-1.7b"):
    for s in (1, 2, 3):
        jobs.append(dict(id=f"X15p_{mk}_{TASK}_w{BITS}g{GS}_{groupings.tag(v2)}_tie2_s{s}", script="train.py",
                         args=base(mk, s, v2) + ["--mu_tie", "2", "--stop_at", "100", "--val_every", "50", "--eval", "none"],
                         after=quant(mk, v2), needs=[]))
for mk in ("q25-1.5b", "q3-1.7b", "q25-3b", "q3-4b"):
    for v in ("gsz:all=x0.5", v2):
        jobs.append(dict(id=f"X15f_{mk}_{TASK}_w{BITS}g{GS}_{groupings.tag(v)}_mu_s1", script="train.py",
                         args=base(mk, 1, v) + ["--eval", "best", "--save_patch"], after=quant(mk, v), needs=[]))

if __name__ == "__main__":
    os.makedirs(common.QUEUE, exist_ok=True)
    with open(os.path.join(common.QUEUE, "x15.jsonl"), "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(f"x15: {len(jobs)} jobs")
