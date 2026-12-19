"""X7: does the grouping rule found from the annealing paths (hmass) make a better mu, trained, at the same metadata?

    python scripts/make_jobs_x7.py     (writes queue/x7.jsonl)

Rule (scripts/grouping_paths.py -> msuff/groupings.py): sort input columns by diag(H), cut into in/64 groups of equal
sum h**0.25, so important columns share small groups; g_idx = mu's grouping = the base's quantization grouping (native).
Bases, all re-GPTQ'd with the same calibration, every linear:
    g64h        contiguous g64 visited in act-order (static groups)   -- separates the effect of GPTQ order
    hmass0      columns sorted by h, equal sizes (= hmass with beta 0)  -- separates "sort" from "unequal sizes"
    hmass0.25   the rule
The plain g64 cells are X6's mu runs (same seed / lr / settings). Cells: Qwen3-1.7B ViGGO 2-bit, GSM8K 2- and 3-bit.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common, groupings  # noqa: E402

GS, SEED, MK = 64, 1, "q3-1.7b"
VARIANTS = ["g64h", "hmass:0", "hmass:0.25"]
CELLS = [("viggo", 2), ("gsm8k", 2), ("gsm8k", 3)]

jobs = []
for b in sorted({b for _, b in CELLS}):
    for v in VARIANTS:
        jobs.append(dict(id=f"quant_{MK}_w{b}g{GS}_{groupings.tag(v)}", script="quantize.py",
                         args=["--model", MK, "--bits", str(b), "--gs", str(GS), "--grouping", v], after=[], needs=[]))
for v in VARIANTS:
    for task, b in CELLS:
        args = ["--model", MK, "--task", task, "--bits", b, "--gs", GS, "--qtag", groupings.tag(v), "--seed", SEED,
                "--method", "mu", "--lr", "1e-1" if b == 2 else "1e-2", "--eval", "best", "--save_patch"]
        if task == "gsm8k":
            args += ["--micro_bs", 4, "--val_bs", 4, "--eval_bs", 16]
        jobs.append(dict(id=f"X7_{MK}_{task}_w{b}g{GS}_{groupings.tag(v)}_mu_s{SEED}", script="train.py",
                         args=[str(a) for a in args], after=[f"quant_{MK}_w{b}g{GS}_{groupings.tag(v)}"], needs=[]))

if __name__ == "__main__":
    os.makedirs(common.QUEUE, exist_ok=True)
    with open(os.path.join(common.QUEUE, "x7.jsonl"), "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(f"x7: {len(jobs)} jobs")
