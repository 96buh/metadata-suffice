"""R0: the native-format baseline mu has to beat -- LoRA merged into the weights, then GPTQ again.

    python scripts/make_jobs_r0.py     (writes queue/r0.jsonl)

On a GPTQ-only device LoRA cannot run as a side branch, but "fine-tune, merge, quantize" also yields a plain GPTQ
model (one full model per task instead of a small patch). Two ways to get there (scripts/requant.py):
    fp16   LoRA on the dense bf16 model, merged, then GPTQ at 4 / 3 / 2 bits     (fine-tune, then PTQ)
    qlora  LoRA on the w{b}g64 GPTQ base, merged into the dequantized weights, then GPTQ at w{b}g64 again
Micro-batches of 4 (same loss as bs 8) keep every job under a 0.27 share of a 32 GB card.
LoRA r64, lr 2e-4 (E0 setting; near-optimal at 2 bits too, E0b). Qwen3-1.7B, ViGGO and GSM8K, group 64, seed 1.
Every requantized model is also evaluated on the other task (how much of the base capability survives).
mu at the same settings is in E0 (3/4-bit, 3 seeds) and E0b2 (2-bit g64, tuned lr); the unmerged LoRA source runs
here give the "before requantization" numbers.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common  # noqa: E402

MODEL, GS, SEED = "q3-1.7b", 64, 1
TASKS = {"viggo": "gsm8k", "gsm8k": "viggo"}
BITS = (4, 3, 2)
LORA = ["--method", "lora", "--lora_r", 64, "--lora_alpha", 128, "--lr", "2e-4"]


def sid(src_bits, task):
    return f"R0_{MODEL}_{task}_src{'fp16' if src_bits == 16 else f'w{src_bits}g{GS}'}_lora64_s{SEED}"


def train_job(src_bits, task, extra=(), prefix=""):
    args = ["--model", MODEL, "--task", task, "--bits", src_bits, "--gs", GS, "--seed", SEED,
            "--eval", "best", "--save_patch", "--micro_bs", 4] + LORA + list(extra)
    if task == "gsm8k":                  # long sequences: smaller val / eval batches to stay under the 0.27 share
        args += ["--val_bs", 4, "--eval_bs", 16]
    return dict(id=prefix + sid(src_bits, task), script="train.py", args=[str(a) for a in args], after=[], needs=[])


def rq_job(src_bits, bits, task, extra=(), prefix=""):
    src = prefix + sid(src_bits, task)
    jid = f"{prefix}R0_{MODEL}_{task}_rq_{'fp16' if src_bits == 16 else 'qlora'}_to_w{bits}g{GS}_s{SEED}"
    args = ["--src", src, "--bits", bits, "--gs", GS, "--xeval", TASKS[task], "--eval_bs", 16] + list(extra)
    return dict(id=jid, script="requant.py", args=[str(a) for a in args], after=[src], needs=[])


SMOKE_T = ["--max_steps", 20, "--val_every", 10, "--val_n", 32, "--eval_n", 16]
jobs = [train_job(16, "viggo", SMOKE_T, "smoke_"), rq_job(16, 4, "viggo", ["--eval_n", 16], "smoke_")]
for task in TASKS:
    jobs.append(train_job(16, task))
    for b in BITS:
        jobs.append(train_job(b, task))
for task in TASKS:
    for b in BITS:
        jobs.append(rq_job(16, b, task))
        jobs.append(rq_job(b, b, task))

if __name__ == "__main__":
    os.makedirs(common.QUEUE, exist_ok=True)
    with open(os.path.join(common.QUEUE, "r0.jsonl"), "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(f"r0: {len(jobs)} jobs")
