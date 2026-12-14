"""Gate for the interference direction: is mu's low forgetting due to its group-pooling input subspace?

    python scripts/make_jobs_gate.py     (writes queue/gate.jsonl)

mu == LoRA whose down-projection A is FROZEN to the group-pooling matrix (rank G = in/gs), only B trained
(msuff/qlinear.py, lora_fa="pool"; equal outputs checked on CPU). Arms, Qwen3-1.7B 4-bit g64 (mu suffices here, E0):
    mu        the native zero-point offset (lr 1e-2, E0)
    fa_pool   the same function space as LoRA with frozen pooling A   -> should reproduce mu
    fa_rand   frozen random unit-norm A, same rank G                  -> does any frozen A forget as little?
    lora r1 / r16 / r64, A and B trained (lr 2e-3 / 6e-4 / 2e-4, E4 picks)
Chain (no replay): stage 1 ViGGO, then stage 2 GSM8K starting from the stage-1 patch.
  interference: stage-1 patch evaluated on GSM8K (the base model's own capability, loose acc)
  forgetting:   stage-2 patch evaluated on ViGGO (the stage-1 task)
fa_* have no lr from earlier work: stage 1 sweeps {3e-4, 1e-3, 3e-3, 1e-2}; their stage 2 takes the lr and the patch of the
stage-1 run with the lowest best val CE (--lr / --init_patch from:<prefix>).
Seed 1, one seed: this only decides whether the direction is worth 3 seeds.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common  # noqa: E402

MODEL, BITS, GS, SEED = "q3-1.7b", 4, 64, 1
ARMS = {"mu": ("mu", "1e-2", []), "lora_r1": ("lora", "2e-3", ["--lora_r", 1, "--lora_alpha", 2]),
        "lora_r16": ("lora", "6e-4", ["--lora_r", 16, "--lora_alpha", 32]),
        "lora_r64": ("lora", "2e-4", ["--lora_r", 64, "--lora_alpha", 128])}
FA_LRS = ("3e-4", "1e-3", "3e-3", "1e-2")
COMMON = ["--model", MODEL, "--bits", BITS, "--gs", GS, "--seed", SEED, "--eval", "best", "--save_patch"]


def jid(arm, stage, task):
    return f"G0_{MODEL}_w{BITS}g{GS}_{arm}_st{stage}_{task}_s{SEED}"


def job(arm, method, lr, extra, stage):
    task, other = ("viggo", "gsm8k") if stage == 1 else ("gsm8k", "viggo")
    args = COMMON + ["--task", task, "--method", method, "--lr", lr, "--xeval", other] + extra
    after = []
    if stage == 2:
        prev = jid(arm, 1, "viggo")
        args += ["--init_patch", f"runs/{prev}/patch_best.safetensors"]
        after = [prev]
    return dict(id=jid(arm, stage, task), script="train.py", args=[str(a) for a in args], after=after, needs=[])


SMOKE = ["--max_steps", 20, "--val_every", 10, "--val_n", 32, "--eval_n", 16, "--xeval_n", 8]
s1 = job("smoke_fa_rand", "fa_rand", "1e-3", SMOKE, 1)
s2 = job("smoke_fa_rand", "fa_rand", "1e-3", SMOKE, 2)
jobs = [dict(s1, id="smoke_" + s1["id"]), dict(s2, id="smoke_" + s2["id"], after=["smoke_" + s1["id"]],
        args=[a.replace("runs/G0", "runs/smoke_G0") for a in s2["args"]])]
jobs += [dict(id=f"G0_{MODEL}_w{BITS}g{GS}_base_{t}", script="train.py",
             args=[str(a) for a in ["--model", MODEL, "--bits", BITS, "--gs", GS, "--task", t, "--method", "none"]],
             after=[], needs=[]) for t in ("gsm8k", "viggo")]
jobs += [job(arm, m, lr, ex, 1) for arm, (m, lr, ex) in ARMS.items()]
jobs += [job(f"{m}_lr{lr}", m, lr, [], 1) for m in ("fa_pool", "fa_rand") for lr in FA_LRS]
jobs += [job(arm, m, lr, ex, 2) for arm, (m, lr, ex) in ARMS.items()]
for m in ("fa_pool", "fa_rand"):
    pre = f"G0_{MODEL}_w{BITS}g{GS}_{m}_lr"
    s2 = dict(job(m, m, "from:" + pre, [], 2), after=[jid(f"{m}_lr{lr}", 1, "viggo") for lr in FA_LRS])
    s2["args"][s2["args"].index("--init_patch") + 1] = "from:" + pre
    jobs.append(s2)

if __name__ == "__main__":
    os.makedirs(common.QUEUE, exist_ok=True)
    with open(os.path.join(common.QUEUE, "gate.jsonl"), "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(f"gate: {len(jobs)} jobs")
