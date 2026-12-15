"""Native-format baseline for mu: merge a trained LoRA into the weights, then re-run GPTQ, and evaluate the result.

On a device that only runs plain GPTQ, LoRA cannot be deployed as a side branch, but it can be merged into the
weights and the merged model quantized again. That is the native alternative mu must beat (or match more cheaply).

    python scripts/requant.py --src RUN_DIR --out RUN_DIR --bits 4 [--gs 64] [--xeval gsm8k]

--src: a train.py run with --save_patch (patch_best.safetensors). Its base can be dense (bits 16: "fine-tune in
fp16, then quantize") or a GPTQ checkpoint (QLoRA on the quantized base, merge into the dequantized weights, then
quantize again). Calibration = the same C4 windows as the base checkpoints (scripts/quantize.py).
The re-quantized checkpoint goes to OUT/q and is deleted after the evaluation unless --keep_q.
"""
import argparse
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True, help="source run dir (absolute, or relative to $MSUFF_ROOT/runs)")
ap.add_argument("--out", required=True)
ap.add_argument("--bits", type=int, required=True)
ap.add_argument("--gs", type=int, default=64)
ap.add_argument("--nsamples", type=int, default=128)
ap.add_argument("--seqlen", type=int, default=2048)
ap.add_argument("--xeval", default="", help="comma list of other tasks to evaluate (forgetting)")
ap.add_argument("--eval_n", type=int, default=-1, help=">0: subsample the test sets (smoke tests only)")
ap.add_argument("--eval_bs", type=int, default=32)
ap.add_argument("--val_bs", type=int, default=4, help="batch size of the val-CE pass (memory only)")
ap.add_argument("--keep_q", action="store_true")
A = ap.parse_args()

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch  # noqa: E402

if os.environ.get("MSUFF_MEM_FRACTION") and torch.cuda.is_available():  # shared lab cards: cap our share of the GPU
    torch.cuda.set_per_process_memory_fraction(float(os.environ["MSUFF_MEM_FRACTION"]))

from safetensors.torch import load_file  # noqa: E402

from msuff import data as D  # noqa: E402
from msuff import evaluate as E  # noqa: E402
from msuff import gptq  # noqa: E402
from msuff import model as M  # noqa: E402
from msuff.gptq import LINEAR_NAMES  # noqa: E402


def log(*a):
    print(*a, flush=True)


@torch.no_grad()
def merged_weights(src_cfg, patch):
    """{linear name: merged fp32 weight on CPU} = base (+ mu / gamma) + LoRA B A * scaling."""
    model = M.build(src_cfg["model"], src_cfg["bits"], src_cfg["gs"], method=src_cfg["method"],
                    unit=src_cfg.get("unit", "ref4"), lora_r=src_cfg.get("lora_r", 64),
                    lora_alpha=src_cfg.get("lora_alpha", 128), fa_seed=src_cfg.get("seed", 0))
    M.load_trainable_state(model, patch)
    out = {}
    for m in M.qlinears(model):
        W = m.merged_weight(torch.float32)
        if m.lora_r > 0:
            W = W + (m.lora_B.float() @ m.lora_A.float()) * m.lora_scaling
        out[m.name] = W.cpu()
    del model
    torch.cuda.empty_cache()
    return out


def main():
    t_start = time.time()
    src = A.src if os.path.isabs(A.src) else os.path.join(common.RUNS, A.src)
    OUT = os.path.abspath(A.out)
    os.makedirs(OUT, exist_ok=True)
    scfg = common.load_json(os.path.join(src, "config.json"))
    mk, task = scfg["model"], scfg["task"]
    cfg = dict(vars(A), src=src, src_method=scfg["method"], src_bits=scfg["bits"], src_gs=scfg["gs"],
               src_lora_r=scfg.get("lora_r"), model=mk, task=task, method="requant", host=os.uname().nodename)
    common.dump_json(cfg, os.path.join(OUT, "config.json"))
    log(f"[cfg] {cfg}")

    # 1. merge the patch into the weights of an HF model
    Wm = merged_weights(scfg, load_file(os.path.join(src, "patch_best.safetensors")))
    hf = M.load_hf(mk, "cpu")
    hf.config.use_cache = False
    n = 0
    for li, layer in enumerate(hf.model.layers):
        for pn, sub in layer.named_children():
            for cn, lin in sub.named_children():
                if cn in LINEAR_NAMES:
                    lin.weight.data = Wm.pop(f"model.layers.{li}.{pn}.{cn}").to(lin.weight.dtype)
                    n += 1
    assert n == 7 * len(hf.model.layers) and not Wm, (n, len(Wm))
    log(f"[merge] {n} linears ({time.time() - t_start:.0f}s)")

    # 2. GPTQ again, same calibration as the base checkpoints
    tok = M.load_tokenizer(mk)
    torch.manual_seed(0)
    calib = gptq.c4_calibration(tok, A.nsamples, A.seqlen, seed=0)
    t_q = time.time()
    res = gptq.quantize_model(hf, calib, A.bits, A.gs)
    qd = os.path.join(OUT, "q")
    gptq.save_qstate(res, A.bits, A.gs, qd, dict(model=mk, hf=common.MODELS[mk]["hf"], sym=False, src=src,
                                                 calib="c4 en/c4-train.00001-of-01024", nsamples=A.nsamples,
                                                 seqlen=A.seqlen, time_s=time.time() - t_q))
    del hf, res, calib
    torch.cuda.empty_cache()
    q_time = time.time() - t_q
    log(f"[gptq] w{A.bits}g{A.gs} in {q_time:.0f}s")

    # 3. evaluate the plain re-quantized model on the task and on the other tasks
    model = M.build(mk, A.bits, A.gs, method="none", qdir=qd)
    model.generation_config.pad_token_id = tok.pad_token_id
    vb = E.make_batches(tok, task, D.subsample(D.load_split(task, "val"), 256, seed=0), A.val_bs)
    vce = E.val_ce(model, vb)
    log(f"[val] val_ce={vce:.4f}")
    for t in [task] + [x.strip() for x in A.xeval.split(",") if x.strip()]:
        rows = D.load_split(t, "test")
        if A.eval_n > 0:
            rows = D.subsample(rows, A.eval_n, seed=0)
        own = t == task
        r = E.generate_eval(model, tok, t, rows, A.eval_bs,
                            os.path.join(OUT, "preds_best.jsonl" if own else f"preds_x_{t}.jsonl"), log)
        common.dump_json(dict(r, ckpt="requant", task=t, **({"val_ce": vce} if own else {})),
                         os.path.join(OUT, "eval_best.json" if own else f"eval_x_{t}.json"))
    qbytes = os.path.getsize(os.path.join(qd, "qstate.safetensors"))
    if not A.keep_q:
        shutil.rmtree(qd)
    common.dump_json(dict(gptq_time_s=q_time, val_ce=vce, model_bytes=qbytes, native=True,
                          peak_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30, wall_s=time.time() - t_start),
                     os.path.join(OUT, "summary.json"))
    open(os.path.join(OUT, "DONE"), "w").close()
    log(f"[done] {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
