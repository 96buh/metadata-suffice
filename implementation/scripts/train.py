"""Train one task patch on a quantized model and evaluate it.

    python scripts/train.py --out RUN_DIR --model q3-1.7b --task viggo --bits 4 --method mu --lr 1e-3 --seed 0

method: none (evaluate the quantized model; also writes the prior probe) | mu | peqa | mu_peqa | lora
        | fa_pool | fa_rand (LoRA with a frozen rank-G down-projection: group pooling = mu re-parameterised, or random)
Continual learning: --init_patch starts from an earlier run's patch_best.safetensors; --xeval evaluates the best
checkpoint on other tasks too (eval_x_<task>.json), e.g. retention of the base model's GSM8K after a ViGGO patch.
Protocol (same for every method): batch 8, 1 epoch over the train split, held-out val CE every --val_every
steps (never the test set). Both the LAST and the BEST-VAL checkpoints are evaluated on the full test set.
`--lr auto` reads the learning rate chosen by scripts/select_lr.py (runs/_lr_choice.json, keyed by method).
"""
import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msuff import common  # noqa: E402  (sets HF_HOME)
from msuff.common import append_jsonl, dump_json, load_json  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--model", required=True, choices=list(common.MODELS))
ap.add_argument("--task", required=True, choices=common.TASKS)
ap.add_argument("--bits", type=int, required=True)
ap.add_argument("--gs", type=int, default=64)
ap.add_argument("--qtag", default="", help="quantized checkpoint variant quant/<model>/w<b>g<gs>_<qtag> (e.g. a dynamic grouping)")
ap.add_argument("--method", default="mu", choices=["none", "mu", "peqa", "mu_peqa", "lora", "fa_pool", "fa_rand"])
ap.add_argument("--unit", default="ref4", choices=["ref4", "grid"])
ap.add_argument("--lr", default="1e-3")
ap.add_argument("--lr_key", default=None, help="key in _lr_choice.json (default: method)")
ap.add_argument("--sched", default="cosine", choices=["cosine", "constant"])
ap.add_argument("--warmup", type=float, default=0.03)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--micro_bs", type=int, default=0, help=">0: split each batch into micro-batches (same loss, less memory)")
ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--max_steps", type=int, default=-1)
ap.add_argument("--mu_init", default="off", choices=["off", "zero"], help="off: start mu at the checkpoint's fitted "
                "offset when it has one (quantize.py --fit_offset); zero: always 0")
ap.add_argument("--mu_tie", type=int, default=1, help=">1: share one mu per k consecutive groups (X15 control)")
ap.add_argument("--stop_at", type=int, default=-1, help=">0: stop after this step but keep the full run's lr schedule "
                "(short-train proxy: the val CE there ranks full runs; use with --eval none)")
ap.add_argument("--val_every", type=int, default=50)
ap.add_argument("--val_n", type=int, default=256)
ap.add_argument("--eval_n", type=int, default=-1, help=">0: subsample the test set (smoke tests only)")
ap.add_argument("--eval_bs", type=int, default=32)
ap.add_argument("--val_bs", type=int, default=16, help="batch size of the val-CE passes (memory only)")
ap.add_argument("--eval", default="best,last")
ap.add_argument("--probe_n", type=int, default=512)
ap.add_argument("--lora_r", type=int, default=64)
ap.add_argument("--lora_alpha", type=int, default=128)
ap.add_argument("--save_patch", action="store_true", help="save the best trainable state (fp16)")
ap.add_argument("--init_patch", default=None, help="patch_best.safetensors of an earlier run to start from (path, or relative to "
                "MSUFF_ROOT), or from:<run prefix> = the run with the lowest best val CE (as --lr from:)")
ap.add_argument("--xeval", default="", help="comma list of other tasks to evaluate the best checkpoint on")
ap.add_argument("--xeval_n", type=int, default=-1, help=">0: subsample each --xeval test set")
ap.add_argument("--train_n", type=int, default=-1, help=">0: only the first N training examples (smoke)")
# E3: sparse code flips on top of mu (msuff/flips.py). Budget = fraction of all linear weights, split evenly
# over the rounds; each round scores flips with dL/dW summed over --flip_batches extra train batches.
ap.add_argument("--flip_frac", type=float, default=0.0, help="code-flip budget as a fraction of weights (0.001 = 0.1%%)")
ap.add_argument("--flip_alloc", default="grad", help="uniform | random | grad | probe_meta | probe_err | top (see msuff/flips.py)")
ap.add_argument("--flip_rounds", default="0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5", help="training fractions at which a flip round runs")
ap.add_argument("--flip_batches", type=int, default=16)
ap.add_argument("--flip_curv", default="diag", choices=["diag", "kfac"])
ap.add_argument("--flip_check", type=int, default=8, help="held-out train batches for the per-round backtracking test")
ap.add_argument("--flip_layers", default=None, help="E2 layers.json for probe_* (path, or relative to MSUFF_ROOT)")
# E3m: native mixed precision (msuff/mixprec.py). Re-quantize a budget of linears at --mix_to, train mu everywhere.
ap.add_argument("--mix_frac", type=float, default=0.0, help="fraction of linear weights re-quantized at --mix_to")
ap.add_argument("--mix_alloc", default="probe_err", help="probe_err | probe_meta | random")
ap.add_argument("--mix_to", default="3,64", help="bits,group size of the upgraded linears")
ap.add_argument("--mix_layers", default=None, help="E2 layers.json for probe_* (path, or relative to MSUFF_ROOT)")
ap.add_argument("--mix_seed", type=int, default=0, help="seed of the random allocation")
A = ap.parse_args()

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch  # noqa: E402

if os.environ.get("MSUFF_MEM_FRACTION") and torch.cuda.is_available():  # shared lab cards: cap our share of the GPU
    torch.cuda.set_per_process_memory_fraction(float(os.environ["MSUFF_MEM_FRACTION"]))

from msuff import data as D  # noqa: E402
from msuff import evaluate as E  # noqa: E402
from msuff import mixprec as MP  # noqa: E402
from msuff import model as M  # noqa: E402

OUT = os.path.abspath(A.out)
os.makedirs(OUT, exist_ok=True)
METRICS = os.path.join(OUT, "metrics.jsonl")
if os.path.exists(METRICS):
    os.remove(METRICS)


def log(*a):
    print(*a, flush=True)


def pick_run(prefix):
    """(best val CE, lr, run name) of the DONE run with the lowest best val CE among runs/<prefix>*."""
    import glob
    best = None
    for d in glob.glob(os.path.join(common.RUNS, prefix + "*")):
        s = load_json(os.path.join(d, "summary.json"))
        if s and os.path.exists(os.path.join(d, "DONE")) and (best is None or s["best_val_ce"] < best[0]):
            best = (s["best_val_ce"], float(s["lr"]), os.path.basename(d))
    if best is None:
        raise SystemExit(f"from:{prefix}: no finished run matches")
    return best


def resolve_lr():
    if A.lr.startswith("from:"):          # pick the lr of the DONE run with the lowest best val CE among runs/<prefix>*
        best = pick_run(A.lr[5:])
        log(f"[lr] {A.lr} -> {best[1]} (from {best[2]}, best val CE {best[0]:.4f})")
        return best[1]
    if A.lr != "auto":
        return float(A.lr)
    ch = load_json(os.path.join(common.RUNS, "_lr_choice.json"))
    if ch is None:
        raise SystemExit("lr=auto but runs/_lr_choice.json does not exist yet")
    return float(ch[A.lr_key or A.method]["lr"])


def mixed_checkpoint(cfg):
    """Plan the upgraded linears, GPTQ the mixed model once (cached under quant/<model>/), return its dir."""
    b, g = (int(x) for x in A.mix_to.split(","))
    lays = MP.load_layers(A.mix_layers) if A.mix_alloc.startswith("probe") else None
    names, used = MP.plan(MP.linear_sizes(A.model), A.mix_frac, A.mix_alloc, lays, A.mix_seed)
    qd = os.path.join(common.QUANT, A.model, f"w{A.bits}g{A.gs}_{MP.tag(names, b, g)}")
    cfg.update(mix_names=names, mix_used=used, mix_qdir=os.path.basename(qd))
    dump_json(cfg, os.path.join(OUT, "config.json"))
    log(f"[mix] {A.mix_alloc} {A.mix_frac:g}: {len(names)} linears ({used:.4f} of weights) -> w{b}g{g}, {qd}")
    if not os.path.exists(os.path.join(qd, "qstate.safetensors")):
        from msuff import gptq
        t0 = time.time()
        torch.manual_seed(0)
        tk = M.load_tokenizer(A.model)
        hf = M.load_hf(A.model, "cpu")
        hf.config.use_cache = False
        calib = gptq.c4_calibration(tk, 128, 2048, seed=0)
        ov = {n: (b, g) for n in names}
        res = gptq.quantize_model(hf, calib, A.bits, A.gs, override=ov)
        gptq.save_qstate(res, A.bits, A.gs, qd, dict(model=A.model, hf=common.MODELS[A.model]["hf"], sym=False,
                                                     calib="c4 en/c4-train.00001-of-01024", nsamples=128,
                                                     seqlen=2048, time_s=time.time() - t0), override=ov)
        del hf, res
        torch.cuda.empty_cache()
        log(f"[mix] quantized in {time.time() - t0:.0f}s")
    return qd


def main():
    t_start = time.time()
    torch.manual_seed(A.seed)
    lr = resolve_lr() if A.method != "none" else 0.0
    cfg = dict(vars(A), lr_resolved=lr, host=os.uname().nodename, model_hf=common.MODELS[A.model]["hf"],
               kind=common.MODELS[A.model]["kind"], family=common.MODELS[A.model]["family"])
    dump_json(cfg, os.path.join(OUT, "config.json"))
    log(f"[cfg] {cfg}")

    tok = M.load_tokenizer(A.model)
    qdir = None
    if A.mix_frac > 0:
        qdir = mixed_checkpoint(cfg)
    elif A.qtag:
        qdir = common.quant_dir(A.model, A.bits, A.gs) + "_" + A.qtag
    model = M.build(A.model, A.bits, A.gs, method=A.method, unit=A.unit, lora_r=A.lora_r, lora_alpha=A.lora_alpha,
                    qdir=qdir, fa_seed=A.seed, mu_tie=A.mu_tie, mu_init=A.mu_init)
    if A.init_patch:
        from safetensors.torch import load_file
        if A.init_patch.startswith("from:"):   # the patch of the run picked like --lr from:
            ip = os.path.join(common.RUNS, pick_run(A.init_patch[5:])[2], "patch_best.safetensors")
        else:
            ip = A.init_patch if os.path.isabs(A.init_patch) else os.path.join(common.ROOT, A.init_patch)
        M.load_trainable_state(model, load_file(ip))
        log(f"[init] patch from {ip}")
    model.generation_config.pad_token_id = tok.pad_token_id
    log(f"[model] built in {time.time() - t_start:.0f}s, mem {torch.cuda.memory_allocated() / 2**30:.1f} GB")

    val_rows = D.subsample(D.load_split(A.task, "val"), A.val_n, seed=0)
    test_rows = D.load_split(A.task, "test")
    if A.eval_n > 0:
        test_rows = D.subsample(test_rows, A.eval_n, seed=0)
    vbatches = E.make_batches(tok, A.task, val_rows, A.val_bs)

    if A.method == "none":
        probe = E.prior_probe(model, tok, A.task, D.subsample(D.load_split(A.task, "val"), A.probe_n, seed=1))
        probe["val_ce"] = E.val_ce(model, vbatches)
        dump_json(probe, os.path.join(OUT, "probe.json"))
        log(f"[probe] {probe}")
        res = E.generate_eval(model, tok, A.task, test_rows, A.eval_bs, os.path.join(OUT, "preds_base.jsonl"), log)
        dump_json(dict(res, ckpt="base", step=0, val_ce=probe["val_ce"]), os.path.join(OUT, "eval_base.json"))
        dump_json(dict(wall_s=time.time() - t_start), os.path.join(OUT, "summary.json"))
        open(os.path.join(OUT, "DONE"), "w").close()
        return

    # ---------------------------------------------------------------- training
    train_rows = D.load_split(A.task, "train")
    if A.train_n > 0:
        train_rows = train_rows[:A.train_n]
    exs = [D.encode_example(tok, A.task, r) for r in train_rows]
    steps_per_epoch = len(exs) // A.bs
    total = A.max_steps if A.max_steps > 0 else int(math.ceil(A.epochs * steps_per_epoch))
    params = [p for m in M.qlinears(model) for p in m.trainable()]
    n_par = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.999))
    warm = max(1, int(A.warmup * total))

    def lr_at(step):  # step: 1-based
        if step <= warm:
            return lr * step / warm
        if A.sched == "constant":
            return lr
        return lr * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    flip_at, flip_log, n_flips = {}, [], 0
    if A.flip_frac > 0:
        from msuff import flips as FL
        assert A.flip_alloc in FL.ALLOCS and A.bits < 16
        qls = M.qlinears(model)
        n_w = sum(m.out_features * m.in_features for m in qls)
        fr = [float(x) for x in A.flip_rounds.split(",")]
        K_round = int(round(A.flip_frac * n_w / len(fr)))
        flip_at = {min(total - 1, int(f * total)) + 1: K_round for f in fr}   # 1-based step before which a round runs
        info = None
        if A.flip_alloc.startswith("probe"):
            lp = A.flip_layers if os.path.isabs(A.flip_layers) else os.path.join(common.ROOT, A.flip_layers)
            info = FL.load_layer_info(lp)
        fgen_cpu = torch.Generator().manual_seed(10_000 + A.seed)              # scoring batches: separate stream,
        fgen_gpu = torch.Generator(device="cuda").manual_seed(A.seed)          # so the training order matches mu-only
        log(f"[flip] {A.flip_alloc} budget {A.flip_frac:g} = {K_round * len(fr)} flips of {n_w}, rounds at steps {sorted(flip_at)}")

    def batch_loss(idss):
        tot = 0.0
        with torch.no_grad():
            for ids in idss:
                bb = {k: v.cuda() for k, v in D.collate([exs[j] for j in ids], tok.pad_token_id).items()}
                lg, tg, _ = E.response_logits(model, bb)
                tot += float(torch.nn.functional.cross_entropy(lg, tg))
                del lg
        return tot / len(idss)

    def flip_round(step, K):
        nonlocal n_flips
        model.train()
        FL.start_scoring(qls, A.flip_curv)
        for _ in range(A.flip_batches):
            ids = torch.randint(len(exs), (A.bs,), generator=fgen_cpu).tolist()
            bb = {k: v.cuda() for k, v in D.collate([exs[j] for j in ids], tok.pad_token_id).items()}
            lg, tg, _ = E.response_logits(model, bb)
            # SUMMED token loss: G and the per-token Fisher F = sum_t g_t^2 x_t^2 then describe the same objective
            # (with the mean loss F would be ~T x too small and huge gradient-aligned steps would look safe)
            torch.nn.functional.cross_entropy(lg, tg, reduction="sum").backward()
            del lg
        opt.zero_grad(set_to_none=True)                                        # discard the mu grads of scoring
        cand = FL.select_round(qls, K, A.flip_alloc, info, fgen_gpu, A.seed)
        held = [torch.randint(len(exs), (A.bs,), generator=fgen_cpu).tolist() for _ in range(A.flip_check)]
        model.eval()
        l0, kept, tried = batch_loss(held), 0.0, []
        for rho in FL.RHOS:                                                    # backtracking on held-out batches
            FL.apply(qls, cand, rho, +1)
            l1 = batch_loss(held)
            tried.append((rho, round(l1, 4)))
            if l1 < l0:
                kept = rho
                break
            FL.apply(qls, cand, rho, -1)
        model.train()
        done = {n: int(round(kept * c[0].numel())) for n, c in cand.items()} if kept else {}
        got = sum(done.values())
        n_flips += got
        flip_log.append(dict(step=step, budget=K, rho=kept, loss_before=l0, tried=tried, applied=got, per_layer=done))
        log(f"[flip] step {step}: {got}/{K} flips applied (rho {kept}, loss {l0:.4f} -> {tried}) total {n_flips}")
    log(f"[train] {len(exs)} examples, {total} steps (bs {A.bs}), {n_par / 1e6:.2f}M trainable params, lr {lr}")
    g = torch.Generator().manual_seed(A.seed)
    order, pos = torch.randperm(len(exs), generator=g).tolist(), 0
    v0 = E.val_ce(model, vbatches)
    best = dict(val_ce=v0, step=0, state=M.trainable_state(model))
    append_jsonl(dict(step=0, val_ce=v0), METRICS)
    log(f"[val] step 0 val_ce={v0:.4f}")
    model.train()
    t0 = time.time()
    run_loss = 0.0
    for step in range(1, total + 1):
        if step in flip_at:
            flip_round(step, flip_at[step])
            if step == max(flip_at):     # codes changed: only checkpoints after the last round are valid "best"
                best = dict(val_ce=float("inf"), step=step, state=M.trainable_state(model))
        if pos + A.bs > len(order):
            order, pos = torch.randperm(len(exs), generator=g).tolist(), 0
        ids = order[pos:pos + A.bs]
        pos += A.bs
        for pg in opt.param_groups:
            pg["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        mb = A.micro_bs if 0 < A.micro_bs < A.bs else A.bs
        tot, ntok = 0.0, 0
        for c in range(0, len(ids), mb):   # token-summed loss per micro-batch, grads divided by all tokens after:
            b = D.collate([exs[j] for j in ids[c:c + mb]], tok.pad_token_id)  # identical to the full-batch mean
            b = {k: v.cuda() for k, v in b.items()}
            logits, tgt, _ = E.response_logits(model, b)
            ls = torch.nn.functional.cross_entropy(logits, tgt, reduction="sum")
            del logits
            ls.backward()
            tot, ntok = tot + float(ls.detach()), ntok + tgt.numel()
        for p in params:
            if p.grad is not None:
                p.grad.div_(ntok)
        loss = tot / ntok
        if A.method == "lora":
            torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        run_loss += float(loss)
        if step % 10 == 0 or step == 1:
            rec = dict(step=step, loss=run_loss / (1 if step == 1 else 10), lr=lr_at(step), wall=time.time() - t0,
                       peak_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
            run_loss = 0.0
            append_jsonl(rec, METRICS)
            if step % 50 == 0 or step == 1:
                log(f"[train] {rec}")
        if step % A.val_every == 0 or step == total:
            v = E.val_ce(model, vbatches)
            model.train()
            append_jsonl(dict(step=step, val_ce=v), METRICS)
            if v < best["val_ce"]:
                best = dict(val_ce=v, step=step, state=M.trainable_state(model))
            log(f"[val] step {step} val_ce={v:.4f} (best {best['val_ce']:.4f} @ {best['step']})")
        if 0 < A.stop_at <= step:
            if step % A.val_every:
                v = E.val_ce(model, vbatches)
                append_jsonl(dict(step=step, val_ce=v), METRICS)
            break
    train_time = time.time() - t0
    last_val = v
    model.gradient_checkpointing_disable()
    del opt
    torch.cuda.empty_cache()

    summary = dict(steps=total, stop_at=A.stop_at, train_time_s=train_time, n_trainable=n_par, lr=lr, best_step=best["step"],
                   best_val_ce=best["val_ce"], last_val_ce=last_val, val_ce_0=v0,
                   peak_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
                   **M.patch_stats(model, A.method, n_flips, MP.upgrade_bytes(model)))
    evals = [c.strip() for c in A.eval.split(",") if c.strip()]
    if "last" in evals:
        r = E.generate_eval(model, tok, A.task, test_rows, A.eval_bs, os.path.join(OUT, "preds_last.jsonl"), log)
        dump_json(dict(r, ckpt="last", step=total, val_ce=last_val), os.path.join(OUT, "eval_last.json"))
    if "best" in evals:
        if best["step"] == total and "last" in evals:      # identical checkpoint: reuse
            r = load_json(os.path.join(OUT, "eval_last.json"))
            os.system(f"cp {OUT}/preds_last.jsonl {OUT}/preds_best.jsonl")
        else:
            M.load_trainable_state(model, best["state"])
            r = E.generate_eval(model, tok, A.task, test_rows, A.eval_bs, os.path.join(OUT, "preds_best.jsonl"), log)
        dump_json(dict(r, ckpt="best", step=best["step"], val_ce=best["val_ce"]), os.path.join(OUT, "eval_best.json"))
    for t in [x.strip() for x in A.xeval.split(",") if x.strip()]:
        M.load_trainable_state(model, best["state"])
        rows = D.load_split(t, "test")
        if A.xeval_n > 0:
            rows = D.subsample(rows, A.xeval_n, seed=0)
        r = E.generate_eval(model, tok, t, rows, A.eval_bs, os.path.join(OUT, f"preds_x_{t}.jsonl"), log)
        dump_json(dict(r, ckpt="best", step=best["step"], task=t), os.path.join(OUT, f"eval_x_{t}.json"))
    if A.save_patch:
        from safetensors.torch import save_file
        save_file({k: v.half().contiguous() for k, v in best["state"].items()}, os.path.join(OUT, "patch_best.safetensors"))
    if flip_log:
        dump_json(flip_log, os.path.join(OUT, "flips.json"))
    summary["wall_s"] = time.time() - t_start
    dump_json(summary, os.path.join(OUT, "summary.json"))
    open(os.path.join(OUT, "DONE"), "w").close()
    log(f"[done] {summary}")


if __name__ == "__main__":
    main()
