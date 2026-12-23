from __future__ import annotations

import argparse
import json
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from lota_experiments.grouping.offset import GroupOffset
from lota_experiments.runner import CausalLM, Tokenizer, fingerprint, load_model, tokenizer
from lota_experiments.runner.data import Example, collate, examples, numeric_correct

Batch = dict[str, Tensor]
Layers = dict[str, nn.Module]


def assignments(
    path: Path, task: str, method: str, layers: Layers, same_base: bool
) -> dict[str, Tensor]:
    method = method.removesuffix("_rms")
    group = "anneal" if method == "fixed" else method
    result = {}
    with np.load(path, allow_pickle=False) as maps:
        names = sorted(k.removeprefix("original/") for k in maps.files if k.startswith("original/"))
        if len(names) != 21:
            raise ValueError("Expected 21 selected projections")
        for i, name in enumerate(names):
            base = layers[name].get_buffer("g_idx").long()
            original = maps[f"original/{name}"]
            if same_base and not np.array_equal(original, base.cpu().numpy()):
                raise ValueError(f"Unexpected GPTQ map for {name}")
            if method == "original":
                labels = base
            elif method == "random":
                permuted = np.random.default_rng(7301 + i).permutation(base.cpu().numpy())
                labels = torch.as_tensor(permuted, device=base.device)
            else:
                labels = torch.as_tensor(
                    maps[f"{task}/{group}/{name}"], dtype=torch.long, device=base.device
                )
            if labels.shape != base.shape or torch.bincount(labels).min() < 8:
                raise ValueError(f"Invalid group sizes for {name}")
            result[name] = labels
    return result


def rms(x: Tensor, ids: Tensor) -> Tensor:
    return (x.float() @ nn.functional.one_hot(ids).float()).square().mean(0).sqrt()


@torch.no_grad()
def gains(model: CausalLM, layers: Layers, maps: Batch, batches: list[Batch]) -> Batch:
    inputs: dict[str, list[Tensor]] = {name: [] for name in maps}

    def record(layer: nn.Module, args: tuple[Tensor, ...]) -> None:
        xs = inputs[names[layer]]
        mask = batches[len(xs)]["attention_mask"].bool()
        xs.append(args[0][mask].cpu())

    names = {layers[name]: name for name in maps}
    hooks = [layer.register_forward_pre_hook(record) for layer in names]
    try:
        for b in batches:
            model.model(
                input_ids=b["input_ids"], attention_mask=b["attention_mask"], use_cache=False
            )
    finally:
        for handle in hooks:
            handle.remove()
    scales = {}
    for name, ids in maps.items():
        x = torch.cat(inputs.pop(name)).to(ids.device)
        target = rms(x, layers[name].get_buffer("g_idx").long()).square().mean().sqrt()
        scales[name] = target / rms(x, ids)
        if not torch.isfinite(scales[name]).all():
            raise ValueError(f"Invalid RMS gain for {name}")
    return scales


def loss_sum(model: CausalLM, batch: Batch) -> Tensor:
    labels = batch["labels"][:, 1:]
    mask = labels != -100
    out = model.model(
        input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False
    )
    logits = model.lm_head(out.last_hidden_state[:, :-1][mask]).float()
    return nn.functional.cross_entropy(logits, labels[mask], reduction="sum")


def optimize(
    model: CausalLM, train: list[Example], monitor: list[Example], pad: int, lr: float, steps: int
) -> list[dict[str, float]]:
    params = [p for p in model.parameters() if p.requires_grad]
    device = params[0].device
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, fused=device.type == "cuda")
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(42)).tolist()
    if not 0 < steps * 32 <= len(order):
        raise ValueError("Each optimizer step requires 32 examples")
    history = []
    for step in range(1, steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        rows = [train[i] for i in order[(step - 1) * 32 : step * 32]]
        count = sum(len(row.reply) for row in rows)
        total = 0.0
        for i in range(0, len(rows), 4):
            loss = loss_sum(model, collate(rows[i : i + 4], pad, device))
            (loss / count).backward()
            total += float(loss.detach())
        nn.utils.clip_grad_norm_(params, 0.3)
        optimizer.step()
        item = {"step": step, "train_ce": total / count, "tokens": count}
        if step % 8 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                val = sum(
                    float(loss_sum(model, collate(monitor[i : i + 4], pad, device)))
                    for i in range(0, len(monitor), 4)
                )
            item["monitor_ce"] = val / sum(len(row.reply) for row in monitor)
            print(item, flush=True)
        history.append(item)
    return history


@torch.no_grad()
def evaluate(
    model: CausalLM, tok: Tokenizer, task: str, rows: list[Example]
) -> list[dict[str, object]]:
    model.eval()
    device = next(model.parameters()).device
    batch_size = 4 if task in ("boolq", "viggo_pilot") else 16
    results: list[dict[str, object]] = []
    for start in range(0, len(rows), batch_size):
        part = rows[start : start + batch_size]
        inputs = collate(part, tok.pad_token_id, device, prompt_only=True)
        if task == "boolq":
            (no,), (yes,) = (tok.encode(w, add_special_tokens=False) for w in ("No", "Yes"))
            h = model.model(**inputs, use_cache=False).last_hidden_state[:, -1]
            logits = model.lm_head(h).float()
            for row, scores in zip(part, logits, strict=True):
                choice = ("No", "Yes")[int(scores[[no, yes]].argmax())]
                gold = yes if row.answer == "Yes" else no
                results.append(
                    {
                        "row_id": row.row_id,
                        "pred": choice,
                        "correct": choice == row.answer,
                        "full_vocab_correct": int(scores.argmax()) == gold,
                    }
                )
        else:
            math = task.startswith("gsm8k")
            generated = model.generate(
                **inputs,
                do_sample=False,
                use_cache=True,
                max_new_tokens=256 if math else 128,
                top_p=None,
                temperature=None,
                top_k=None,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            tokens = generated[:, inputs["input_ids"].shape[1] :]
            texts = tok.batch_decode(tokens, skip_special_tokens=True)
            for row, text, seq in zip(part, texts, tokens, strict=True):
                strict = import_module("evalGSV").is_correct(text, row.answer, task.split("_")[0])
                correct = numeric_correct(text, row.answer) if math else strict
                results.append(
                    {
                        "row_id": row.row_id,
                        "pred": text,
                        "correct": correct,
                        "strict": strict,
                        "cap": bool((seq != tok.eos_token_id).all()),
                    }
                )
    return results


def fit(
    model: CausalLM,
    layers: Layers,
    maps: Batch,
    train: list[Example],
    monitor: list[Example],
    pad: int,
    method: str,
    spec: dict[str, float],
    steps: int,
) -> list[dict[str, float]]:
    scale = {}
    if method.endswith("_rms"):
        device = next(model.parameters()).device
        scale = gains(
            model,
            layers,
            maps,
            [collate(train[i : i + 4], pad, device) for i in range(0, 32, 4)],
        )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    torch.manual_seed(42)
    for name, layer in layers.items():
        offset = GroupOffset(
            maps.get(name, layer.get_buffer("g_idx").long()),
            layer.get_buffer("scales").float().mean(0),
        )
        if name in scale:
            offset.unit = offset.unit * scale[name][:, None]
        layer.add_module("study_adapter", offset)
        layer.register_forward_hook(offset.add)
    if sum(p.numel() for p in model.parameters() if p.requires_grad) != spec["trainable_params"]:
        raise ValueError("Unexpected offset budget")
    model.enable_input_require_grads()
    history = optimize(model, train, monitor, pad, spec["lr"], steps)
    model.disable_input_require_grads()
    return history


def main() -> None:
    cli = argparse.ArgumentParser(
        description="Replay a 4-bit grouping run from its saved column maps."
    )
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--results", type=Path, default=Path("results/grouping"))
    cli.add_argument(
        "--task", choices=["viggo", "viggo_pilot", "gsm8k", "gsm8k_rank", "boolq"], required=True
    )
    cli.add_argument("--method", required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--steps", type=int, default=32)
    cli.add_argument(
        "--eval-limit", type=int, help="Limit monitor and evaluation rows for smoke runs"
    )
    cli.add_argument(
        "--allow-new-base",
        action="store_true",
        help="Transfer archived maps to a different checkpoint",
    )
    args = cli.parse_args()
    if not 1 <= args.steps <= 32:
        cli.error("--steps must be between 1 and 32")
    if args.eval_limit is not None and args.eval_limit < 1:
        cli.error("--eval-limit must be positive")
    if args.output.exists():
        raise FileExistsError(args.output)
    runs = import_module("pandas").read_csv(args.results / "runs.csv").set_index(["task", "method"])
    method = "original" if args.method == "base" else args.method
    if (args.task, method) not in runs.index:
        cli.error("Select a task and method pair listed in runs.csv")
    spec = runs.loc[(args.task, method)].to_dict()
    splits = json.loads((args.results / "splits.json").read_text())
    task = args.task.split("_")[0]
    split = splits[task]
    key = {"viggo_pilot": "pilot_evaluation", "gsm8k_rank": "rank_evaluation"}.get(
        args.task, "evaluation"
    )
    split["evaluation"] = split[key]
    tok = tokenizer(args.source)
    train, monitor, test = examples(args.source, task, split, tok)
    if sum(len(row.reply) for row in train) != spec["response_tokens"] or len(test) != spec["n"]:
        raise ValueError("Unexpected data or tokenizer")
    model, layers = load_model(args.source, cache=True)
    base = fingerprint(layers)
    same_base = base == splits["base_fingerprint"]
    if not same_base and not args.allow_new_base:
        raise ValueError(
            "Base differs from the original run. Use --allow-new-base for a transfer run."
        )
    history = []
    if args.method != "base":
        maps = assignments(args.results / "maps.npz", task, args.method, layers, same_base)
        history = fit(
            model,
            layers,
            maps,
            train,
            monitor[: args.eval_limit],
            tok.pad_token_id,
            args.method,
            spec,
            args.steps,
        )
    test = test[: args.eval_limit]
    predictions = evaluate(model, tok, args.task, test)
    if fingerprint(layers) != base:
        raise RuntimeError("Frozen base changed")
    correct = sum(int(bool(row["correct"])) for row in predictions)
    summary = {
        "task": args.task,
        "method": args.method,
        "seed": 42,
        "lr": spec["lr"] if history else None,
        "steps": len(history),
        "response_tokens": sum(step["tokens"] for step in history),
        "examples": len(history) * 32,
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "base": base,
        "same_base": same_base,
        "correct": correct,
        "n": len(test),
        "accuracy": correct / len(test),
        "history": history,
    }
    args.output.mkdir(parents=True)
    (args.output / "predictions.json").write_text(json.dumps(predictions) + "\n")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{args.task}/{args.method} {correct}/{len(test)}, same base: {same_base}")


if __name__ == "__main__":
    main()
