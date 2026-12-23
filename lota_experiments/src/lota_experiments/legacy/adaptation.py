from __future__ import annotations

import gc
import itertools
import json
import math
import shutil
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor, nn
from torch.utils.data import DataLoader

from lota_experiments.runner.data import numeric_correct

MODELS = {"viggo": "qwen2.5-1.5b", "gsm8k": "qwen3-1.7b"}
WEIGHTS = "model.safetensors"
OFFSETS = "lota_zero_offsets.safetensors"


def checkpoint(base: Path, out: Path, replacements: dict[str, Tensor]) -> None:
    with safe_open(base / WEIGHTS, framework="pt") as source:
        keys = source.keys()
        missing = replacements.keys() - set(keys)
        if missing:
            raise ValueError(f"Unknown checkpoint tensors: {missing}")
        out.mkdir(parents=True)
        for path in base.iterdir():
            if path.is_file() and path.suffix != ".safetensors":
                shutil.copy2(path, out)
        if not replacements:
            shutil.copyfile(base / WEIGHTS, out / WEIGHTS)
            return
        tensors = {key: source.get_tensor(key) for key in keys}
        for key, value in replacements.items():
            if value.shape != tensors[key].shape:
                raise ValueError(f"Shape mismatch for {key}")
            tensors[key] = value.to(tensors[key])
        save_file(tensors, out / WEIGHTS, metadata=source.metadata())


class Offset(nn.Module):
    def __init__(self, groups: Tensor, scales: Tensor) -> None:
        super().__init__()
        self.membership = nn.functional.one_hot(groups.long(), len(scales)).bfloat16()
        self.scales = scales.detach()
        self.mu = nn.Parameter(torch.zeros_like(scales, dtype=torch.float32))

    def add(self, _layer: nn.Module, inputs: tuple[Tensor, ...], output: Tensor) -> Tensor:
        x = inputs[0]
        pooled = x @ self.membership.to(x.dtype)
        update = pooled @ (self.mu * self.scales.float()).to(x.dtype)
        return output + update.to(output.dtype)


def response_loss(model: nn.Module, batch: dict[str, Tensor]) -> Tensor:
    device = next(model.parameters()).device
    labels = batch["labels"][:, 1:].to(device)
    mask = labels != -100
    logits = model(
        input_ids=batch["input_ids"].to(device),
        attention_mask=batch["attention_mask"].to(device),
        use_cache=False,
    ).logits[:, :-1]
    return nn.functional.cross_entropy(logits[mask].float(), labels[mask], reduction="sum")


def fit(base: Path, out: Path, task: str, method: str, seed: int) -> None:
    common = import_module("common")
    transformers = import_module("transformers")
    gptq = import_module("gptqmodel")
    data = import_module("data_print_save")
    transformers.set_seed(seed)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        common.MODELS[MODELS[task]]["pretrained"]
    )
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<|finetune_right_pad_id|>"})

    def batches(directory: str, shuffle: bool) -> DataLoader:
        split = data.load_from_disk(str(Path(common.ROOT) / "data" / directory))
        with patch.object(data, "load_from_disk", return_value=split):
            rows = data.prepare_dataset(task, tokenizer)["train"]
        return DataLoader(
            rows,
            batch_size=8,
            shuffle=shuffle,
            generator=torch.Generator().manual_seed(seed),
            collate_fn=transformers.DataCollatorForSeq2Seq(
                tokenizer=tokenizer, padding=True, pad_to_multiple_of=8
            ),
        )

    loader = batches(common.TRAIN_REDIRECT[task], True)
    validation = batches(common.VAL_DIR[task], False)
    wrapper = gptq.GPTQModel.load(
        str(base),
        backend=gptq.BACKEND.TORCH,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True,
        attn_implementation="flash_attention_2",
    )
    model = wrapper.model
    model.requires_grad_(False)
    values = {}
    for name, layer in common.qlinears(model):
        if method == "scale":
            layer.scales = nn.Parameter(layer.scales.detach().float())
            values[name + ".scales"] = layer.scales
        else:
            adapter = Offset(layer.g_idx, layer.scales)
            layer.add_module("research_group_adapter", adapter)
            layer.register_forward_hook(adapter.add)
            values[name + ".lota_zero_offset"] = adapter.mu
    if len(values) != 196:
        raise ValueError(f"Expected 196 GPTQ projections, found {len(values)}")
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model.enable_input_require_grads()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    rate = 0.008 if method == "mu" else {"viggo": 1e-4, "gsm8k": 2e-5}[task]
    optimizer = import_module("bitsandbytes").optim.PagedAdamW32bit(
        params, lr=rate, weight_decay=0.0
    )
    steps = math.ceil(len(loader) / 8)
    schedule = transformers.get_constant_schedule_with_warmup(optimizer, math.ceil(steps * 0.03))
    batches_iter = iter(loader)
    for step in range(steps):
        chunk = list(itertools.islice(batches_iter, 8))
        count = sum(int((b["labels"][:, 1:] != -100).sum()) for b in chunk)
        optimizer.zero_grad(set_to_none=True)
        for batch in chunk:
            (response_loss(model, batch) / count).backward()
        torch.nn.utils.clip_grad_norm_(params, 0.3)
        optimizer.step()
        schedule.step()
        print(f"{task} {method} {step + 1}/{steps}", flush=True)
    model.eval()
    loss = 0.0
    tokens = 0
    with torch.no_grad():
        for batch in validation:
            loss += float(response_loss(model, batch))
            tokens += int((batch["labels"][:, 1:] != -100).sum())
    summary = {"validation_ce": loss / tokens, "steps": steps, "learning_rate": rate}
    (out.parent / "training.json").write_text(json.dumps(summary, indent=2))
    tensors = {key: value.detach().cpu() for key, value in values.items()}
    checkpoint(base, out, tensors if method == "scale" else {})
    if method == "mu":
        save_file(tensors, out / OFFSETS)


def adapt(root: Path, out: Path, task: str, method: str, seed: int) -> None:
    common = import_module("common")
    model = MODELS[task]
    base = Path(common.quant_dir(model, 4))
    workspace = root / "runs/your_path"
    workspace.parent.mkdir(exist_ok=True)
    if not workspace.exists():
        workspace.symlink_to("..", target_is_directory=True)
    if workspace.resolve() != root:
        raise ValueError("runs/your_path must point to the prepared LoTA-QAF checkout")
    scripts = root / "scripts/exp"
    run = ["--run_dir", str(out)]
    evaluate = [sys.executable, str(scripts / "exp_eval.py"), *run, "--bs", "8", "--target"]
    if method == "lota":
        train = [sys.executable, str(scripts / "exp_train.py"), *run]
        setting = ["--method", "lota", "--model", model, "--data", task, "--seed", str(seed)]
        hyperparameters = "--bits 4 --omega 40 --filter_ratio 0.92 --train_bs 8 --grad_acc 8"
        save = "--eval_bs 8 --save_number 1 --final_model_only"
        subprocess.run([*train, *setting, *hyperparameters.split(), *save.split()], check=True)
        subprocess.run([*evaluate, "merge"], check=True)
    else:
        config = {
            "model": model,
            "data": task,
            "bits": 4,
            "seed": seed,
            "method": method,
            "quantized_model_dir": str(base),
            "pretrained": common.MODELS[model]["pretrained"],
        }
        (out / "config.json").write_text(json.dumps(config, indent=2))
        if method != "base":
            fit(base, out / "merged", task, method, seed)
            gc.collect()
            torch.cuda.empty_cache()
    target = "base" if method == "base" else "merged"
    subprocess.run([*evaluate, target], check=True)
    result = score_test_set(out / f"preds_{target}.jsonl", task)
    (out / "scores.json").write_text(json.dumps(result, indent=2))


def score_test_set(path: Path, task: str) -> dict[str, int]:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != {"viggo": 1083, "gsm8k": 1319}[task]:
        raise ValueError("Incomplete test split")
    result = {"n": len(rows), "strict_correct": sum(row["correct"] for row in rows)}
    if task == "gsm8k":
        result["numeric_correct"] = sum(numeric_correct(row["pred"], row["label"]) for row in rows)
    return result
