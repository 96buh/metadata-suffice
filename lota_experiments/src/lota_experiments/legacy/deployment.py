from __future__ import annotations

import gc
import json
from functools import partial
from importlib import import_module
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import Tensor, nn

from lota_experiments.allocation.patch import apply_layer_patch, chosen_by_layer, pack_patch
from lota_experiments.allocation.scoring import score_layer, select_flips
from lota_experiments.deployment import metadata, native
from lota_experiments.digest import digest

from .adaptation import OFFSETS, WEIGHTS, Offset, checkpoint, fit


@torch.no_grad()
def moments(root: Path, names: list[str]) -> dict[str, Tensor]:
    transformers = import_module("transformers")
    prompts = import_module("evalGSV")
    source = root / "models/Qwen2.5-1.5B-Instruct"
    tokenizer = transformers.AutoTokenizer.from_pretrained(source)
    tokenizer.pad_token = tokenizer.eos_token
    model = (
        transformers.AutoModelForCausalLM.from_pretrained(
            source, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .cuda()
        .eval()
    )
    rows = import_module("datasets").load_from_disk(str(root / "data/viggo_val"))
    totals: dict[str, Tensor] = {}
    tokens = 0

    def capture(_layer: nn.Module, inputs: tuple[Tensor, ...], *, name: str) -> None:
        values = (inputs[0].float().square() * mask.unsqueeze(-1)).sum(dim=(0, 1))
        totals[name] = totals.get(name, torch.zeros_like(values)) + values

    for name in names:
        model.get_submodule(name).register_forward_pre_hook(partial(capture, name=name))
    for start in range(0, 64, 4):
        batch = [
            prompts.viggo_preprocessing_function(rows[i], tokenizer)
            for i in range(start, start + 4)
        ]
        inputs = tokenizer(
            [r["prompt"] + r["response"] for r in batch], padding=True, return_tensors="pt"
        ).to("cuda")
        mask = inputs["attention_mask"].float()
        tokens += int(mask.sum())
        model.model(**inputs, use_cache=False)
    return {name: value.div(tokens).cpu() for name, value in totals.items()}


@torch.no_grad()
def patched_base(root: Path, base: Path, out: Path, allocation: str) -> Path:
    common = import_module("common")
    gptq = import_module("gptqmodel")
    source = base / WEIGHTS
    with safe_open(source, framework="pt") as raw:
        keys = raw.keys()
        names = sorted(k.removesuffix(".qweight") for k in keys if k.endswith(".qweight"))
    values = moments(root, names)
    gc.collect()
    torch.cuda.empty_cache()
    wrapper = gptq.GPTQModel.load(
        str(base),
        backend=gptq.BACKEND.TRITON,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    layers = dict(common.qlinears(wrapper.model))
    candidates = []
    with safe_open(root / "models/Qwen2.5-1.5B-Instruct" / WEIGHTS, framework="pt") as fp:
        for name in names:
            layer = layers[name]
            codes, zeros = common.decode_int(layer)
            weights = fp.get_tensor(name + ".weight").T.cuda()
            candidates.append(
                score_layer(
                    name, weights, codes, layer.scales, zeros, layer.g_idx, values[name].cuda(), 2
                )
            )
    sizes = {layer.name: layer.n_weights for layer in candidates}
    fingerprint = digest(source)
    payload = pack_patch(select_flips(candidates, 100_000, allocation), sizes, fingerprint)
    (out / "codes.cfpatch").write_bytes(payload)
    edits = chosen_by_layer(payload, sizes, fingerprint)
    patched = out / "patched"
    with safe_open(source, framework="pt") as raw:
        replacements = {
            name + ".qweight": apply_layer_patch(raw.get_tensor(name + ".qweight"), index, delta, 2)
            for name, (index, delta) in edits.items()
        }
        checkpoint(base, patched, replacements)
    return patched


@torch.no_grad()
def evaluate(root: Path, out: Path, runtime: str) -> dict[str, Tensor]:
    common = import_module("common")
    prompts = import_module("evalGSV")
    gptq = import_module("gptqmodel")
    source = out / "merged"
    path = out / "projection/merged" if runtime == "native_projection" else source
    wrapper = gptq.GPTQModel.load(
        str(path),
        backend=gptq.BACKEND.TRITON,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True,
        attn_implementation="flash_attention_2",
    )
    model = wrapper.model
    model.eval()
    wrapper.gradient_checkpointing_disable()
    model.config.use_cache = True
    layers = common.qlinears(model)
    if runtime == "grouped_mu":
        saved = load_file(source / OFFSETS)
        for name, layer in layers:
            adapter = Offset(layer.g_idx, layer.scales)
            adapter.mu.copy_(saved[name + ".lota_zero_offset"])
            layer.register_forward_hook(adapter.add)
    elif runtime == "packed_fractional":
        metadata.install(model, source, out / "zeros.safetensors", type(layers[0][1]))
    tokenizer = import_module("transformers").AutoTokenizer.from_pretrained(
        root / "models/Qwen2.5-1.5B-Instruct"
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    rows = (
        import_module("datasets")
        .load_from_disk(str(root / "data/viggo_val"))
        .select(range(64, 192))
    )
    texts = rows[:4]["target"]
    formatted = [
        prompts.viggo_preprocessing_function({"input": text, "output": ""}, tokenizer)["prompt"]
        for text in texts
    ]
    probes = {}
    for name, batch in (("fractional", formatted), ("native", texts)):
        if name == "native" and runtime != "packed_fractional":
            wrapper.optimize()
        inputs = tokenizer(batch, padding=True, return_tensors="pt").to("cuda")
        probes[name] = (
            model(**inputs, use_cache=False).logits.float()[inputs["attention_mask"].bool()].cpu()
        )
    with (out / f"preds_{runtime}.jsonl").open("w") as stream:
        for start in range(0, len(rows), 8):
            examples = rows[start : start + 8]
            predictions, _ = prompts.batch_eval(wrapper, tokenizer, "viggo", examples["target"])
            for prediction, label in zip(
                predictions, examples["meaning_representation"], strict=True
            ):
                correct = bool(prompts.is_correct(prediction, label, "viggo"))
                print(
                    json.dumps({"pred": prediction, "label": label, "correct": correct}),
                    file=stream,
                )
    return probes


def deploy(root: Path, out: Path, allocation: str) -> None:
    base = root / "quant_models/1.5B_instruct/int2_64_asym"
    torch.manual_seed(42)
    if allocation != "mu":
        base = patched_base(root, base, out, allocation)
        gc.collect()
        torch.cuda.empty_cache()
    fit(base, out / "merged", "viggo", "mu", 42)
    source = out / "merged"
    metadata.export(source, out / "zeros.safetensors", "fp16")
    runtimes = ["grouped_mu", "packed_fractional"]
    if allocation == "damage":
        native.export(source, out / "projection", "cuda")
        runtimes += ["frozen_codes", "native_projection"]
    torch.set_float32_matmul_precision("high")
    scores = {}
    reference: dict[str, Tensor] = {}
    for runtime in runtimes:
        gc.collect()
        torch.cuda.empty_cache()
        logits = evaluate(root, out, runtime)
        if runtime == "grouped_mu":
            reference = logits
        key = "native" if runtime in {"frozen_codes", "native_projection"} else "fractional"
        actual, expected = logits[key], reference[key]
        flags = [
            json.loads(line)["correct"]
            for line in (out / f"preds_{runtime}.jsonl").read_text().splitlines()
        ]
        if len(flags) != 128:
            raise ValueError("Incomplete validation split")
        scores[runtime] = {
            "n": len(flags),
            "strict_correct": sum(flags),
            "probe_relative_l2": float((actual - expected).norm() / expected.norm()),
            "probe_argmax_agreement": float(
                (actual.argmax(-1) == expected.argmax(-1)).float().mean()
            ),
        }
        (out / "scores.json").write_text(json.dumps(scores, indent=2))
