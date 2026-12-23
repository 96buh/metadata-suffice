from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Callable
from functools import partial
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from lota_experiments.grouping.search import search
from lota_experiments.runner import CausalLM, load_model

Batches = list[dict[str, Tensor]]
Layers = dict[str, nn.Module]
Capture = dict[str, tuple[np.ndarray, np.ndarray]]


def batches(source: Path, task: str, seed: int) -> tuple[Batches, Batches]:
    splits = Path(__file__).parents[2] / "results/grouping/probe_splits.json"
    spec = json.loads(splits.read_text())[f"{task}_{seed}"]
    datasets = import_module("datasets")
    datasets.disable_caching()
    data = import_module("data_print_save")
    hf = import_module("transformers")
    tok = hf.AutoTokenizer.from_pretrained(source / "models/Qwen3-1.7B-nonthinking")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    split = "viggo_train" if task == "viggo" else "gsm8k_train_minus_val"
    rows = datasets.load_from_disk(str(source / "data" / split)).select(spec["indices"])
    with patch.object(data, "load_from_disk", return_value=rows):
        encoded = data.prepare_dataset(task, tok)["train"]
    collate = hf.DataCollatorForSeq2Seq(tok, padding=True, pad_to_multiple_of=8)
    parts = [collate([encoded[i], encoded[i + 1]]) for i in range(0, 64, 2)]
    digest = hashlib.sha256(b"".join(b["input_ids"].numpy().tobytes() for b in parts))
    if digest.hexdigest() != spec["input_sha256"]:
        raise ValueError("Unexpected probe tokens. Check the dataset and Qwen3 tokenizer.")
    return parts[:16], parts[16:]


def measure(model: nn.Module, parts: Batches, layers: Layers) -> tuple[float, Capture]:
    grads: dict[str, Tensor] = {}
    moments: dict[str, Tensor] = {}
    attention = torch.empty(0)

    def record(name: str, _module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor) -> None:
        x = inputs[0].detach()
        h = (x.float().square() * attention.unsqueeze(-1)).sum(dim=(0, 1)).cpu()
        moments[name] = moments.get(name, 0.0) + h

        def backward(dy: Tensor) -> None:
            g = x.flatten(0, 1).float().T @ dy.flatten(0, 1).float()
            grads[name] = grads.get(name, 0.0) + g.cpu()

        output.register_hook(backward)

    tokens = sum(int((b["labels"][:, 1:] != -100).sum()) for b in parts)
    if tokens == 0:
        raise ValueError("No response tokens")
    device = next(model.parameters()).device
    handles = [layer.register_forward_hook(partial(record, name)) for name, layer in layers.items()]
    total = 0.0
    try:
        with torch.set_grad_enabled(bool(layers)):
            for b in parts:
                attention = b["attention_mask"].to(device)
                y = b["labels"][:, 1:].to(device)
                valid = y != -100
                hidden = model.get_submodule("model")(
                    input_ids=b["input_ids"].to(device), attention_mask=attention, use_cache=False
                ).last_hidden_state
                logits = model.get_submodule("lm_head")(hidden[:, :-1][valid]).float()
                loss = F.cross_entropy(logits, y[valid], reduction="sum") / tokens
                if layers:
                    loss.backward()
                total += float(loss.detach())
    finally:
        for handle in handles:
            handle.remove()
    n = sum(int(b["attention_mask"].sum()) for b in parts)
    result: Capture = {}
    for name in layers:
        h = moments[name] / n
        result[name] = grads[name].numpy(), h.clamp_min(h.mean() * 1e-6 + 1e-20).numpy()
    return total, result


def fit(grad: np.ndarray, h: np.ndarray, ids: np.ndarray) -> tuple[np.ndarray, float]:
    mass = np.bincount(ids, weights=h)
    sums = np.zeros((len(mass), grad.shape[1]))
    np.add.at(sums, ids, grad)
    coef = -sums / mass[:, None]
    return coef, float(-np.vdot(coef, sums))


def principal(grad: np.ndarray, h: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, float]:
    white = grad / np.sqrt(h[:, None])
    right = np.random.default_rng(seed).normal(size=grad.shape[1]).astype(np.float32)
    for _ in range(32):
        right = white.T @ (white @ right)
        right /= max(float(np.linalg.norm(right)), 1e-30)
    left = white @ right
    return -left / np.sqrt(h), right, float(left @ left)


def perturb(direction: Tensor) -> Callable[[nn.Module, tuple[Tensor, ...], Tensor], Tensor]:
    def hook(_layer: nn.Module, x: tuple[Tensor, ...], output: Tensor) -> Tensor:
        return (output.float() + x[0].float() @ direction).to(output.dtype)

    return hook


def run(
    model: CausalLM, layers: Layers, parts: tuple[Batches, Batches], seed: int, out: Path
) -> None:
    model.enable_input_require_grads()
    try:
        train_loss, train = measure(model, parts[0], layers)
        base, held = measure(model, parts[1], layers)
    finally:
        model.disable_input_require_grads()
    weights: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    energy: dict[str, np.ndarray] = {}
    full = 0.0
    maps = {}
    for i, name in enumerate(sorted(layers)):
        grad, h = train[name]
        test, t = held[name]
        labels = layers[name].get_buffer("g_idx").detach().cpu().numpy()
        if not (np.bincount(labels) == 64).all():
            raise ValueError(f"Expected g64 for {name}")
        full += float(np.einsum("ij,ij,i->", test, test, 1 / t, dtype=np.float64))
        groups = search(grad, h, labels, seed + i)
        groups["shuffled"] = np.random.default_rng(seed + i + 100000).permutation(groups["kmeans"])
        for method, ids in groups.items():
            maps[f"{method}/{name}"] = ids
            coef, score = fit(grad, h, ids)
            weights.setdefault(method, {})[name] = (ids, coef.astype(np.float32))
            energy.setdefault(method, np.zeros(2))[:] += (score, fit(test, t, ids)[1])
        left, right, score = principal(grad, h, seed + i)
        weights.setdefault("rank1", {})[name] = (left, right)
        energy.setdefault("rank1", np.zeros(2))[:] += (score, principal(test, t, seed + i)[2])
    scale = train_loss / math.sqrt(max(v[0] for v in energy.values()))
    metrics = {}
    for method, directions in weights.items():
        first, second = energy[method]
        scores = {"held_pct": 100 * second / full}
        for radius in (0.02, 0.005):
            handles = []
            try:
                for name, (a, b) in directions.items():
                    delta = np.outer(a, b) if method == "rank1" else b[a]
                    update = torch.from_numpy(delta).to(layers[name].get_buffer("g_idx").device)
                    update.mul_(radius * scale / math.sqrt(first))
                    handles.append(layers[name].register_forward_hook(perturb(update)))
                scores[f"ce_drop_{radius}"] = base - measure(model, parts[1], {})[0]
            finally:
                for handle in handles:
                    handle.remove()
        metrics[method] = scores
    np.savez_compressed(out / "maps.npz", **maps)
    (out / "scores.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description="Measure gradient coverage and held-out response loss")
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--task", choices=("viggo", "gsm8k"), required=True)
    p.add_argument("--bits", type=int, choices=(2, 4), required=True)
    p.add_argument("--seed", type=int, choices=(7301, 7302, 7303), default=7301)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True)
    model, modules = load_model(args.source, args.bits)
    layers = {
        k: v for k, v in modules.items() if int(k.split(".layers.")[1].split(".")[0]) in (2, 13, 25)
    }
    if len(layers) != 21:
        raise ValueError("Expected 21 projections")
    run(model, layers, batches(args.source, args.task, args.seed), args.seed, args.out)


if __name__ == "__main__":
    main()
