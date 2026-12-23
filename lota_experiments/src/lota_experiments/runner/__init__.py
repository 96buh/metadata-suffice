from __future__ import annotations

import hashlib
from collections.abc import Callable
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import Protocol

import torch
from torch import Tensor, nn


class CausalLM(nn.Module):
    model: nn.Module
    lm_head: nn.Module
    generate: Callable[..., Tensor]
    gradient_checkpointing_enable: Callable[..., None]
    enable_input_require_grads: Callable[[], None]
    disable_input_require_grads: Callable[[], None]


class Tokenizer(Protocol):
    pad_token_id: int
    eos_token_id: int

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: bool) -> list[int]: ...
    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]: ...
    def batch_decode(self, ids: Tensor, *, skip_special_tokens: bool) -> list[str]: ...


def tokenizer(source: Path) -> Tokenizer:
    path = source / "models/Qwen3-1.7B-nonthinking"
    tok = import_module("transformers").AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok


def load_model(
    source: Path, bits: int = 4, *, cache: bool = False
) -> tuple[CausalLM, dict[str, nn.Module]]:
    common = import_module("common")
    if Path(common.ROOT).resolve() != source.resolve():
        raise ValueError("Set PYTHONPATH to the scripts/exp directory under --source")
    gptq = import_module("gptqmodel")
    import_module("lota_launch").register_qwen3()
    common.patch_inductor_woq()
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    wrapper = gptq.GPTQModel.load(
        common.quant_dir("qwen3-1.7b", bits),
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        backend=gptq.BACKEND.TORCH,
        attn_implementation="flash_attention_2",
        trust_remote_code=True,
    )
    model = wrapper.model.eval().requires_grad_(False)
    model.config.use_cache = False
    layers = dict(common.qlinears(model))
    if cache:
        for layer in layers.values():
            layer.dequantize_weight = lru_cache(maxsize=1)(layer.dequantize_weight)
    return model, layers


def fingerprint(layers: dict[str, nn.Module]) -> str:
    h = hashlib.sha256()
    for name, layer in layers.items():
        for field in ("qweight", "qzeros", "scales", "g_idx"):
            t = getattr(layer, field).detach().cpu().contiguous()
            h.update(f"{name}.{field}:{list(t.shape)}:{t.dtype}".encode())
            h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
