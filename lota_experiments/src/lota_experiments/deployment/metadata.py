from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from lota_experiments.deployment.packed_linear import PackedFloatZeroLinear
from lota_experiments.deployment.projection import unpack_zeros
from lota_experiments.digest import digest


def export(source: Path, out: Path, precision: str) -> dict[str, object]:
    if out.exists():
        raise ValueError("new output required")
    cfg = json.loads((source / "quantize_config.json").read_text())
    bits = cfg["bits"]
    if (
        bits not in (2, 4)
        or cfg["checkpoint_format"] not in ("gptq", "gptq_v2")
        or cfg.get("pack_dtype", "int32") != "int32"
    ):
        raise ValueError("requires single-shard 2/4-bit int32 GPTQ")
    dtype = {"fp16": torch.float16, "fp32": torch.float32}[precision]
    model, offsets = source / "model.safetensors", source / "lota_zero_offsets.safetensors"
    payload = {}
    err = norm = 0.0
    max_err = 0.0
    with safe_open(model, framework="pt") as h, safe_open(offsets, framework="pt") as u:
        keys = h.keys()
        names = [k.removesuffix(".qzeros") for k in keys if k.endswith(".qzeros")]
        if not names or set(u.keys()) != {n + ".lota_zero_offset" for n in names}:
            raise ValueError("offset coverage mismatch")
        for name in names:
            words = h.get_tensor(name + ".qzeros")
            base = unpack_zeros(words, bits, v1=cfg["checkpoint_format"] == "gptq").float()
            mu = u.get_tensor(name + ".lota_zero_offset").float()
            if base.shape != mu.shape or not bool(torch.isfinite(mu).all()):
                raise ValueError("offset shape or values invalid")
            z = base - mu
            stored = z.to(dtype)
            if not bool(torch.isfinite(stored).all()):
                raise ValueError("zero point exceeds storage precision")
            diff = stored.float() - z
            err += float(diff.double().square().sum())
            norm += float(mu.double().square().sum())
            max_err = max(max_err, float(diff.abs().max()))
            payload[name + ".zeros"] = stored.contiguous()
    out.parent.mkdir(parents=True, exist_ok=True)
    base_sha = digest(model)
    save_file(
        payload,
        str(out),
        metadata={
            "base_sha256": base_sha,
            "format": "fractional-zero-v1",
            "bits": str(bits),
            "precision": precision,
        },
    )
    return {
        "base_sha256": base_sha,
        "payload_sha256": digest(out),
        "layers": len(payload),
        "bytes": out.stat().st_size,
        "source_offset_bytes": offsets.stat().st_size,
        "max_zero_rounding_error": max_err,
        "relative_mu_rounding_l2": (err / norm) ** 0.5 if norm else 0.0,
        "precision": precision,
    }


def install(
    model: nn.Module, base: Path, payload: Path, layer_type: type[nn.Module]
) -> list[PackedFloatZeroLinear]:

    modules = [(n, m) for n, m in model.named_modules() if isinstance(m, layer_type)]
    with safe_open(payload, framework="pt") as h:
        meta = h.metadata() or {}
        if (
            meta.get("base_sha256") != digest(base / "model.safetensors")
            or meta.get("format") != "fractional-zero-v1"
        ):
            raise ValueError("payload does not match base checkpoint")
        if set(h.keys()) != {name + ".zeros" for name, _ in modules} or not modules:
            raise ValueError("payload coverage mismatch")
        replacements = []
        for name, old in modules:
            if old.adapter is not None or old._forward_hooks or old.bits != int(meta["bits"]):
                raise ValueError(f"incompatible quantized layer: {name}")
            z = h.get_tensor(name + ".zeros").to(old.qweight.device)
            layer = PackedFloatZeroLinear(
                old.qweight, old.scales, z, old.g_idx, old.bits, old.bias
            ).eval()
            replacements.append((name, layer))
        for name, layer in replacements:
            parent, _, child = name.rpartition(".")
            setattr(model.get_submodule(parent), child, layer)
    return [layer for _, layer in replacements]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    a = p.parse_args()
    if a.out.with_suffix(".json").exists() or a.out.suffix != ".safetensors":
        p.error("use a new .safetensors path and unused .json sidecar")
    result = export(a.source, a.out, a.precision)
    a.out.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
