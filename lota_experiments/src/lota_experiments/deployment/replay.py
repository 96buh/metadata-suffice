from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from lota_experiments.deployment.config import write_gptq_config
from lota_experiments.digest import digest


def apply(source: Path, payload: Path, out: Path) -> str:
    source, out = source.resolve(), out.resolve()
    if out.exists() or out.is_relative_to(source):
        raise ValueError("output must be new and outside source")
    model = source / "model.safetensors"
    config = json.loads((source / "quantize_config.json").read_text())
    if config["checkpoint_format"] not in ("gptq", "gptq_v2") or config["bits"] not in (2, 4):
        raise ValueError("unsupported format")
    with safe_open(payload, framework="pt") as p, safe_open(model, framework="pt") as h:
        meta = p.metadata() or {}
        if meta.get("base_sha256") != digest(model) or meta.get("checkpoint_format") != "gptq_v2":
            raise ValueError("metadata payload does not match base")
        keys = h.keys()
        expected = {k for k in keys if k.endswith((".qzeros", ".scales"))}
        if set(p.keys()) != expected:
            raise ValueError("incomplete or unexpected metadata keys")
        tensors = {}
        for k in keys:
            old = h.get_tensor(k)
            new = p.get_tensor(k) if k in expected else old
            if new.shape != old.shape or new.dtype != old.dtype:
                raise ValueError(f"shape or dtype mismatch: {k}")
            if k.endswith(".scales") and not bool((torch.isfinite(new) & (new > 0)).all()):
                raise ValueError(f"invalid scale: {k}")
            tensors[k] = new
        write_gptq_config(source, out, config)
        save_file(tensors, str(out / model.name), metadata=h.metadata())
    return digest(out / model.name)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--payload", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(apply(a.source, a.payload, a.out))


if __name__ == "__main__":
    main()
