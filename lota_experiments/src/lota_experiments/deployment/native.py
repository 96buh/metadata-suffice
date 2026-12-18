from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from lota_experiments.deployment.config import write_gptq_config
from lota_experiments.deployment.projection import code_moments, pack_zeros, project, unpack_zeros
from lota_experiments.digest import digest


def export(source: Path, out: Path, device: str) -> dict[str, object]:
    source, out = source.resolve(), out.resolve()
    if out.exists() or out.is_relative_to(source):
        raise ValueError("output must be new and outside source")
    cfg = json.loads((source / "quantize_config.json").read_text())
    bits = cfg["bits"]
    if (
        bits not in (2, 4)
        or cfg["checkpoint_format"] not in ("gptq", "gptq_v2")
        or cfg.get("pack_dtype", "int32") != "int32"
    ):
        raise ValueError("requires 2/4-bit int32 GPTQ")
    model = source / "model.safetensors"
    offsets = source / "lota_zero_offsets.safetensors"
    tensors, patch, rows = {}, {}, []
    with safe_open(model, framework="pt") as h, safe_open(offsets, framework="pt") as u:
        keys = h.keys()
        names = [k.removesuffix(".scales") for k in keys if k.endswith(".scales")]
        if not names or {n + ".lota_zero_offset" for n in names} != set(u.keys()):
            raise ValueError("offset coverage mismatch")
        for i, name in enumerate(names):
            s = h.get_tensor(name + ".scales").to(device)
            z = unpack_zeros(
                h.get_tensor(name + ".qzeros").to(device),
                bits,
                v1=cfg["checkpoint_format"] == "gptq",
            )
            mu = u.get_tensor(name + ".lota_zero_offset").to(device)
            n, mean, var = code_moments(
                h.get_tensor(name + ".qweight").to(device),
                h.get_tensor(name + ".g_idx").to(device),
                s.shape[0],
                bits,
            )
            new_s, new_z, rounded, residual = project(s, z, mu, mean, var, n, bits)
            energy = n * (s.float() * mu).square()
            rows.append(
                {
                    "layer": name,
                    "groups": s.numel(),
                    "mu_over_half": int((mu.abs() >= 0.5).sum()),
                    "rounded_zero_changes": int(
                        ((z - mu).round().clamp(0, (1 << bits) - 1) != z).sum()
                    ),
                    "projected_zero_changes": int((new_z != z).sum()),
                    "scale_changes": int((new_s != s).sum()),
                    "update_energy": float(energy.double().sum()),
                    "rounded_error": float(rounded.double().sum()),
                    "projected_error": float(residual.double().sum()),
                }
            )
            patch[name + ".scales"] = new_s.cpu().contiguous()
            patch[name + ".qzeros"] = pack_zeros(new_z, bits).cpu().contiguous()
            if (i + 1) % 28 == 0:
                print(f"projected {i + 1}/{len(names)} layers", flush=True)
        for key in keys:
            tensors[key] = patch[key] if key in patch else h.get_tensor(key)
        out.mkdir(parents=True, exist_ok=False)
        native = out / "merged"
        write_gptq_config(source, native, cfg)
        save_file(tensors, str(native / model.name), metadata=h.metadata())
    base_hash = digest(model)
    patch_file = out / "metadata.safetensors"
    save_file(
        patch, str(patch_file), metadata={"base_sha256": base_hash, "checkpoint_format": "gptq_v2"}
    )

    with (
        safe_open(model, framework="pt") as src,
        safe_open(native / model.name, framework="pt") as dst,
        safe_open(patch_file, framework="pt") as p,
    ):
        if src.keys() != dst.keys() or set(p.keys()) != set(patch):
            raise ValueError("export key mismatch")
        keys = src.keys()
        for key in keys:
            expected = p.get_tensor(key) if key in patch else src.get_tensor(key)
            if not torch.equal(expected, dst.get_tensor(key)):
                raise ValueError(f"export tensor mismatch: {key}")
    totals = {key: sum(r[key] for r in rows) for key in rows[0] if key != "layer"}
    result: dict[str, object] = {
        "scope": "fixed-code unweighted real-valued weight projection; no training",
        "source": source.name,
        "base_sha256": base_hash,
        "offset_sha256": digest(offsets),
        "metadata_sha256": digest(patch_file),
        "exported_sha256": digest(native / model.name),
        "metadata_patch_bytes": patch_file.stat().st_size,
        "old_offset_bytes": offsets.stat().st_size,
        "nonmetadata_tensors_exact": True,
        "totals": totals,
        "layers": rows,
    }
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "layers"}, indent=2), flush=True)
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    export(a.source, a.out, a.device)


if __name__ == "__main__":
    main()
