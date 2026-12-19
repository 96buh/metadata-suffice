from __future__ import annotations

from collections.abc import Generator, Mapping
from contextlib import contextmanager

import torch
from torch import Tensor, nn

from lota_experiments.grouping.kernel import dual_group_linear


class DualMapLinear(nn.Module):
    qweight: Tensor
    scales: Tensor
    qzeros: Tensor
    g_idx: Tensor
    bias: Tensor | None
    offsets: Tensor
    patch_ids: Tensor

    def __init__(self, layer: nn.Module, ids: Tensor, offsets: Tensor, bits: int) -> None:
        super().__init__()
        if bits not in (2, 4) or getattr(layer, "bits", bits) != bits:
            raise ValueError("Expected a matching 2/4-bit GPTQ layer")
        if getattr(layer, "adapter", None) is not None or layer._forward_hooks:
            raise ValueError("Remove existing adapters and hooks before swapping")
        if ids.dtype not in (torch.uint8, torch.int16, torch.int32, torch.int64):
            raise ValueError("Expected integer group labels")
        for field in ("qweight", "scales", "qzeros", "g_idx"):
            value = getattr(layer, field, None)
            if not isinstance(value, Tensor):
                raise ValueError(f"Expected a GPTQ layer with {field}")
            self.register_buffer(field, value.detach().contiguous())
        bias = getattr(layer, "bias", None)
        if bias is not None and not isinstance(bias, Tensor):
            raise ValueError("Invalid GPTQ bias")
        self.register_buffer("bias", bias)
        if (
            offsets.ndim != 2
            or ids.ndim != 1
            or not ids.numel()
            or ids.shape != self.g_idx.shape
            or ids.min() < 0
            or ids.max().item() >= len(offsets)
        ):
            raise ValueError("Patch map does not match the offsets")
        device = self.qweight.device
        values = offsets.detach().to(device=device, dtype=torch.float16).contiguous()
        if (
            values.ndim != 2
            or values.shape[1] != self.qweight.shape[1]
            or not values.isfinite().all()
        ):
            raise ValueError("Expected finite physical offsets [groups, outputs]")
        self.bits = bits
        self.register_buffer("patch_ids", ids.to(device=device, dtype=torch.int32).contiguous())
        self.register_buffer("offsets", values)

    @torch.no_grad()
    def forward(self, x: Tensor) -> Tensor:
        y = dual_group_linear(
            x.reshape(-1, x.shape[-1]).contiguous(),
            self.qweight,
            self.scales.half(),
            self.qzeros,
            self.g_idx,
            self.patch_ids,
            self.offsets,
            self.bits,
            v1=False,
        )
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*x.shape[:-1], y.shape[-1])


@contextmanager
def temporary_layers(
    model: nn.Module, patches: Mapping[str, tuple[Tensor, Tensor]], bits: int
) -> Generator[None, None, None]:
    if model.training or not patches:
        raise ValueError("Expected an eval model and a nonempty patch")
    originals = {name: model.get_submodule(name) for name in patches}
    replacements = {
        name: DualMapLinear(originals[name], ids, offsets, bits).eval()
        for name, (ids, offsets) in patches.items()
    }
    try:
        for name, module in replacements.items():
            model.set_submodule(name, module)
        yield
    finally:
        for name, layer in originals.items():
            model.set_submodule(name, layer)
