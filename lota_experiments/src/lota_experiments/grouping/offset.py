from __future__ import annotations

import torch
from torch import Tensor, nn


class GroupOffset(nn.Module):
    def __init__(self, groups: Tensor, unit: Tensor) -> None:
        super().__init__()
        if (
            groups.ndim != 1
            or not groups.numel()
            or groups.dtype not in (torch.uint8, torch.int16, torch.int32, torch.int64)
        ):
            raise ValueError("Expected one integer group ID per input")
        if groups.min() < 0 or groups.max().item() >= len(groups):
            raise ValueError("Out-of-range group ID")
        if (
            unit.ndim != 1
            or not unit.numel()
            or not torch.isfinite(unit).all()
            or (unit <= 0).any()
        ):
            raise ValueError("Expected positive units per output")
        ids = groups.to(device=unit.device, dtype=torch.long)
        counts = torch.bincount(ids)
        if counts.min() == 0:
            raise ValueError("Empty group")
        self.register_buffer("membership", nn.functional.one_hot(ids).to(torch.bfloat16))
        self.register_buffer("unit", unit.detach().float().clone())
        self.mu = nn.Parameter(
            torch.zeros(len(counts), len(unit), device=unit.device, dtype=torch.float32)
        )

    def forward(self, x: Tensor) -> Tensor:
        pooled = x @ self.membership.to(x.dtype)
        return pooled @ (self.mu * self.unit).to(x.dtype)

    def add(self, _layer: nn.Module, inputs: tuple[Tensor, ...], output: Tensor) -> Tensor:
        return output + self(inputs[0]).to(output.dtype)
