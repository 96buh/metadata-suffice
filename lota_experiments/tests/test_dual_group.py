from __future__ import annotations

import pytest
import torch
from torch import nn

from lota_experiments.grouping.integration import temporary_layers
from lota_experiments.grouping.kernel import dual_group_linear

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton CUDA required")


@pytest.mark.parametrize("bits", [2, 4])
@pytest.mark.parametrize("v1", [True, False])
def test_zero_word_carry_and_independent_map(bits: int, v1: bool) -> None:
    factor = 32 // bits
    k = factor * 3
    x = torch.eye(k, dtype=torch.float16, device="cuda")
    word = torch.full((3, 16), -1, dtype=torch.int32, device="cuda")
    zeros = torch.full((2, 16 // factor), -1, dtype=torch.int32, device="cuda")
    scales = x.new_ones((2, 16))
    base = torch.arange(k, dtype=torch.int32, device="cuda") % 2
    groups = base.roll(1)
    offsets = x.new_ones((2, 16))
    offsets[0] = -1
    y = dual_group_linear(x, word, scales, zeros, base, groups, offsets, bits, v1=v1)
    expected = offsets[groups.long()]
    if v1:
        expected += (1 << bits) - 2
        expected[:, ::factor] += 1
    assert torch.equal(y, expected)
    groups[0] = 2
    with pytest.raises(ValueError, match="group map"):
        dual_group_linear(x, word, scales, zeros, base, groups, offsets, bits, v1=v1)


@pytest.mark.parametrize("bits", [2, 4])
def test_fractional_offsets_for_split_groups(bits: int) -> None:
    torch.manual_seed(42)
    k, n = 96, 80
    factor = 32 // bits
    q = torch.randint(1 << bits, (k, n), device="cuda", dtype=torch.int32)
    z = torch.randint(1 << bits, (3, n), device="cuda", dtype=torch.int32)
    shifts = torch.arange(0, 32, bits, device="cuda")
    words = (q.reshape(-1, factor, n).long() << shifts[:, None]).sum(1).int()
    zeros = (z.reshape(3, -1, factor).long() << shifts).sum(2).int()
    g = torch.randperm(k, device="cuda").int() % 3
    h = torch.randperm(k, device="cuda").int() % 5
    x = torch.randn(19, k, device="cuda", dtype=torch.bfloat16)
    s = torch.rand(3, n, device="cuda", dtype=torch.float16)
    b = torch.randn(5, n, device="cuda", dtype=torch.float16)
    y = dual_group_linear(x, words, s, zeros, g, h, b, bits, v1=False)
    ref = x @ ((q - z[g]).float() * s[g].float() + b[h].float()).to(x.dtype)
    torch.testing.assert_close(y, ref, rtol=0.02, atol=0.01)


def test_swap_restores_layers_after_failure() -> None:
    model = nn.Sequential(nn.Module()).eval()
    layer = model[0]
    layer.register_buffer("qweight", torch.zeros((1, 16), dtype=torch.int32, device="cuda"))
    layer.register_buffer("qzeros", torch.zeros((2, 1), dtype=torch.int32, device="cuda"))
    layer.register_buffer("g_idx", torch.arange(16, dtype=torch.int32, device="cuda") % 2)
    layer.register_buffer("scales", torch.ones((2, 16), dtype=torch.float16, device="cuda"))
    layer.register_buffer("bias", torch.ones(16, dtype=torch.float16, device="cuda"))
    ids = torch.arange(16) // 8
    offsets = torch.arange(2).float()[:, None].expand(2, 16)
    x = torch.eye(16, device="cuda", dtype=torch.float16).unsqueeze(0)
    with (
        pytest.raises(RuntimeError, match="intentional"),
        temporary_layers(model, {"0": (ids, offsets)}, bits=2),
    ):
        torch.testing.assert_close(model(x), (offsets[ids] + 1).to(x).unsqueeze(0))
        raise RuntimeError("intentional")
    assert model[0] is layer
