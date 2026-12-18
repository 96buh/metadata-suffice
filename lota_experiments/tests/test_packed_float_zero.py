from pathlib import Path

import pytest
import torch

from lota_experiments.deployment.packed_linear import PackedFloatZeroLinear, dense_reference


@pytest.mark.parametrize("bits", [2, 4])
@pytest.mark.parametrize("m", [1, 8, 37])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton CUDA required")
def test_matmul(bits: int, m: int, dtype: torch.dtype) -> None:
    torch.manual_seed(42)
    k, n = 1040, 73
    factor = 32 // bits
    q = torch.randint(0, 1 << bits, (k, n), device="cuda")
    words = (
        (q.long().reshape(-1, factor, n) << torch.arange(0, 32, bits, device="cuda")[None, :, None])
        .sum(1)
        .int()
    )
    groups = torch.randperm(k, device="cuda").int() % 17
    s = (torch.rand(17, n, device="cuda") * 0.1 + 0.01).half()
    z = (torch.rand(17, n, device="cuda") * (1 << bits) - 0.2).half()
    bias = torch.rand(n, device="cuda").to(dtype)
    layer = PackedFloatZeroLinear(words, s, z, groups, bits, bias)
    x = torch.randn(1, m, k, device="cuda", dtype=dtype)
    expect = x @ dense_reference(layer, dtype) + bias
    actual = layer(x)
    error = (actual.float() - expect.float()).norm() / expect.float().norm()
    assert error < 0.004
    assert actual.shape == expect.shape
    assert set(dict(layer.named_buffers())) == {"qweight", "scales", "zeros", "g_idx", "bias"}
    assert not layer._forward_hooks


def test_serialized_fractional_zero_payload(tmp_path: Path) -> None:
    import json

    from safetensors import safe_open
    from safetensors.torch import save_file

    from lota_experiments.deployment.metadata import export
    from lota_experiments.digest import digest

    source = tmp_path / "source"
    source.mkdir()
    (source / "quantize_config.json").write_text(
        json.dumps({"bits": 2, "checkpoint_format": "gptq", "pack_dtype": "int32"})
    )
    words = torch.tensor([[0]], dtype=torch.int32)
    mu = torch.linspace(-0.2, 0.2, 16).reshape(1, 16)
    save_file({"layer.qzeros": words}, str(source / "model.safetensors"))
    save_file({"layer.lota_zero_offset": mu}, str(source / "lota_zero_offsets.safetensors"))
    out = tmp_path / "zeros.safetensors"
    info = export(source, out, "fp16")
    with safe_open(out, framework="pt") as h:
        assert torch.equal(h.get_tensor("layer.zeros"), (1 - mu).half())
        assert h.metadata()["base_sha256"] == digest(source / "model.safetensors")
    assert info["bytes"] == out.stat().st_size
    with pytest.raises(ValueError, match="new output"):
        export(source, out, "fp16")


class FixtureLinear(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bits = 2
        self.adapter = None
        self.bias = None
        self.qweight = torch.zeros((1, 16), dtype=torch.int32)
        self.g_idx = torch.zeros(16, dtype=torch.int32)
        self.scales = torch.ones((1, 16))


def test_install_checks_binding_before_replacement(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    from lota_experiments.deployment.metadata import install
    from lota_experiments.digest import digest

    model = torch.nn.Sequential(FixtureLinear())
    base = tmp_path / "model.safetensors"
    base.write_bytes(b"base")
    payload = tmp_path / "payload.safetensors"
    zeros = torch.full((1, 16), 0.25)
    save_file(
        {"0.zeros": zeros},
        str(payload),
        metadata={"base_sha256": digest(base), "format": "fractional-zero-v1", "bits": "2"},
    )
    base.write_bytes(b"different")
    with pytest.raises(ValueError, match="does not match"):
        install(model, tmp_path, payload, FixtureLinear)
    assert isinstance(model[0], FixtureLinear)
    base.write_bytes(b"base")
    layers = install(model, tmp_path, payload, FixtureLinear)
    assert model[0] is layers[0]
    assert torch.equal(layers[0].zeros, zeros)
