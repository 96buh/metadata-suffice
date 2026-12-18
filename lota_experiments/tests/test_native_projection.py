from pathlib import Path

import torch

from lota_experiments.deployment.projection import code_moments, pack_zeros, project, unpack_zeros


def test_packed_zero_roundtrip() -> None:
    for bits in (2, 4):
        z = torch.arange(32).reshape(2, 16) % (1 << bits)
        assert torch.equal(unpack_zeros(pack_zeros(z, bits), bits), z)


def test_v1_word_carry_matches_runtime() -> None:
    w = torch.tensor([[-1, 0, 0x55555555]], dtype=torch.int32)
    expected = (w.long() + 0x55555555).to(torch.int32)
    assert torch.equal(unpack_zeros(w, 2, v1=True), unpack_zeros(expected, 2))


def test_act_order_moments_and_projection() -> None:
    q = (torch.arange(32).reshape(16, 2) // 3) % 4
    groups = torch.arange(16) % 2
    words = (q.long() << torch.arange(0, 32, 2)[:, None]).sum(0, keepdim=True).to(torch.int32)
    n, mean, var = code_moments(words, groups, 2, 2)
    for g in range(2):
        assert torch.allclose(mean[g], q[groups == g].float().mean(0))
        assert torch.allclose(var[g], q[groups == g].float().var(0, unbiased=False))
    s = torch.tensor([[0.1, 0.2], [0.3, 0.4]], dtype=torch.float16)
    z = torch.tensor([[1, 1], [2, 2]])
    mu = torch.tensor([[0.2, -0.1], [0.7, -0.8]])
    ns, nz, rounded, projected = project(s, z, mu, mean, var, n, 2)
    target = s.float()[groups] * (q - z[groups] + mu[groups])
    actual = ns.float()[groups] * (q - nz[groups])
    assert torch.allclose(projected.sum(), (target - actual).square().sum(), atol=1e-6)
    assert (projected <= rounded).all()
    assert (nz >= 0).all() and (nz <= 3).all()
    assert (ns > 0).all()


def test_payload_replay_and_base_binding(tmp_path: Path) -> None:
    import json

    import pytest
    from safetensors.torch import load_file, save_file

    from lota_experiments.deployment.replay import apply
    from lota_experiments.digest import digest

    base = tmp_path / "base"
    base.mkdir()
    config = {"checkpoint_format": "gptq", "bits": 2}
    (base / "quantize_config.json").write_text(json.dumps(config))
    (base / "config.json").write_text(json.dumps({"quantization_config": config}))
    tensors = {
        "layer.qweight": torch.tensor([[123]], dtype=torch.int32),
        "layer.qzeros": torch.tensor([[3]], dtype=torch.int32),
        "layer.scales": torch.ones((1, 16), dtype=torch.float16),
    }
    save_file(tensors, str(base / "model.safetensors"))
    (base / "private.log").write_text("local")
    (base / "tokenizer.json").write_text("{}")
    payload = tmp_path / "patch.safetensors"
    changed = {
        "layer.qzeros": torch.tensor([[5]], dtype=torch.int32),
        "layer.scales": torch.full((1, 16), 0.5, dtype=torch.float16),
    }
    meta = {"base_sha256": digest(base / "model.safetensors"), "checkpoint_format": "gptq_v2"}
    save_file(changed, str(payload), metadata=meta)
    out = tmp_path / "out"
    apply(base, payload, out)
    assert not (out / "private.log").exists()
    assert (out / "tokenizer.json").read_text() == "{}"
    result = load_file(out / "model.safetensors")
    assert torch.equal(result["layer.qweight"], tensors["layer.qweight"])
    for key, value in changed.items():
        assert torch.equal(result[key], value)
    assert json.loads((out / "quantize_config.json").read_text())["checkpoint_format"] == "gptq_v2"
    with pytest.raises(ValueError, match="does not match base"):
        apply(out, payload, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
