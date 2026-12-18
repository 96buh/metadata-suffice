import numpy as np
import pytest
import torch

from lota_experiments.allocation.patch import (
    HEADER,
    RECORD,
    apply_layer_patch,
    chosen_by_layer,
    pack_patch,
    unpack_patch,
)
from lota_experiments.allocation.scoring import (
    LayerCandidates,
    LayerSelection,
    allocate_quotas,
    recenter_mu,
    score_layer,
    select_flips,
)


def offset_loss(
    fp: torch.Tensor,
    q: torch.Tensor,
    s: torch.Tensor,
    z: torch.Tensor,
    g: torch.Tensor,
    h: torch.Tensor,
) -> float:
    error = fp - s[g] * (q - z[g])
    result = 0.0
    for group in range(s.shape[0]):
        mask = g == group
        weight = h[mask, None]
        e = error[mask]
        if weight.sum() > 0:
            mean = (e * weight).sum(0) / weight.sum()
            result += float((weight * (e - mean).square()).sum())
    return result


def test_scores_match_exhaustive_offset_refit_with_permuted_groups() -> None:
    gen = torch.Generator().manual_seed(3)
    q = torch.randint(0, 4, (12, 5), generator=gen)
    g = torch.tensor([2, 0, 1, 0, 2, 1, 2, 0, 1, 1, 2, 0])
    s = torch.rand(3, 5, generator=gen) + 0.2
    z = torch.randint(0, 4, (3, 5), generator=gen)
    fp = s[g] * (q - z[g]) + torch.randn(12, 5, generator=gen) * 1.5
    h = torch.rand(12, generator=gen)
    h[g == 2] = 0
    layer = score_layer("x", fp, q, s, z, g, h, 2)
    baseline = offset_loss(fp, q, s, z, g, h)
    expected = {}
    for group in range(3):
        for output in range(5):
            gain = 0.0
            for inp in torch.where(g == group)[0].tolist():
                for delta in (-1, 1):
                    if 0 <= int(q[inp, output]) + delta <= 3:
                        changed = q.clone()
                        changed[inp, output] += delta
                        gain = max(gain, baseline - offset_loss(fp, changed, s, z, g, h))
            if gain > 1e-5:
                expected[group, output] = gain
    assert len(layer.gains) == len(expected)
    changed = q.clone()
    for idx, sign, gain in zip(
        layer.indices.tolist(), layer.deltas.tolist(), layer.gains.tolist(), strict=True
    ):
        i, o = divmod(idx, q.shape[1])
        assert gain == pytest.approx(expected[int(g[i]), o], abs=3e-5)
        changed[i, o] += sign
    assert layer.offset_residual == pytest.approx(baseline, abs=1e-5)
    assert baseline - offset_loss(fp, changed, s, z, g, h) == pytest.approx(
        float(layer.gains.sum()), abs=3e-5
    )


def _layer(name: str, scores: list[float], damage: float) -> LayerCandidates:
    return LayerCandidates(
        name,
        50,
        damage,
        100,
        torch.arange(len(scores)),
        torch.ones(len(scores), dtype=torch.int8),
        torch.tensor(scores),
    )


def test_global_best_and_matched_budgets() -> None:
    layers = [_layer("a", [1.0, 2.0, 9.0], 10), _layer("b", [4.0, 8.0, 5.0], 1)]
    best = select_flips(layers, 3, "marginal")
    assert sum(float(s.gains.sum()) for s in best) == 22
    for method in ("uniform", "damage", "random", "marginal"):
        result = select_flips(layers, 3, method)
        assert sum(len(x.indices) for x in result) == 3
        assert sum(float(x.gains.sum()) for x in result) <= 22
    a = select_flips(layers, 3, "random", 7)
    b = select_flips(layers, 3, "random", 7)
    assert all(torch.equal(x.indices, y.indices) for x, y in zip(a, b, strict=True))


def test_quota_redistribution_and_zero_weights() -> None:
    capacities = np.array([1, 3, 20])
    for w in (np.array([100, 0, 0]), np.zeros(3), np.ones(3)):
        q = allocate_quotas(capacities, w, 13)
        assert q.sum() == 13
        assert np.all(q <= capacities)


def test_patch_roundtrip_and_packed_word_changes() -> None:
    digest = "0a" * 32
    layer = LayerSelection(
        "b", torch.tensor([0, 2, 31]), torch.tensor([1, -1, 1], dtype=torch.int8), torch.ones(3)
    )
    payload = pack_patch([layer], {"b": 32, "a": 64}, digest)
    assert len(payload) == HEADER.size + RECORD.itemsize * 3
    patch = unpack_patch(payload, digest)
    assert patch.indices.tolist() == [64, 66, 95]
    assert patch.deltas.tolist() == [1, -1, 1]
    with pytest.raises(ValueError, match="mismatch"):
        unpack_patch(payload, "1b" * 32)

    packed = torch.full((1, 2), 0x55555555, dtype=torch.int32)
    out = apply_layer_patch(packed, layer.indices, layer.deltas, 2)
    shifts = torch.arange(16)[:, None] * 2
    codes = ((out.long() >> shifts) & 3).flatten()
    expected = torch.ones(32, dtype=torch.long)
    expected[layer.indices] += layer.deltas.long()
    torch.testing.assert_close(codes, expected)
    assert torch.equal(packed, torch.full_like(packed, 0x55555555))
    with pytest.raises(ValueError, match="boundary"):
        apply_layer_patch(torch.zeros_like(packed), torch.tensor([0]), torch.tensor([-1]), 2)
    with pytest.raises(ValueError, match="duplicate"):
        apply_layer_patch(packed, torch.tensor([0, 0]), torch.tensor([1, 1]), 2)


def test_weighted_mean_preserving_offsets() -> None:
    groups = torch.tensor([1, 0, 1, 0])
    moments = torch.tensor([1.0, 2.0, 3.0, 4.0])
    mu = torch.tensor([[0.4, -0.5], [0.2, 0.7]])
    indices = torch.tensor([2, 5])
    deltas = torch.tensor([1, -1])
    new_mu = recenter_mu(mu, groups, moments, indices, deltas)
    change = (new_mu - mu)[groups].clone()
    change.flatten()[indices] += deltas.float()
    for group in (0, 1):
        torch.testing.assert_close(
            (change[groups == group] * moments[groups == group, None]).sum(0),
            torch.zeros(2),
            atol=1e-6,
            rtol=0,
        )
    layer = LayerSelection("b", indices, deltas, torch.ones(2))
    payload = pack_patch([layer], {"a": 16, "b": 8}, "0a" * 32)
    parsed = chosen_by_layer(payload, {"a": 16, "b": 8}, "0a" * 32)
    torch.testing.assert_close(parsed["b"][0], indices)
    assert parsed["b"][1].tolist() == [1, -1]
    assert not parsed["a"][0].numel()


def test_empty_patch_round_trip() -> None:
    digest = "ab" * 32
    data = pack_patch([], {"layer": 32}, digest)
    indices, deltas = chosen_by_layer(data, {"layer": 32}, digest)["layer"]
    assert indices.numel() == deltas.numel() == 0


def test_fractional_coordinate_rejected() -> None:
    indices = torch.tensor([1.5])
    deltas = torch.tensor([1])
    selection = LayerSelection("a", indices, deltas, torch.ones(1))
    with pytest.raises(ValueError, match="integer coordinates"):
        pack_patch([selection], {"a": 16}, "ab" * 32)
    with pytest.raises(ValueError, match="integer coordinates"):
        apply_layer_patch(torch.zeros((1, 1), dtype=torch.int32), indices, deltas, 2)
