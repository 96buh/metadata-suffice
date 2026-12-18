import pytest
import torch

from lota_experiments.allocation.gradient import score_task_layer
from lota_experiments.allocation.scoring import recenter_mu


def test_projected_gradient_matches_explicit_directional_derivative() -> None:
    grad = torch.tensor([[0.7, -0.4], [1.2, 0.5], [-0.2, 0.1], [0.8, -0.6]])
    q = torch.tensor([[3, 1], [1, 0], [2, 3], [0, 2]])
    groups = torch.tensor([1, 0, 1, 0])
    h = torch.tensor([1.0, 2.0, 3.0, 4.0])
    s = torch.tensor([[0.6, 0.9], [0.3, 0.8]])
    mu = torch.zeros_like(s)
    for projected in (False, True):
        scores = score_task_layer("x", grad, q, s, groups, h, 2, projected=projected)
        expected = {}
        for g in range(2):
            for out in range(2):
                best = 0.0
                for i in torch.where(groups == g)[0].tolist():
                    for sign in (-1, 1):
                        if not 0 <= int(q[i, out]) + sign <= 3:
                            continue
                        idx = torch.tensor([i * q.shape[1] + out])
                        delta = torch.tensor([sign])
                        weight_change = torch.zeros_like(grad)
                        if projected:
                            weight_change += (
                                recenter_mu(mu, groups, h, idx, delta)[groups] * s[groups]
                            )
                        weight_change[i, out] += sign * s[g, out]
                        best = max(best, float(-(weight_change * grad).sum()))
                if best > 1e-6:
                    expected[g, out] = best
        assert len(scores.gains) == len(expected)
        for i, delta, gain in zip(
            scores.indices.tolist(), scores.deltas.tolist(), scores.gains.tolist(), strict=True
        ):
            inp, out = divmod(i, q.shape[1])
            assert 0 <= int(q[inp, out]) + delta <= 3
            assert gain == pytest.approx(expected[int(groups[inp]), out], abs=1e-6)


def test_zero_activation_group_is_excluded() -> None:
    result = score_task_layer(
        "x",
        torch.ones(2, 1),
        torch.ones(2, 1, dtype=torch.long),
        torch.ones(1, 1),
        torch.zeros(2, dtype=torch.long),
        torch.zeros(2),
        2,
        projected=True,
    )
    assert not result.indices.numel()
