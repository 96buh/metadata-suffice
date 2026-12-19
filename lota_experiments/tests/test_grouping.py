from __future__ import annotations

from itertools import product

import numpy as np
import pytest
import torch
from torch import nn

from lota_experiments.grouping.diagnostics import can_fold, output_diagnostic, projected_offsets
from lota_experiments.grouping.offset import GroupOffset
from lota_experiments.grouping.rank import allocate, optimum, repartition
from lota_experiments.grouping.search import direction_groups, projection_energy, search


def residual(grad: np.ndarray, h: np.ndarray, groups: np.ndarray) -> float:
    membership = groups[:, None] == np.unique(groups)
    design = np.sqrt(h[:, None]) * membership
    target = grad / np.sqrt(h[:, None])
    fitted, *_ = np.linalg.lstsq(design, target, rcond=None)
    return float(np.linalg.norm(target - design @ fitted) ** 2)


def test_recovers_misaligned_weighted_partition() -> None:
    original = np.repeat([0, 1], 16)
    target = original.copy()
    target[[1, 7, 18, 28]] = [1, 1, 0, 0]
    h = np.linspace(0.1, 3, len(target))
    grad = np.array([[-2.0, 2.5], [1.0, -3.0]])[target] * h[:, None]
    labels = search(grad, h, original, 42, 2000)
    assert residual(grad, h, original) > 0
    for method in ("kmeans", "anneal"):
        assert residual(grad, h, labels[method]) < 1e-20


@pytest.mark.parametrize("seed", [0, 3, 7, 21])
def test_shape_and_monotonicity(seed: int) -> None:
    rng = np.random.default_rng(seed)
    original = rng.permutation(np.repeat(range(4), [8, 18, 9, 25])).astype(np.int32)
    grad = rng.normal(size=(60, 9)).astype(np.float32)
    h = rng.lognormal(size=60)
    labels = search(grad, h, original, seed, 500)
    repeated = search(grad, h, original, seed, 500)
    assert set(labels) == {"original", "random", "kmeans", "anneal"}
    np.testing.assert_array_equal(labels["original"], original)
    np.testing.assert_array_equal(np.bincount(labels["random"]), np.bincount(original))
    for method, ids in labels.items():
        np.testing.assert_array_equal(ids, repeated[method])
        assert len(np.bincount(ids)) == 4
        assert np.bincount(ids).min() >= 8
        assert ids.dtype == np.int64
    baseline = residual(grad, h, original)
    for method in ("anneal", "kmeans"):
        assert residual(grad, h, labels[method]) <= baseline + 1e-10


def test_annealing_can_escape_identical_centroids() -> None:
    original = np.array([0, 0, 1, 1])
    h = np.ones(4)
    grad = np.array([[1], [-1], [1], [-1]])
    labels = search(grad, h, original, 43, 50)
    assert residual(grad, h, labels["kmeans"]) == pytest.approx(4)
    assert residual(grad, h, labels["anneal"]) < 1e-20


def test_zero_gradient_and_zero_iterations() -> None:
    original = np.array([0, 1, 0, 1])
    for grad, iterations in [(np.zeros((4, 3)), 20), (np.arange(8).reshape(4, 2), 0)]:
        result = search(grad, np.ones(4), original, 0, iterations)
        np.testing.assert_array_equal(result["anneal"], original)


def test_invalid_inputs() -> None:
    h = np.ones(4)
    grad = np.ones((4, 3))
    original = np.arange(4)
    for invalid in (h * 0, h * np.nan, h[1:], -h):
        with pytest.raises(ValueError):
            search(grad, invalid, original, 0, 50)
    for labels in (original.astype(float), original - 1, np.array([0, 2, 2, 2])):
        with pytest.raises(ValueError):
            search(grad, h, labels, 0, 50)
    with pytest.raises(ValueError):
        search(grad, h, original, 0, -1)


def test_weighted_budget_and_reference() -> None:
    weights = np.array([2, 1, 1])
    scores = np.array([[0, 10, 18], [8, 10, 11], [9, 10, 11]])
    feasible = [s for s in product((-1, 0, 1), repeat=3) if weights @ s == 0]
    expected = max(sum(scores[i, v + 1] for i, v in enumerate(state)) for state in feasible)
    assert optimum(weights, scores) == expected
    state = allocate(weights, scores, iterations=1000)
    assert np.array_equal(state, [1, -1, -1])
    assert weights @ state == 0
    assert not allocate(weights, scores, iterations=0).any()


def test_repartition_respects_act_order() -> None:
    ids = np.random.default_rng(19).permutation(np.repeat(np.arange(32), 64))
    np.testing.assert_array_equal(repartition(ids, 32), ids)
    sizes = np.bincount(repartition(ids, 48))
    assert len(sizes) == 48 and sizes.min() == 42 and sizes.max() == 43
    with pytest.raises(ValueError):
        repartition(ids, 300)


def test_equal_rank_sort_and_energy() -> None:
    h = np.ones(8)
    grad = np.array([[1, -1]] * 4).reshape(-1, 1)
    labels = direction_groups(grad, h, 4)
    np.testing.assert_array_equal(labels[::2], np.repeat(labels[0], 4))
    assert labels[0] != labels[1]
    assert projection_energy(grad, h, labels) == pytest.approx(8)
    assert projection_energy(grad, h, np.arange(8) // 4) == pytest.approx(0)
    with pytest.raises(ValueError):
        direction_groups(grad, h, 3)


def test_offset_adapter_preserves_frozen_layer_and_gradients() -> None:
    layer = nn.Linear(4, 2, bias=False).requires_grad_(False)
    x = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]])
    baseline = layer(x)
    ids = torch.tensor([1, 0, 1, 0], dtype=torch.uint8)
    adapter = GroupOffset(ids, torch.tensor([1.0, 2.0]))
    handle = layer.register_forward_hook(adapter.add)
    try:
        torch.testing.assert_close(layer(x), baseline)
        layer(x).sum().backward()
        torch.testing.assert_close(adapter.mu.grad, torch.tensor([[6.0, 12.0], [4.0, 8.0]]))
        with torch.no_grad():
            adapter.mu.fill_(1.0)
        torch.testing.assert_close(layer(x), baseline + torch.tensor([10.0, 20.0]))
        assert layer.weight.grad is None
    finally:
        handle.remove()
    torch.testing.assert_close(layer(x), baseline)
    with pytest.raises(ValueError):
        GroupOffset(torch.tensor([0, 2]), torch.ones(2))


def test_correlated_inputs_change_output_scale() -> None:
    g = np.array([[1.0], [2.0]])
    ids = np.zeros(2, dtype=np.int64)
    coeff = projected_offsets(g, np.array([1.0, 2.0]), ids)
    np.testing.assert_allclose(coeff, [[-1.0]])
    x = np.ones((4, 2))
    diagonal, actual = output_diagnostic(x, ids, coeff)
    assert diagonal == pytest.approx(np.sqrt(2))
    assert actual == pytest.approx(2)
    assert output_diagnostic(x * [1, -1], ids, coeff)[1] == pytest.approx(0)


def test_foldability() -> None:
    base = np.array([0, 1, 0, 1])
    assert can_fold(base, 1 - base)
    assert can_fold(base, np.zeros_like(base))
    assert not can_fold(base, np.array([0, 0, 1, 1]))
