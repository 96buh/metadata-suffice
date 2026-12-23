from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from lota_experiments.probe import fit, measure, principal


class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(8, 4)
        self.projection = nn.Linear(4, 3)

    def forward(
        self, input_ids: Tensor, attention_mask: Tensor, *, use_cache: bool
    ) -> SimpleNamespace:
        assert attention_mask.shape == input_ids.shape and not use_cache
        return SimpleNamespace(last_hidden_state=self.projection(self.embedding(input_ids)))


def test_capture_matches_autograd() -> None:
    model = nn.Module()
    block = Block()
    head = nn.Linear(3, 8)
    model.add_module("model", block)
    model.add_module("lm_head", head)
    ids = torch.tensor([[2, 3, 4, 0]])
    mask = torch.tensor([[1, 1, 1, 0]])
    labels = torch.tensor([[-100, -100, 4, -100]])
    batch = {"input_ids": ids, "attention_mask": mask, "labels": labels}
    ce, records = measure(model, [batch], {"p": block.projection})
    grad, h = records["p"]
    assert ce == pytest.approx(
        float(
            F.cross_entropy(
                head(block.projection(block.embedding(ids)))[:, 1], labels[:, 2]
            ).detach()
        )
    )
    assert block.projection.weight.grad is not None
    np.testing.assert_allclose(grad, block.projection.weight.grad.T.numpy())
    np.testing.assert_allclose(h, block.embedding(ids)[0, :3].square().mean(0).detach().numpy())
    assert measure(model, [batch], {}) == (ce, {})
    with pytest.raises(ValueError, match="No response"):
        measure(model, [], {})


def test_projection_matches_closed_form() -> None:
    g = np.array([[1.0, 0], [2.0, 0], [3.0, 0]])
    h = np.array([1.0, 2.0, 3.0])
    coef, score = fit(g, h, np.array([0, 0, 1]))
    np.testing.assert_allclose(coef, [[-1.0, 0], [-1.0, 0]])
    left, right, top = principal(g, h, 7301)
    np.testing.assert_allclose(np.outer(left, right), coef[[0, 0, 1]])
    assert score == pytest.approx(6)
    assert top == pytest.approx(score)
