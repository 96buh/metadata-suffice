from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from lota_experiments.grouping.offset import GroupOffset
from lota_experiments.runner import CausalLM
from lota_experiments.runner.__main__ import assignments, gains, loss_sum, optimize
from lota_experiments.runner.data import Example, collate, numeric_correct


class Decoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.tokens = nn.Embedding(5, 4)
        self.projection = nn.Linear(4, 4)

    def forward(
        self, input_ids: Tensor, attention_mask: Tensor, use_cache: bool
    ) -> SimpleNamespace:
        assert not use_cache
        hidden = self.tokens(input_ids) * attention_mask.unsqueeze(-1)
        return SimpleNamespace(last_hidden_state=self.projection(hidden))


def test_offset_training_on_cpu() -> None:
    torch.manual_seed(42)
    model = CausalLM()
    model.model = Decoder()
    model.lm_head = nn.Linear(4, 5)
    model.requires_grad_(False)
    frozen = [(p, p.clone()) for p in model.parameters()]
    layer = model.get_submodule("model.projection")
    ids = torch.tensor([0, 1, 0, 1])
    layer.register_buffer("g_idx", ids)
    row = Example(5, [1, 2], [3], "a")
    batch = collate([row], 0, ids.device)
    assert batch["labels"].tolist() == [[-100] * 7 + [3]]
    assert batch["attention_mask"].tolist() == [[0] * 5 + [1, 1, 1]]
    gain = gains(model, {"test": layer}, {"test": ids}, [batch])["test"]
    assert gain.shape == (2,) and torch.isfinite(gain).all()
    offset = GroupOffset(ids, torch.ones(4))
    layer.add_module("study_adapter", offset)
    layer.register_forward_hook(offset.add)
    initial = float(loss_sum(model, batch).detach())
    history = optimize(model, [row] * 32, [row], 0, 0.01, 1)
    assert history[0]["tokens"] == 32
    assert history[0]["monitor_ce"] < initial
    assert torch.count_nonzero(offset.mu)
    assert all(torch.equal(param, copy) for param, copy in frozen)


def test_archived_maps_match_checkpoint() -> None:
    path = Path(__file__).resolve().parents[1] / "results/grouping/maps.npz"
    layers = {}
    with np.load(path, allow_pickle=False) as maps:
        for key in maps.files:
            if key.startswith("original/"):
                layer = nn.Module()
                layer.register_buffer("g_idx", torch.from_numpy(maps[key]))
                layers[key.removeprefix("original/")] = layer
    fixed = assignments(path, "gsm8k", "fixed", layers, True)
    anneal = assignments(path, "gsm8k", "anneal", layers, True)
    assert all(torch.equal(fixed[k], anneal[k]) for k in fixed)
    pilot = assignments(path, "viggo", "random", layers, True)
    for name, labels in pilot.items():
        assert torch.all(torch.bincount(labels) == 64)
        assert not torch.equal(labels, layers[name].get_buffer("g_idx"))
    next(iter(layers.values())).get_buffer("g_idx").zero_()
    with pytest.raises(ValueError, match="Unexpected GPTQ map"):
        assignments(path, "viggo", "original", layers, True)


def test_last_number_scoring() -> None:
    assert numeric_correct("Intermediate 1.2. #### answer -2,500.00", "#### -2500")
    assert not numeric_correct("Intermediate 12. #### unknown", "#### 12")
    assert not numeric_correct("12. Then 13", "#### 12")
