import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn

from lota_experiments.legacy.adaptation import (
    WEIGHTS,
    Offset,
    checkpoint,
    response_loss,
    score_test_set,
)


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Linear(3, 2, bias=False)
        self.projection.weight.requires_grad_(False)

    def forward(self, input_ids: Tensor, **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(logits=self.projection(input_ids))


def test_grouped_update_and_mask() -> None:
    groups = torch.tensor([1, 0, 1])
    scales = torch.tensor([[1.0, 2.0], [0.5, 0.1]])
    adapter = Offset(groups, scales)
    model = TinyModel()
    model.projection.register_forward_hook(adapter.add)
    model.add_module("offsets", adapter)
    inputs = torch.tensor([[[1.0, 2.0, 3.0], [2.0, 1.0, 3.0], [1.0, 0.0, 1.0]]])
    batch = {
        "input_ids": inputs,
        "attention_mask": torch.ones(1, 3),
        "labels": torch.tensor([[-100, -100, 0]]),
    }
    original = model.projection.weight.detach().clone()
    before = response_loss(model, batch)
    torch.testing.assert_close(before, -(inputs[0, 1] @ original.T).log_softmax(0)[0])
    before.backward()
    torch.optim.SGD([adapter.mu], lr=0.001).step()
    assert response_loss(model, batch) < before
    torch.testing.assert_close(model.projection.weight, original)
    dense = original.T + (adapter.mu * scales)[groups]
    torch.testing.assert_close(model.projection(inputs), inputs @ dense)


def test_checkpoint_preserves_codes_and_scale_precision(tmp_path: Path) -> None:
    out = tmp_path / "merged"
    codes = torch.tensor([12], dtype=torch.int32)
    save_file(
        {"layer.qweight": codes, "layer.scales": torch.ones(1, dtype=torch.float16)},
        tmp_path / WEIGHTS,
    )
    checkpoint(tmp_path, out, {"layer.scales": torch.tensor([1.5])})
    result = load_file(out / WEIGHTS)
    torch.testing.assert_close(result["layer.qweight"], codes)
    torch.testing.assert_close(result["layer.scales"], torch.tensor([1.5], dtype=torch.float16))
    with pytest.raises(FileExistsError):
        checkpoint(tmp_path, out, {})
    with pytest.raises(ValueError, match="Unknown"):
        checkpoint(tmp_path, tmp_path / "bad", {"other.scales": codes})


def test_score_split_and_numeric_answer(tmp_path: Path) -> None:
    path = tmp_path / "preds.jsonl"
    row = json.dumps({"correct": False, "pred": "It is 42", "label": "#### 42"}) + "\n"
    path.write_text(row)
    with pytest.raises(ValueError, match="Incomplete"):
        score_test_set(path, "gsm8k")
    path.write_text(row * 1319)
    assert score_test_set(path, "gsm8k") == {
        "n": 1319,
        "strict_correct": 0,
        "numeric_correct": 1319,
    }
