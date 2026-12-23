from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

import torch
from torch import Tensor

from lota_experiments.runner import Tokenizer


@dataclass(frozen=True)
class Example:
    row_id: int
    prompt: list[int]
    reply: list[int]
    answer: str


def encode(tok: Tokenizer, row_id: int, prompt: str, answer: str) -> Example:
    user = {"role": "user", "content": prompt}
    prefix = tok.apply_chat_template(
        [user], tokenize=True, add_generation_prompt=True, enable_thinking=False
    )
    full = tok.apply_chat_template(
        [user, {"role": "assistant", "content": answer}],
        tokenize=True,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    if full[: len(prefix)] != prefix or len(full) == len(prefix):
        raise ValueError("Unexpected Qwen3 chat template")
    return Example(row_id, prefix, full[len(prefix) :], answer)


def examples(
    source: Path, task: str, split: dict[str, list[int]], tok: Tokenizer
) -> tuple[list[Example], list[Example], list[Example]]:
    digest = hashlib.sha256()
    datasets = import_module("datasets")
    if task == "boolq":
        train = validation = datasets.load_dataset("google/boolq", split="train")
        if len(train) != 9427:
            raise ValueError("Unexpected BoolQ train split")
    else:
        common = import_module("common")
        train = datasets.load_from_disk(str(source / "data" / common.TRAIN_REDIRECT[task]))
        validation = datasets.load_from_disk(str(source / "data" / common.VAL_DIR[task]))
    template = import_module("evalGSV").VIGGO_PROMPT

    def read(key: str) -> list[Example]:
        dataset = train if key == "train" else validation
        result = []
        for idx in split[key]:
            row = dataset[idx]
            if task == "boolq":
                digest.update(
                    f"{idx}\n{row['passage']}\n{row['question']}\n{row['answer']}\n".encode()
                )
                prompt = (
                    "Answer the question using the passage. Reply with only Yes or No."
                    f"\n\nPassage: {row['passage']}\nQuestion: {row['question']}\nAnswer:"
                )
                answer = "Yes" if row["answer"] else "No"
            elif task == "viggo":
                prompt = template.format(target=row["target"])
                answer = row["meaning_representation"]
            else:
                prompt, answer = row["question"], row["answer"]
            result.append(encode(tok, idx, prompt, answer))
        return result

    rows = read("train"), read("monitor"), read("evaluation")
    expected = "304be92174504a32ccb345e0b443a04ff524e2dbec9d5470b40edfbd49b47a7c"
    if task == "boolq" and digest.hexdigest() != expected:
        raise ValueError("BoolQ content or row order differs from the archived split")
    return rows


def collate(
    rows: list[Example], pad: int, device: torch.device, prompt_only: bool = False
) -> dict[str, Tensor]:
    seq = [r.prompt if prompt_only else r.prompt + r.reply for r in rows]
    size = ((max(map(len, seq)) + 7) // 8) * 8
    batch = {
        "input_ids": torch.tensor([[pad] * (size - len(s)) + s for s in seq], device=device),
        "attention_mask": torch.tensor(
            [[0] * (size - len(s)) + [1] * len(s) for s in seq], device=device
        ),
    }
    if not prompt_only:
        batch["labels"] = torch.tensor(
            [[-100] * (size - len(r.reply)) + r.reply for r in rows], device=device
        )
    return batch


def numeric_correct(pred: str, answer: str) -> bool:
    nums = re.findall(r"-?\d[\d,]*\.?\d*", pred.split("####")[-1])
    if not nums:
        return False
    try:
        return float(nums[-1].replace(",", "")) == float(answer.split("####")[-1].replace(",", ""))
    except ValueError:
        return False
