from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from lota_experiments.allocation.scoring import LayerSelection

MAGIC = b"CFPATCH1"
HEADER = struct.Struct("<8s32sI")
RECORD = np.dtype([("index", "<u4"), ("delta", "i1")])


@dataclass(frozen=True)
class CodePatch:
    base_sha256: str
    indices: np.ndarray
    deltas: np.ndarray


def pack_patch(selections: list[LayerSelection], sizes: dict[str, int], base_sha256: str) -> bytes:
    offsets = {}
    total = 0
    for name, size in sorted(sizes.items()):
        if size < 0:
            raise ValueError("negative layer size")
        offsets[name] = total
        total += size
    if total > 1 << 32:
        raise ValueError("global coordinates exceed uint32 format")
    if len({item.name for item in selections}) != len(selections):
        raise ValueError("duplicate layer selection")
    indices, deltas = [], []
    for selection in selections:
        local = selection.indices.numpy()
        if local.ndim != 1 or not np.issubdtype(local.dtype, np.integer):
            raise ValueError("expected integer coordinates")
        local = local.astype(np.int64, copy=False)
        if np.any(local < 0) or np.any(local >= sizes[selection.name]):
            raise ValueError("layer coordinate out of bounds")
        delta = selection.deltas.numpy()
        if local.shape != delta.shape or not np.all(np.isin(delta, [-1, 1])):
            raise ValueError("invalid code deltas")
        indices.append(local + offsets[selection.name])
        deltas.append(delta)
    records = np.empty(sum(map(len, indices)), dtype=RECORD)
    if indices:
        records["index"] = np.concatenate(indices)
        records["delta"] = np.concatenate(deltas)
    records.sort(order="index")
    if len(records) > 1 and np.any(records["index"][1:] == records["index"][:-1]):
        raise ValueError("duplicate code coordinate")
    digest = bytes.fromhex(base_sha256)
    if len(digest) != 32:
        raise ValueError("expected SHA-256 digest")
    return HEADER.pack(MAGIC, digest, len(records)) + records.tobytes()


def unpack_patch(payload: bytes, expected_sha256: str) -> CodePatch:
    if len(payload) < HEADER.size:
        raise ValueError("truncated code patch")
    magic, digest, count = HEADER.unpack_from(payload)
    if (
        magic != MAGIC
        or digest.hex() != expected_sha256
        or len(payload) != HEADER.size + count * RECORD.itemsize
    ):
        raise ValueError("code patch format or base checkpoint mismatch")
    records = np.frombuffer(payload, dtype=RECORD, offset=HEADER.size)
    indices, deltas = records["index"].astype(np.int64), records["delta"].copy()
    if np.any(np.diff(indices) <= 0) or not np.all(np.isin(deltas, [-1, 1])):
        raise ValueError("invalid or duplicate coordinates or signs")
    return CodePatch(digest.hex(), indices, deltas)


def apply_layer_patch(packed: Tensor, indices: Tensor, deltas: Tensor, bits: int) -> Tensor:
    if bits not in (2, 4) or packed.dtype != torch.int32 or packed.ndim != 2:
        raise ValueError("pilot patch supports 2/4-bit int32 GPTQ only")
    if (
        indices.ndim != 1
        or indices.shape != deltas.shape
        or not bool(((deltas == 1) | (deltas == -1)).all())
    ):
        raise ValueError("invalid patch coordinates or deltas")
    factor, n_out = 32 // bits, packed.shape[1]
    n_in = packed.shape[0] * factor
    if indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("expected integer coordinates")
    idx = indices.to(device=packed.device, dtype=torch.long)
    delta = deltas.to(device=packed.device, dtype=torch.long)
    if bool(((idx < 0) | (idx >= n_in * n_out)).any()) or idx.unique().numel() != idx.numel():
        raise ValueError("coordinate out of bounds or duplicate")
    row, col = idx // n_out, idx % n_out
    word, shift = row // factor, (row % factor) * bits
    mask = (1 << bits) - 1
    old = (packed[word, col].long() >> shift) & mask
    new = old + delta
    if bool(((new < 0) | (new > mask)).any()):
        raise ValueError("code boundary violation")

    flat = packed.long().reshape(-1).clone()
    flat.index_add_(0, word * n_out + col, delta << shift)
    return flat.reshape(packed.shape).to(torch.int32)


def chosen_by_layer(
    payload: bytes, sizes: dict[str, int], digest: str
) -> dict[str, tuple[Tensor, Tensor]]:
    patch = unpack_patch(payload, digest)
    result = {}
    start = 0
    for name, size in sorted(sizes.items()):
        end = start + size
        left, right = np.searchsorted(patch.indices, (start, end))
        result[name] = (
            torch.from_numpy(patch.indices[left:right] - start),
            torch.from_numpy(patch.deltas[left:right]),
        )
        start = end
    if patch.indices.size and patch.indices[-1] >= start:
        raise ValueError("global index outside checkpoint")
    return result
