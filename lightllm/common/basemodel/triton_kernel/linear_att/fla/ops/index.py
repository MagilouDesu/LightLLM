# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# ruff: noqa: E501
from dataclasses import dataclass, field

import torch

import triton

from .utils import tensor_cache


@tensor_cache
def prepare_lens(cu_seqlens: torch.LongTensor) -> torch.LongTensor:
    return cu_seqlens[1:] - cu_seqlens[:-1]


@dataclass
class _ChunkLayout:
    lengths: tuple[int, ...] | None = None
    indices: dict[int, torch.Tensor] = field(default_factory=dict)


@tensor_cache
def chunk_layout(cu_seqlens: torch.LongTensor) -> _ChunkLayout:
    # 与分块索引共用同一批次的累积长度张量作为缓存键。
    return _ChunkLayout()


def prepare_chunk_indices(cu_seqlens: torch.Tensor, chunk_size: int, lengths_cpu=None) -> torch.Tensor:
    layout = chunk_layout(cu_seqlens)
    cache = layout.indices
    if chunk_size not in cache:
        if lengths_cpu is None:
            cache[chunk_size] = _build_chunk_indices(cu_seqlens, chunk_size, layout.lengths)
        else:
            # 调度器已提供各段长度，无需回读设备端的分块总数。
            pairs = [(i, j) for i, n in enumerate(lengths_cpu) for j in range(triton.cdiv(n, chunk_size))]
            indices = torch.tensor(pairs, dtype=cu_seqlens.dtype, device="cpu", pin_memory=True).view(-1, 2)
            cache[chunk_size] = indices.to(cu_seqlens.device, non_blocking=True)
    return cache[chunk_size]


def _build_chunk_indices(cu_seqlens: torch.Tensor, chunk_size: int, lengths: tuple[int, ...] | None) -> torch.Tensor:
    lens = prepare_lens(cu_seqlens)
    n_chunks = torch.div(lens + (chunk_size - 1), chunk_size, rounding_mode="floor")
    device = cu_seqlens.device
    dtype = cu_seqlens.dtype
    batch = n_chunks.numel()
    if batch == 0:
        return cu_seqlens.new_empty((0, 2))

    offsets = torch.empty(batch + 1, device=device, dtype=dtype)
    offsets[0] = 0
    torch.cumsum(n_chunks, dim=0, out=offsets[1:])

    if lengths is None:
        total = int(offsets[-1].item())
    else:
        total = sum((n + chunk_size - 1) // chunk_size for n in lengths)
    if total == 0:
        return cu_seqlens.new_empty((0, 2))

    indices = torch.arange(total, device=device, dtype=dtype)
    batch_ids = torch.searchsorted(offsets[1:], indices, right=True)
    local_ids = indices - offsets[batch_ids]
    return torch.stack((batch_ids, local_ids), dim=1)


@tensor_cache
def prepare_chunk_offsets(cu_seqlens: torch.LongTensor, chunk_size: int) -> torch.LongTensor:
    return torch.cat([cu_seqlens.new_tensor([0]), triton.cdiv(prepare_lens(cu_seqlens), chunk_size)]).cumsum(-1)
