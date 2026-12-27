import math
from typing import Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from lightllm.common.basemodel.triton_kernel.post_process.c500_sampling import topk_decode_probs
from lightllm.platform.base.sampling import register_sampling_op
from lightllm.server.router.model_infer.mode_backend.generic_post_process import (
    _random_sample,
    _sample_compact_topk,
    top_p_top_k_sample_triton,
)
from .cuda_like import greedy_sample as torch_greedy_sample

MAX_COMPACT_TOP_K = 32


@register_sampling_op("corex", sampling_backend="triton")
def top_p_top_k_sample(
    probs: torch.Tensor,
    top_ps: torch.Tensor,
    top_ks: torch.Tensor,
    generators: Sequence[Optional[torch.Generator]] | None = None,
    max_top_k: int | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    _, vocab_size = probs.shape
    # 推理时已分流全贪心批次。直接调用未提供最大 k 或输入非连续时，沿用全量排序的随机数顺序。
    if (
        max_top_k is not None
        and max_top_k <= MAX_COMPACT_TOP_K
        and vocab_size >= 4096
        and probs.dtype == torch.float32
        and probs.is_contiguous()
    ):
        # top-p 使用全词表 softmax 的原始概率，截取前缀后不能重新归一化。
        values, ids = topk_decode_probs(probs, max_top_k, stable=True)
        return _sample_prefix(values, ids, vocab_size, top_ps, top_ks, generators)

    return top_p_top_k_sample_triton(
        probs=probs, top_ps=top_ps, top_ks=top_ks, generators=generators, max_top_k=max_top_k
    )


def min_split_topk_rows(sampling_backend, tp, vocab_size):
    # MR-V100 实测，小词表的按行交换收益不稳定，其他通信规模沿用完整收集。
    if sampling_backend != "triton" or tp not in (2, 4) or vocab_size < 65536:
        return math.inf
    # 完整收集时每卡接收约 17 MiB 的半精度 logits 后，按行交换能抵消额外的通信开销。
    remote_bytes_per_row = 2 * (vocab_size - vocab_size // tp)
    return triton.cdiv(17 << 20, remote_bytes_per_row)


def _upload(key, data, dtype, device):
    from lightllm.server.router.model_infer.pin_mem_manager import g_pin_mem_manager

    return g_pin_mem_manager.gen_from_list(key, data, dtype).to(device=device, non_blocking=True)


def _scale_logits(logits, params, *, out=None):
    temperatures = [p.temperature for p in params]
    if all(t == 1.0 for t in temperatures):
        return logits
    scales = _upload("temperatures", temperatures, torch.float32, logits.device)
    return torch.div(logits, scales[:, None], out=out)


def sharded_topk_sample(local_logits, group, reqs, max_top_k):
    """交换词表分片以拼出完整的行，随后只收集排序后的前缀。"""
    rows, width = local_logits.shape
    world = dist.get_world_size(group)
    local_rows = rows // world
    shards = torch.empty_like(local_logits)
    dist.all_to_all_single(shards, local_logits, group=group)
    # 源进程编号即词表分片索引。恢复行顺序时一并转换数据类型。
    logits = torch.empty((local_rows, world, width), device=shards.device, dtype=torch.float32)
    logits.copy_(shards.view(world, local_rows, width).transpose(0, 1))
    logits = logits.view(local_rows, -1)

    params = [req.sampling_param.shm_param for req in reqs]
    start = dist.get_rank(group) * local_rows
    _scale_logits(logits, params[start : start + local_rows], out=logits)
    probs = torch.softmax(logits, dim=-1)
    values, ids = topk_decode_probs(probs, max_top_k, stable=True)
    # ID 按 int32 原始位传输，避免大词表的整数精度损失。
    # 生成随机数前，每个进程都要恢复原始请求顺序。
    local = torch.stack((values, ids.int().view(torch.float32)), dim=1)
    prefixes = local.new_empty((rows, 2, max_top_k))
    dist.all_gather_into_tensor(prefixes, local, group=group)
    top_ps = _upload("top_ps", [p.top_p for p in params], torch.float32, logits.device)
    top_ks = _upload("top_ks", [p.top_k for p in params], torch.int32, logits.device)
    generators = [req.generator for req in reqs]
    return _sample_prefix(
        prefixes[:, 0].contiguous(),
        prefixes[:, 1].view(torch.int32).long(),
        world * width,
        top_ps,
        top_ks,
        generators if any(g is not None for g in generators) else None,
    )


def _sample_prefix(values, ids, vocab_size, top_ps, top_ks, generators):
    rank = torch.arange(values.shape[1], device=values.device)
    outside_p = values.cumsum(dim=-1) - values > top_ps.view(-1, 1)
    values.masked_fill_(outside_p | (rank >= top_ks.view(-1, 1)), 0.0)

    # 消耗的随机数及其顺序必须与全词表采样一致，
    # 包括连续多行共用同一个请求的随机数生成器的情况。
    if generators is None:
        index = _sample_compact_topk(values, vocab_size)
    else:
        index = _random_sample(values, generators, vocab_size=vocab_size).view(-1, 1)
    return ids.gather(1, index).view(-1), values.gather(1, index).log().view(-1)


@triton.jit
def _partial_max(X, Scores, Ids, Sums, stride_row, stride_col, V: tl.constexpr, N: tl.constexpr, B: tl.constexpr):
    row, part = tl.program_id(0), tl.program_id(1)
    idx = part * B + tl.arange(0, B)
    x = tl.load(X + row * stride_row + idx * stride_col, idx < V, -float("inf"))
    # argmax 优先选中第一个 NaN，否则选中第一个最大 logit。
    nan = x != x
    peak = tl.max(x, 0)
    # 为 NaN 预留 [0, V) 区间，使第二次取最小值时优先选中 NaN。
    first = tl.min(tl.where(nan, idx, tl.where(x == peak, idx + V, 3 * V)), 0)
    off = row * N + part
    tl.store(Ids + off, first)
    tl.store(Scores + off, peak)
    if Sums is not None:
        shift = tl.where(peak == -float("inf"), 0., peak)
        tl.store(Sums + off, tl.sum(tl.exp(x - shift), 0))


@triton.jit
def _finish_max(Scores, Ids, Sums, Output, Logprobs, V: tl.constexpr, N: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.arange(0, B)
    off = row * N + idx
    x = tl.load(Scores + off, idx < N, -float("inf"))
    ids = tl.load(Ids + off, idx < N, 3 * V)
    best = tl.max(x, 0)
    first = tl.min(tl.where((ids < V) | (x == best), ids, 3 * V), 0)
    tl.store(Output + row, tl.where(first < V, first, first - V))
    if Sums is not None:
        sums = tl.load(Sums + off, idx < N, 0.)
        total = tl.sum(sums * tl.exp(x - best), 0)
        tl.store(Logprobs + row, -tl.log(total))


@register_sampling_op("corex")
def greedy_sample(
    *, logits: torch.Tensor, return_logprobs: bool
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    # 小批次时，将词表维度的归约分摊到多个 Triton 程序中。
    # 草稿生成只需要索引，主模型验证还需要对应的对数概率。
    # 24 个请求各有 3 个草稿 token 时，一次需要验证 96 行。
    rows, vocab = logits.shape
    if logits.dtype != torch.float32 or not 0 < rows <= 128 or not 8192 <= vocab <= 1048576:
        return torch_greedy_sample(logits=logits, return_logprobs=return_logprobs)

    block = 1024
    parts = triton.cdiv(vocab, block)
    scores = logits.new_empty((rows, parts))
    ids = logits.new_empty((rows, parts), dtype=torch.int32)
    sums = logprobs = None
    if return_logprobs:
        sums = torch.empty_like(scores)
        logprobs = logits.new_empty(rows)
    out = logits.new_empty(rows, dtype=torch.long)
    _partial_max[(rows, parts)](logits, scores, ids, sums, *logits.stride(), vocab, parts, block, num_warps=1)
    _finish_max[(rows,)](scores, ids, sums, out, logprobs, vocab, parts, triton.next_power_of_2(parts), num_warps=2)
    return out, logprobs


@triton.jit(do_not_specialize=["rows"])
def _pack_shard_max(logits, ids, logprobs, out, rows, stride, col_stride, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = row < rows
    idx = tl.load(ids + row, valid, 0)
    # 重新读取选中的 logit 以保留 NaN，分片内 ID 按 int32 原始位传输。
    score = tl.load(logits + row * stride + idx * col_stride, valid, 0.0)
    tl.store(out + row * WIDTH, score, valid)
    tl.store(out + row * WIDTH + 1, idx.to(tl.int32).to(tl.float32, bitcast=True), valid)
    if logprobs is not None:
        tl.store(out + row * WIDTH + 2, tl.load(logprobs + row, valid, 0.0), valid)


@triton.jit(do_not_specialize=["rows"])
def _merge_shard_max(
    candidates, tokens, logprobs, rows, vocab, WORLD: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = row < rows
    best = tl.load(candidates + row * WIDTH, valid, 0.0)
    winner = tl.zeros((BLOCK,), tl.int32)
    # 相同值按进程编号决定先后顺序，多个 NaN 也按此规则处理。
    for rank in tl.static_range(1, WORLD):
        score = tl.load(candidates + (rank * rows + row) * WIDTH, valid, 0.0)
        take = (score > best) | ((score != score) & (best == best))
        best = tl.where(take, score, best)
        winner = tl.where(take, rank, winner)
    idx = tl.load(candidates + (winner * rows + row) * WIDTH + 1, valid, 0.0)
    tl.store(tokens + row, winner.to(tl.int64) * vocab + idx.to(tl.int32, bitcast=True), valid)
    if logprobs is not None:
        # 每个分片的局部对数概率为 max_i - log(Z_i)。若整个分片都被屏蔽，
        # 即使局部对数概率为 NaN，该分片贡献的概率质量也为零。
        mass = tl.zeros((BLOCK,), tl.float32)
        for rank in tl.static_range(WORLD):
            ptr = candidates + (rank * rows + row) * WIDTH
            score = tl.load(ptr, valid, 0.0)
            local_logprob = tl.load(ptr + 2, valid, 0.0)
            shifted = score - best - local_logprob
            mass += tl.where(score == -float("inf"), 0.0, tl.exp(shifted))
        tl.store(logprobs + row, tl.where(mass == 0, float("nan"), -tl.log(mass)), valid)


def sharded_greedy_sample(logits: torch.Tensor, world_size: int, group, *, return_logprobs: bool, reqs=None):
    """在等大且连续的词表分片上执行分布式贪心采样。"""
    from lightllm.distributed.communication_op import all_gather_into_tensor

    # 主模型按验证行缩放，局部概率和跨卡归并使用同一份分数。保留计算图的原始输出。
    if reqs is not None:
        logits = _scale_logits(logits, (req.sampling_param.shm_param for req in reqs))
    rows, width = logits.shape
    ids, logprobs = greedy_sample(logits=logits, return_logprobs=return_logprobs)
    fields = 3 if return_logprobs else 2
    local = logits.new_empty((rows, fields), dtype=torch.float32)
    grid = (triton.cdiv(rows, 128),)
    _pack_shard_max[grid](logits, ids, logprobs, local, rows, *logits.stride(), fields, 128, num_warps=1)
    candidates = local.new_empty((world_size * rows, fields))
    all_gather_into_tensor(candidates, local, group=group)
    tokens = torch.empty_like(ids)
    global_logprobs = local.new_empty(rows) if return_logprobs else None
    _merge_shard_max[grid](candidates, tokens, global_logprobs, rows, width, world_size, fields, 128, num_warps=1)
    return tokens, global_logprobs
