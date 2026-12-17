import torch
import torch.distributed as dist
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["T"])
def _tile_max(X, Partial, V: tl.constexpr, T, BV: tl.constexpr, BT: tl.constexpr):
    v = tl.program_id(0) * BV + tl.arange(0, BV)
    t = tl.program_id(1) * BT + tl.arange(0, BT)
    x = tl.load(X + v[:, None] * T + t[None, :], (v[:, None] < V) & (t[None, :] < T), other=-float("inf"))

    # 按 torch.argmax 处理正负零和 NaN，低 16 位保证同分时选最小 ID。
    raw = x.to(tl.int16, bitcast=True).to(tl.int32)
    mag = raw & 0x7FFF
    score = tl.where(mag > 0x7F80, 0x7FFF, tl.where(raw < 0, -mag, mag))
    best = tl.max(score * 65536 + (65535 - v[:, None]), axis=0)
    tl.store(Partial + tl.program_id(0) * T + t, best, t < T)


@triton.jit(do_not_specialize=["T"])
def _shard_max(Partial, Keys, start, N: tl.constexpr, T, BN: tl.constexpr, BT: tl.constexpr):
    i = tl.arange(0, BN)
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    x = tl.load(Partial + i[:, None] * T + t[None, :], (i[:, None] < N) & (t[None, :] < T), other=-2147483648)
    best = tl.max(x, axis=0)
    token = start + 65535 - (best & 65535)
    # 用有符号的 int64 跨卡取最大值，低位保留全局 ID。
    key = ((best >> 16).to(tl.int64) << 32) - token
    tl.store(Keys + t, tl.where(t < T, key, 0))


def draft_argmax(logits, vocab_start, comm):
    """从连续的 BF16 词表分片中选出全局贪心 token ID。"""
    v, t = logits.shape
    assert logits.is_contiguous() and logits.dtype == torch.bfloat16 and 0 < v <= 65536
    n = triton.cdiv(v, 256)
    partial = torch.empty((n, t), device=logits.device, dtype=torch.int32)
    # 归约按整块对齐，末块的补位不参与输出。
    block = 32
    blocks = triton.cdiv(t, block)
    keys = torch.empty(blocks * block, device=logits.device, dtype=torch.int64)
    _tile_max[(n, triton.cdiv(t, 16))](logits, partial, v, t, 256, 16)
    _shard_max[(blocks,)](partial, keys, vocab_start, n, t, triton.next_power_of_2(n), block)
    comm.all_reduce(keys, op=dist.ReduceOp.MAX, inplace=True)
    return (-keys[:t]) & 0xFFFFFFFF
