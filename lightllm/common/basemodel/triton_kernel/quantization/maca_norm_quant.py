"""MetaX BF16 残差、RMSNorm 与 INT8 行量化融合。"""
import torch
import triton
import triton.language as tl

from .c500_int8_quant import _to_symmetric_int8


def supports_rmsnorm_quant_width(width: int) -> bool:
    # 每组 32 个线程，每个线程处理 8 个特征。
    return 1024 <= width <= 8192 and width % 256 == 0


@triton.jit
def _sum_squares(x, BLOCK: tl.constexpr):
    # 按 FlashInfer 布局，每个线程处理 8 个连续的 BF16 特征。
    even, odd = tl.split(tl.reshape(x, (BLOCK // 8, 2, 2, 2)))
    p0, p2 = tl.split(even)
    p1, p3 = tl.split(odd)
    x0, x4 = tl.split(p0)
    x1, x5 = tl.split(p1)
    x2, x6 = tl.split(p2)
    x3, x7 = tl.split(p3)
    lane = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 + x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7
    # 先合并相距 16 的线程，保持 FlashInfer 的归约顺序。
    groups = tl.reshape(lane, (BLOCK // 256, 2, 16))
    low, high = tl.split(tl.permute(groups, (0, 2, 1)))
    return tl.sum(tl.sum(low + high, axis=1), axis=0)


@triton.jit
def _rmsnorm_quant(X, Delta, Weight, Quant, Scale, eps, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    offset = row * WIDTH + col
    mask = col < WIDTH
    x = tl.load(X + offset, mask, 0.0)
    if Delta is not None:
        x = (x + tl.load(Delta + offset, mask, 0.0)).to(tl.bfloat16)
        tl.store(X + offset, x, mask)
    x = x.to(tl.float32)
    w = tl.load(Weight + col, mask, 0.0).to(tl.float32)
    inv = tl.rsqrt(_sum_squares(x, BLOCK) * (1.0 / WIDTH) + eps)
    y = tl.fma(x * inv, w, -0.0).to(tl.bfloat16).to(tl.float32)
    peak = tl.max(tl.abs(y), axis=0)
    tl.store(Quant + offset, _to_symmetric_int8(y, peak), mask)
    tl.store(Scale + row, tl.div_rn(peak, 127.0))


def quantize_rmsnorm(x, weight, eps, delta=None):
    """逐行量化归一化结果，传入 delta 时原地更新残差 x。"""
    assert x.ndim == 2 and x.dtype == torch.bfloat16 and x.is_contiguous()
    rows, width = x.shape
    assert supports_rmsnorm_quant_width(width)
    assert weight.shape == (width,) and weight.is_contiguous()
    assert delta is None or (delta.numel() == x.numel() and delta.dtype == x.dtype and delta.is_contiguous())
    q = torch.empty_like(x, dtype=torch.int8)
    scales = torch.empty((rows, 1), device=x.device, dtype=torch.float32)
    block = triton.next_power_of_2(width)
    _rmsnorm_quant[(rows,)](x, delta, weight, q, scales, eps, width, block, num_warps=max(2, block // 1024))
    return q, scales
