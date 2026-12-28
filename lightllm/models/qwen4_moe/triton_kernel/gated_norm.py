"""Qwen4 在 GDN 后执行 RMSNorm，并用打包投影中的门控分量做 sigmoid 门控。"""

import torch
import triton
import triton.language as tl

from lightllm.common.basemodel.triton_kernel.quantization.corex_int8 import quantize_bf16_row, round_bf16


@triton.jit
def _sigmoid_gated_norm(
    X,
    Z,
    W,
    OUT,
    STRIDE_X: tl.constexpr,
    STRIDE_Z: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row * STRIDE_X + col, col < DIM, 0.0).to(tl.float32)
    z_off = (row // HEADS) * STRIDE_Z + row % HEADS * DIM
    z = tl.load(Z + z_off + col, col < DIM, 0.0).to(tl.float32)
    w = tl.load(W + col, col < DIM, 0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / DIM + EPS)
    # Qwen4 在归一化后舍入一次，缩放后再舍入一次，最后应用门控。
    norm = (x * inv).to(X.dtype.element_ty).to(tl.float32)
    scaled = (norm * w).to(X.dtype.element_ty).to(tl.float32)
    tl.store(OUT + row * DIM + col, scaled * tl.sigmoid(z), col < DIM)


@triton.jit
def _quantized_gated_norm(
    X, Z, W, Q, S, SX: tl.constexpr, SZ: tl.constexpr, EPS: tl.constexpr,
    HEADS: tl.constexpr, DIM: tl.constexpr, BLOCK_HEADS: tl.constexpr,
):
    # 各头独立归一化，同一 token 的所有头共用一个缩放因子。
    # 计算绝对值最大值时，填充头按零处理。
    row = tl.program_id(0)
    head = tl.arange(0, BLOCK_HEADS)
    col = tl.arange(0, DIM)
    off = head[:, None] * DIM + col[None, :]
    valid = head[:, None] < HEADS
    x = tl.load(X + (row * HEADS + head[:, None]) * SX + col[None, :], valid, 0.0).to(tl.float32)
    z = tl.load(Z + row * SZ + off, valid, 0.0).to(tl.float32)
    w = tl.load(W + col).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 1) / DIM + EPS)
    norm = round_bf16(x * inv[:, None])
    scaled = round_bf16(norm * w[None, :])
    y = (scaled * tl.sigmoid(z)).to(tl.bfloat16)
    quantized, scale = quantize_bf16_row(tl.reshape(y, (BLOCK_HEADS * DIM,)))
    idx = tl.arange(0, BLOCK_HEADS * DIM)
    tl.store(Q + row * HEADS * DIM + idx, quantized, idx < HEADS * DIM)
    tl.store(S + row, scale)


def quantized_sigmoid_gated_norm(x, z, weight, eps):
    tokens, heads, dim = z.shape
    x = x.view(-1, dim)
    quantized = x.new_empty((tokens, heads * dim), dtype=torch.int8)
    scales = x.new_empty((tokens,), dtype=torch.float32)
    # 在 MR-V100 上，较小的网格使用更多 warp 更快。较大的网格本身已有足够的并行度，
    # 每个程序用一个 warp 即可处理 1024 个元素。
    block_heads = triton.next_power_of_2(heads)
    if tokens <= 128:
        warps = min(8, block_heads)
    elif tokens <= 512 or block_heads > 8:
        warps = 4
    else:
        warps = 1
    _quantized_gated_norm[(tokens,)](
        x, z, weight, quantized, scales, x.stride(0), z.stride(0), eps,
        heads, dim, block_heads, num_warps=warps,
    )
    return quantized, scales


def sigmoid_gated_norm(x, z, weight, eps):
    tokens, heads, dim = z.shape
    x = x.view(-1, dim)
    output = torch.empty((tokens, heads * dim), device=x.device, dtype=x.dtype)
    _sigmoid_gated_norm[(tokens * heads,)](
        x,
        z,
        weight,
        output,
        x.stride(0),
        z.stride(0),
        heads,
        dim,
        eps,
        triton.next_power_of_2(dim),
        num_warps=1,
    )
    return output
