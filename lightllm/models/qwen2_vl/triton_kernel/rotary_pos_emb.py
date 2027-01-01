import math
import torch
import triton
import triton.language as tl


@triton.jit
def rotary_kernel(
    inp_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    stride_l,
    stride_h,
    stride_d,
    stride_cos_l,
    stride_cos_d,
    stride_sin_l,
    stride_sin_d,
    total_len,
    head_num,
    D: tl.constexpr,
    BLOCK_HEAD: tl.constexpr,
    HALF_D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_h_block_index = tl.program_id(0).to(tl.int64)
    pid_l_start = tl.program_id(1).to(tl.int64)
    pid_blk = tl.program_id(2).to(tl.int64)

    offs_d = tl.arange(0, BLOCK_D)
    d = pid_blk * BLOCK_D + offs_d
    mask = d < D
    partner_d = tl.where(d < HALF_D, d + HALF_D, d - HALF_D)

    for pid_l in tl.range(pid_l_start, total_len, step=tl.num_programs(axis=1)):
        idx_d = tl.where(d < HALF_D, d, d - HALF_D)
        cos_ptr_ = cos_ptr + pid_l * stride_cos_l + idx_d * stride_cos_d
        sin_ptr_ = sin_ptr + pid_l * stride_sin_l + idx_d * stride_sin_d
        cos = tl.load(cos_ptr_, mask=mask)
        sin = tl.load(sin_ptr_, mask=mask)

        for iter_index in tl.static_range(0, BLOCK_HEAD):
            pid_h = pid_h_block_index * BLOCK_HEAD + iter_index
            pid_h = tl.where(pid_h < head_num, pid_h, pid_h_block_index * BLOCK_HEAD)
            base = pid_l * stride_l + pid_h * stride_h
            in_ptr = inp_ptr + base + d * stride_d
            x = tl.load(in_ptr, mask=mask, other=0.0)

            partner_ptr = inp_ptr + base + partner_d * stride_d
            partner_val = tl.load(partner_ptr, mask=mask, other=0.0)
            rotated = tl.where(d < HALF_D, -partner_val, partner_val)

            y = x * cos + rotated * sin

            out_ptr_ = out_ptr + base + d * stride_d
            tl.store(out_ptr_, y, mask=mask)


def apply_rotary_pos_emb_triton(
    tensor: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, BLOCK_D: int = 128
) -> torch.Tensor:
    # assert tensor.is_cuda and cos.is_cuda and sin.is_cuda
    assert cos.is_contiguous() and sin.is_contiguous()
    if tensor.ndim != 3:
        raise RuntimeError("tensor shape should be [L, H, D]")
    orig_dtype = tensor.dtype
    x = tensor.float()

    cos = cos.contiguous().float()
    sin = sin.contiguous().float()

    L, H, D = x.shape
    HALF_D = D // 2
    y = torch.empty_like(x)
    if L < 1024:
        grid_L = L
    else:
        grid_L = 1024

    BLOCK_HEAD = 4
    grid = (triton.cdiv(H, BLOCK_HEAD), grid_L, triton.cdiv(D, BLOCK_D))

    rotary_kernel[grid](
        inp_ptr=x,
        cos_ptr=cos,
        sin_ptr=sin,
        out_ptr=y,
        stride_l=x.stride(0),
        stride_h=x.stride(1),
        stride_d=x.stride(2),
        stride_cos_l=cos.stride(0),
        stride_cos_d=cos.stride(1),
        stride_sin_l=sin.stride(0),
        stride_sin_d=sin.stride(1),
        total_len=L,
        head_num=H,
        D=D,
        BLOCK_HEAD=BLOCK_HEAD,
        HALF_D=HALF_D,
        BLOCK_D=BLOCK_D,
    )

    return y.to(orig_dtype)


@triton.jit
def _rotate_head(src, col, partner, cos, sin, mask, first, HALF: tl.constexpr):
    x = tl.load(src + col, mask, other=0.0).to(tl.float32)
    other = tl.load(src + partner, mask, other=0.0).to(tl.float32)
    rotated = tl.where(col < HALF, -other, other)
    # 对齐 CoreX 原 rotary_kernel 展开四个头时的乘加顺序，避免 BF16 舍入差异逐层放大。
    return tl.where(first, tl.fma(rotated, sin, x * cos), tl.fma(x, cos, rotated * sin))


@triton.jit
def _split_rotary_pad_kernel(
    qkv,
    cos,
    sin,
    q,
    k,
    v,
    cos_stride,
    sin_stride,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    PADDED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.arange(0, 4)[:, None]
    head = tl.program_id(1) * 4 + lane
    col = tl.arange(0, BLOCK)[None, :]
    half = DIM // 2
    partner = tl.where(col < half, col + half, col - half)
    # 二维位置编码的行宽可能比半个头多一列，按实际行步长定位。
    pos = tl.where(col < half, col, col - half)
    c = tl.load(cos + row * cos_stride + pos, col < DIM, other=0.0).to(tl.float32)
    s = tl.load(sin + row * sin_stride + pos, col < DIM, other=0.0).to(tl.float32)
    src = qkv + (row * 3 * HEADS + head) * DIM
    valid = (head < HEADS) & (col < DIM)
    # 原算子会将尾组越界的头映射回首头，因此只有完整组的首头使用第一种乘加顺序。
    first = (lane == 0) & (head + 3 < HEADS)
    q_rot = _rotate_head(src, col, partner, c, s, valid, first, half)
    k_rot = _rotate_head(src + HEADS * DIM, col, partner, c, s, valid, first, half)
    value = tl.load(src + 2 * HEADS * DIM + col, valid, other=0.0)
    dst = (row * HEADS + head) * PADDED + col
    write = (head < HEADS) & (col < PADDED)
    tl.store(q + dst, q_rot, write)
    tl.store(k + dst, k_rot, write)
    tl.store(v + dst, value, write)


def split_rotary_pad_qkv(qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, padding: int):
    """从打包的视觉投影一次写出补齐后的 Q、K、V，仅旋转 Q 和 K。"""
    length, _, heads, dim = qkv.shape
    padded = dim + padding
    q, k, v = qkv.new_empty((3, length, heads, padded)).unbind(0)
    _split_rotary_pad_kernel[(length, triton.cdiv(heads, 4))](
        qkv, cos, sin, q, k, v, cos.stride(0), sin.stride(0), heads, dim, padded, triton.next_power_of_2(padded)
    )
    return q, k, v
