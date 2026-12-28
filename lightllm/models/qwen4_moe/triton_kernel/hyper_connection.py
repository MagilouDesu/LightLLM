import torch
import triton
import triton.language as tl

from lightllm.common.basemodel.triton_kernel.quantization.corex_int8 import round_bf16
from lightllm.utils.device_utils import is_corex


@triton.jit
def _compute_injection_gates_kernel(
    normalized_ptr,
    inject_weight_ptr,
    gates_ptr,
    low_rank_ptr,
    RANK: tl.constexpr,
    BLOCK_RANK: tl.constexpr,
    RESIDUAL_WIDTH: tl.constexpr,
    NUM_STREAMS: tl.constexpr,
    BLOCK_RESIDUAL: tl.constexpr,
    GATES_PER_PROGRAM: tl.constexpr,
):
    row = tl.program_id(0)
    group = tl.program_id(1)
    if low_rank_ptr is not None:
        # 解码时各门并行，额外用一个程序处理 SiLU。预填充时每行共用一个程序。
        if (GATES_PER_PROGRAM > 1) | (group == NUM_STREAMS):
            idx = tl.arange(0, BLOCK_RANK)
            ptr = low_rank_ptr + row * RANK + idx
            low = tl.load(ptr, idx < RANK, 0).to(tl.float32) / NUM_STREAMS
            tl.store(ptr, low * tl.sigmoid(low), idx < RANK)
            if GATES_PER_PROGRAM == 1:
                return

    # 四个注入门复用同一行输入，保持各门原来的 FP32 归约顺序和 BF16 舍入位置。
    col = tl.arange(0, BLOCK_RESIDUAL)
    valid = col < RESIDUAL_WIDTH
    x = tl.load(normalized_ptr + row * RESIDUAL_WIDTH + col, valid, 0).to(tl.float32)
    for i in tl.static_range(GATES_PER_PROGRAM):
        stream = group * GATES_PER_PROGRAM + i
        weight = tl.load(inject_weight_ptr + stream * RESIDUAL_WIDTH + col, valid, 0).to(tl.float32)
        logits = tl.sum(x * weight, 0).to(normalized_ptr.dtype.element_ty).to(tl.float32)
        scaled = (logits / NUM_STREAMS).to(normalized_ptr.dtype.element_ty).to(tl.float32)
        gate = tl.sigmoid(scaled).to(normalized_ptr.dtype.element_ty).to(tl.float32)
        tl.store(gates_ptr + row * NUM_STREAMS + stream, 2 * gate)


@triton.jit
def _round_activation(x, DTYPE: tl.constexpr):
    # 末维未对齐时，CoreX 可能跳过乘法与加法之间的 BF16 舍入。
    if DTYPE == tl.bfloat16:
        return round_bf16(x)
    return x.to(DTYPE).to(tl.float32)


@triton.jit
def _inject_and_norm_kernel(
    residual_ptr,
    update_ptr,
    gates_ptr,
    norm_weight_ptr,
    combined_ptr,
    normalized_ptr,
    HIDDEN_SIZE: tl.constexpr,
    NUM_STREAMS: tl.constexpr,
    RMS_NORM_EPS: tl.constexpr,
    BLOCK_HIDDEN: tl.constexpr,
    SHARD_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    branch = tl.program_id(1)
    col = tl.arange(0, BLOCK_HIDDEN)
    offset = row * NUM_STREAMS * HIDDEN_SIZE + branch * HIDDEN_SIZE + col
    if SHARD_SIZE != HIDDEN_SIZE:
        update_offset = ((col // SHARD_SIZE) * tl.num_programs(0) + row) * SHARD_SIZE + col % SHARD_SIZE
    else:
        update_offset = row * HIDDEN_SIZE + col
    update = tl.load(update_ptr + update_offset, col < HIDDEN_SIZE, other=0).to(tl.float32)
    gate = tl.load(gates_ptr + row * NUM_STREAMS + branch).to(tl.float32)
    residual = tl.load(residual_ptr + offset, col < HIDDEN_SIZE, other=0).to(tl.float32)
    injection = _round_activation(update * gate, residual_ptr.dtype.element_ty)
    combined = (residual + injection).to(residual_ptr.dtype.element_ty)
    tl.store(combined_ptr + offset, combined, col < HIDDEN_SIZE)
    if normalized_ptr is not None:
        combined = tl.where(col < HIDDEN_SIZE, combined.to(tl.float32), 0.0)
        weight = tl.load(norm_weight_ptr + branch * HIDDEN_SIZE + col, col < HIDDEN_SIZE, other=0).to(tl.float32)
        inv = tl.rsqrt(tl.sum(combined * combined, 0) / HIDDEN_SIZE + RMS_NORM_EPS)
        tl.store(normalized_ptr + offset, (combined * inv) * (1.0 + weight), col < HIDDEN_SIZE)


def inject_and_norm(residual, update, gates, weight, branches, eps):
    output = torch.empty_like(residual)
    normalized = torch.empty_like(residual) if weight is not None else None
    # 残差按行展开所有分支，归约结果的末维是完整隐藏维度或单个特征分片的宽度。
    num_tokens, width = residual.shape
    hidden_size = width // branches
    _inject_and_norm_kernel[(num_tokens, branches)](
        residual,
        update,
        gates,
        weight,
        output,
        normalized,
        hidden_size,
        branches,
        eps,
        triton.next_power_of_2(hidden_size),
        update.shape[-1],
        enable_fp_fusion=False,
    )
    return output, normalized


def injection_gates(
    normalized: torch.Tensor, weight: torch.Tensor, branches: int, low_rank=None, *, grouped: bool = False
) -> torch.Tensor:
    # 长提示未融合 SiLU 时使用矩阵乘法。CoreX 四路预填充始终走下方的逐行归约。
    if normalized.shape[0] >= 2048 and low_rank is None:
        logits = torch.nn.functional.linear(normalized, weight)
        return logits.div_(branches).sigmoid_().mul_(2)
    output = torch.empty((*normalized.shape[:-1], branches), dtype=normalized.dtype, device=normalized.device)
    residual_width = normalized.shape[-1]
    num_tokens = normalized.numel() // residual_width
    block = triton.next_power_of_2(residual_width)
    rank = low_rank.shape[1] if low_rank is not None else 0
    gates_per_program = branches if grouped else 1
    programs = 1 if gates_per_program > 1 else branches + (low_rank is not None)
    _compute_injection_gates_kernel[(num_tokens, programs)](
        normalized,
        weight,
        output,
        low_rank,
        rank,
        triton.next_power_of_2(max(1, rank)),
        residual_width,
        branches,
        block,
        gates_per_program,
        num_warps=8 if block >= 8192 else 4,
    )
    return output


@triton.jit
def _gated_branch(ROWS, logits, off, mask):
    gate = tl.sigmoid(logits).to(ROWS.dtype.element_ty).to(tl.float32)
    x = tl.load(ROWS + off, mask, 0).to(tl.float32)
    return _round_activation(x * gate, ROWS.dtype.element_ty)


@triton.jit
def _branch_product(ROWS, LOGITS, off, mask):
    return _gated_branch(ROWS, tl.load(LOGITS + off, mask, 0).to(tl.float32), off, mask)


@triton.jit
def _project_four_branches(
    X, W, ROWS, OUT, DIM: tl.constexpr, RANK: tl.constexpr, B: tl.constexpr,
    STRIDE_W: tl.constexpr, STRIDE_K: tl.constexpr,
):
    # 每个程序负责四个分支中位置相同的输出块。各投影复用输入 X，
    # 在写入高带宽显存前直接使用中间的 logits。
    row = tl.program_id(1) * B + tl.arange(0, B)
    col = tl.program_id(0) * B + tl.arange(0, B)
    k = tl.arange(0, 128)
    x = X + row[:, None] * RANK + k[None, :]
    w = W + col[:, None] * STRIDE_W + k[None, :] * STRIDE_K
    a = tl.zeros((B, B), tl.float32)
    b = tl.zeros((B, B), tl.float32)
    c = tl.zeros((B, B), tl.float32)
    d = tl.zeros((B, B), tl.float32)
    for step in range(tl.cdiv(RANK, 128)):
        valid_k = step * 128 + k < RANK
        valid_w = (col[:, None] < DIM) & valid_k[None, :]
        low = tl.load(x + step * 128, valid_k[None, :], 0)
        block = w + step * 128 * STRIDE_K
        a = tl.dot(low, tl.trans(tl.load(block, valid_w, 0)), a)
        b = tl.dot(low, tl.trans(tl.load(block + DIM * STRIDE_W, valid_w, 0)), b)
        c = tl.dot(low, tl.trans(tl.load(block + 2 * DIM * STRIDE_W, valid_w, 0)), c)
        d = tl.dot(low, tl.trans(tl.load(block + 3 * DIM * STRIDE_W, valid_w, 0)), d)

    # 保持与 BF16 线性层输出和 _mix_kernel 中两两归约一致的计算方式。
    valid = col[None, :] < DIM
    off = row[:, None] * (4 * DIM) + col[None, :]
    a = _gated_branch(ROWS, a.to(tl.bfloat16).to(tl.float32), off, valid)
    b = _gated_branch(ROWS, b.to(tl.bfloat16).to(tl.float32), off + DIM, valid)
    c = _gated_branch(ROWS, c.to(tl.bfloat16).to(tl.float32), off + 2 * DIM, valid)
    d = _gated_branch(ROWS, d.to(tl.bfloat16).to(tl.float32), off + 3 * DIM, valid)
    tl.store(OUT + row[:, None] * DIM + col[None, :], ((a + c) + (b + d)) * 0.25, valid)


@triton.jit
def _mix_kernel(ROWS, LOGITS, OUT, DIM: tl.constexpr, BRANCHES: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    if BLOCK == 512:
        # 去除跨 warp 归约时，保持 CoreX 原有的 256 列归约顺序。
        # 直接将四项相加可能改变 BF16 在舍入中点的结果。
        off = row * BRANCHES * DIM + col
        a = _branch_product(ROWS, LOGITS, off, col < DIM)
        b = _branch_product(ROWS, LOGITS, off + DIM, col < DIM)
        c = _branch_product(ROWS, LOGITS, off + 2 * DIM, col < DIM)
        d = _branch_product(ROWS, LOGITS, off + 3 * DIM, col < DIM)
        acc = (a + c) + (b + d)
    else:
        branch = tl.arange(0, triton.next_power_of_2(BRANCHES))
        off = (row * BRANCHES + branch[:, None]) * DIM + col[None, :]
        valid = (branch[:, None] < BRANCHES) & (col[None, :] < DIM)
        acc = tl.sum(_branch_product(ROWS, LOGITS, off, valid), axis=0)
    tl.store(OUT + row * DIM + col, acc / BRANCHES, col < DIM)


def mix_branches(rows, logits, branches):
    tokens, width = rows.shape
    dim = width // branches
    mixed = rows.new_empty((tokens, dim))
    block = 512 if is_corex() and branches == 4 else 256
    _mix_kernel[(tokens, triton.cdiv(dim, block))](rows, logits, mixed, dim, branches, block, enable_fp_fusion=False)
    return mixed


def project_and_mix(normalized, down_weight, up_weight, branches, inject_weight=None, *, is_prefill=False):
    rows = normalized.reshape(-1, normalized.shape[-1]).contiguous()
    corex = is_corex()
    tokens, width = rows.shape
    # 预填充时，同一请求可能落入不同的图分桶。固定降维投影和门控的归约顺序，
    # 避免批次大小改变 BF16 舍入结果，并在后续量化和专家路由中放大误差。
    corex_prefill = corex and is_prefill and rows.dtype == torch.bfloat16
    if corex_prefill:
        from ixformer.inference.functions import linear

        low_rank = linear(rows, down_weight)
    else:
        low_rank = torch.nn.functional.linear(rows, down_weight)
    rank = low_rank.shape[1]
    fuse_limit = 512 if corex else 48
    fused = inject_weight is not None and branches == 4 and (corex_prefill or tokens <= fuse_limit)
    if inject_weight is not None:
        gates = injection_gates(
            rows, inject_weight, branches, low_rank if fused else None, grouped=corex_prefill and fused
        )
    if not fused:
        low_rank = torch.nn.functional.silu(low_rank / branches)
    # 行数少于 128 且可分成完整的 32 行块时，直接融合四路投影和归约。
    # 权重在加载时按 [残差宽度, 低秩维度] 分配，列尾块由内核掩码处理。
    if corex and branches == 4 and tokens in (32, 64, 96) and rows.dtype == up_weight.dtype == torch.bfloat16:
        dim = width // branches
        mixed = rows.new_empty((tokens, dim))
        _project_four_branches[(triton.cdiv(dim, 32), tokens // 32)](
            low_rank, up_weight, rows, mixed, dim, rank, 32, *up_weight.stride(),
            num_warps=4, num_stages=1, enable_fp_fusion=False,
        )
    else:
        logits = torch.nn.functional.linear(low_rank, up_weight)
        mixed = mix_branches(rows, logits, branches)
    if inject_weight is None:
        return mixed
    return mixed, gates
