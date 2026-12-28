"""CoreX 平台上用于张量并行 MoE 的 BF16 和 W8A8 内核。"""

import torch
import triton
import triton.language as tl

from lightllm.common.basemodel.triton_kernel.quantization.corex_int8 import quantize_bf16_row
from lightllm.utils.config_utils import ffn_use_tanh_approximate_gelu

from .moe_silu_and_mul import silu_and_mul_fwd

# MR-V100 上多级流水处理非整块的激活列时可能读错行。独立激活采用单级流水。
_ACTIVATION_CONFIG = {"BLOCK_M": 1, "BLOCK_N": 128, "num_warps": 1, "NUM_STAGES": 1}


@triton.jit
def _load_tile(ptr, mask_n, mask_k):
    if mask_n is not None:
        if mask_k is not None:
            return tl.load(ptr, mask_n[:, None] & mask_k[None, :], other=0)
        return tl.load(ptr, mask_n[:, None], other=0)
    if mask_k is not None:
        return tl.load(ptr, mask_k[None, :], other=0)
    return tl.load(ptr)


@triton.jit
def _expert_gemv(
    X,
    W,
    IDS,
    ROUTING,
    OUT,
    EXPERTS: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    FANOUT: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PACK: tl.constexpr = 0,
):
    # 每个 Triton 程序实例负责一个 token 与专家配对的一组输出通道。
    pair = tl.program_id(1)
    expert = tl.load(IDS + pair)
    n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = n < N if N % BLOCK_N else None
    if (expert < 0) | (expert >= EXPERTS):
        tl.store(OUT + pair * N + n, 0.0, mask=mask_n)
        return
    # 所有专家的权重总量可能超出 32 位偏移范围。
    w = W + expert.to(tl.int64) * N * K
    k = tl.arange(0, BLOCK_K)
    acc = tl.full((BLOCK_N, BLOCK_K), 0.0, tl.float32)
    for step in tl.range(tl.cdiv(K, BLOCK_K), loop_unroll_factor=8):
        col = step * BLOCK_K + k
        mask_k = col < K if K % BLOCK_K else None
        x = tl.load(X + (pair // FANOUT) * K + col, mask_k, 0 if K % BLOCK_K else None)
        if PACK:
            offset = (col // PACK)[None, :] * N * PACK + n[:, None] * PACK + (col % PACK)[None, :]
        else:
            offset = n[:, None] * K + col[None, :]
        weight = _load_tile(w + offset, mask_n, mask_k)
        acc += weight.to(tl.float32) * x[None, :].to(tl.float32)
    value = tl.sum(acc, axis=1)
    if ROUTING is not None:
        # 与 grouped_matmul_kernel 一致，先将 FP32 点积结果乘以路由权重，再转为 BF16。
        value *= tl.load(ROUTING + pair)
    tl.store(OUT + pair * N + n, value, mask=mask_n)


def _reuse_down_buffer(down, pairs, width):
    # 路由分块和上投影激活均在下投影写入前完成，可依次复用这块空间。
    if width <= down.shape[-1]:
        return down.as_strided((pairs, width), (width, 1))
    return down.new_empty((pairs, width))


def direct_experts_(hidden, w13, w2, topk_weights, topk_ids, *, packed_output=False):
    tokens, topk = topk_ids.shape
    pairs = tokens * topk
    experts, width, hidden_size = w13.shape
    intermediate = width // 2
    pack = w2.shape[-1] if w2.ndim == 4 else 0
    down = hidden.new_empty((tokens, topk, hidden_size))
    gate_up = _reuse_down_buffer(down, pairs, width)
    activated = hidden.new_empty((pairs, intermediate))
    block_k = min(2048, triton.next_power_of_2(hidden_size))
    _expert_gemv[(width, pairs)](
        hidden, w13, topk_ids, None, gate_up, experts, width, hidden_size, topk, 1, block_k, num_warps=1
    )
    silu_and_mul_fwd(gate_up, activated, run_config=_ACTIVATION_CONFIG)
    _expert_gemv[(triton.cdiv(hidden_size, 16), pairs)](
        activated, w2, topk_ids, topk_weights, down, experts, hidden_size, intermediate, 1, 16, 16, pack, num_warps=2
    )
    return _reduce_experts(down, hidden, topk_ids, experts, packed_output)


@triton.jit
def _quantize_row(X, Q, S, row, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    col = tl.arange(0, BLOCK)
    off = row * WIDTH + col
    mask = col < WIDTH
    values = tl.load(X + off, mask, 0)
    quantized, scale = quantize_bf16_row(values)
    tl.store(Q + off, quantized, mask)
    tl.store(S + row, scale)


@triton.jit
def _quantize_rows_kernel(X, Q, S, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    _quantize_row(X, Q, S, tl.program_id(0), WIDTH, BLOCK)


# 预填充批次中的 token 与专家配对数不固定。只要分块大小相同，
# 即使尾块未对齐，也能复用图预热时编译的内核。
@triton.jit(do_not_specialize=["pairs"])
def _pack_expert_tiles(
    IDS, META, ROWS, pairs, BLOCK: tl.constexpr, M: tl.constexpr, EXPERTS: tl.constexpr,
    X=None, Q=None, S=None, WIDTH: tl.constexpr = 0, BLOCK_H: tl.constexpr = 0,
):
    # 每个专家分配一个程序实例，按整块预留空间。上下投影可共用分块映射表，
    # 主机端无需读取活跃专家数。
    expert = tl.program_id(0)
    if X is not None:
        # 逐行量化和路由计算互不依赖。为每个 token 额外分配一个程序实例执行量化，
        # 上投影可直接使用量化结果和路由结果。
        if expert >= EXPERTS:
            _quantize_row(X, Q, S, expert - EXPERTS, WIDTH, BLOCK_H)
            return
    pair = tl.arange(0, BLOCK)
    selected = tl.load(IDS + pair, mask=pair < pairs, other=-1) == expert
    hits = selected.to(tl.int32)
    count = tl.sum(hits, axis=0)
    if count == 0:
        return
    tiles = tl.cdiv(count, M)
    start = tl.atomic_add(META, tiles, sem="relaxed")
    pos = tl.cumsum(hits, axis=0) - 1
    tl.store(ROWS + start * M + pos, pair, mask=selected)

    # META[0] 记录分块总数，其余元素的高 16 位存专家编号，低 16 位存块内有效行数。
    tile = tl.arange(0, BLOCK // M)
    valid = tl.minimum(count - tile * M, M)
    tl.store(META + 1 + start + tile, (expert << 16) + valid, mask=tile < tiles)


@triton.jit(do_not_specialize=["pairs"])
def _scatter_pairs(IDS, ROWS, COUNT, pairs, EXPERTS: tl.constexpr, BLOCK: tl.constexpr):
    pair = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    expert = tl.load(IDS + pair, pair < pairs, -1)
    valid = (expert >= 0) & (expert < EXPERTS)
    pos = tl.atomic_add(COUNT + expert, 1, mask=valid, sem="relaxed")
    tl.store(ROWS + expert * pairs + pos, pair, valid)


@triton.jit(do_not_specialize=["pairs"])
def _index_expert_tiles(COUNT, META, SCRATCH, ROWS, pairs, M: tl.constexpr):
    # 按专家实际需要的块数分配连续空间，与小批次共用行号和分块布局。
    expert = tl.program_id(0)
    count = tl.load(COUNT + expert)
    if count == 0:
        return
    tiles = tl.cdiv(count, M)
    start = tl.atomic_add(META, tiles, sem="relaxed")
    for offset in range(0, tiles, 64):
        tile = offset + tl.arange(0, 64)
        valid = tl.minimum(count - tile * M, M)
        tl.store(META + 1 + start + tile, (expert << 16) + valid, tile < tiles)
    for offset in range(0, count, 512):
        row = offset + tl.arange(0, 512)
        pair = tl.load(SCRATCH + expert * pairs + row, row < count, 0)
        tl.store(ROWS + start * M + row, pair, row < count)


@triton.jit
def _project_rows(
    X, W, ROUTING, OUT, XS, WS, rows, expert, count,
    N: tl.constexpr, K: tl.constexpr, FANOUT: tl.constexpr,
    M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, PACKED: tl.constexpr,
    FUSE_SILU: tl.constexpr,
):
    m = tl.arange(0, M)
    valid = m < count
    pair = tl.load(rows + m, mask=valid, other=0)

    out_width: tl.constexpr = N // 2 if FUSE_SILU else N
    n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = n < out_width if out_width % BLOCK_N else None
    k = tl.arange(0, BLOCK_K)
    x = X + (pair // FANOUT)[:, None] * K + k[None, :]
    # 权重布局为 [专家, K / PACKED, N, PACKED] 或 [专家, N, K]。
    stride_n: tl.constexpr = PACKED if PACKED else K
    w = W + expert.to(tl.int64) * N * K + n[:, None] * stride_n + k[None, :]
    dtype: tl.constexpr = tl.int32 if XS is not None else tl.float32
    acc = tl.zeros((M, BLOCK_N), dtype)
    if FUSE_SILU:
        up = tl.zeros((M, BLOCK_N), dtype)
    for step in range(tl.cdiv(K, BLOCK_K)):
        mask_k = step * BLOCK_K + k < K if K % BLOCK_K else None
        a = _load_tile(x + step * BLOCK_K, None, mask_k)
        if PACKED:
            offset = (step * BLOCK_K // PACKED) * (N * PACKED) + step * BLOCK_K % PACKED
        else:
            offset = step * BLOCK_K
        b = _load_tile(w + offset, mask_n, mask_k)
        if FUSE_SILU:
            b_up = _load_tile(w + offset + (N // 2) * stride_n, mask_n, mask_k)
        acc = tl.dot(a, tl.trans(b), acc, out_dtype=dtype)
        if FUSE_SILU:
            up = tl.dot(a, tl.trans(b_up), up, out_dtype=dtype)
    # 沿 K 维循环时始终用 INT32 累加。先应用每个 token 和每个输出通道的缩放因子，
    # 再将两个投影的结果舍入到 BF16。
    if XS is not None:
        sx = tl.load(XS + pair // FANOUT)
        other = 0.0 if out_width % BLOCK_N else None
        sw = tl.load(WS + expert * N + n, mask_n, other)
        acc = acc.to(tl.float32) * (sx[:, None] * sw[None, :])
        if FUSE_SILU:
            sw_up = tl.load(WS + expert * N + N // 2 + n, mask_n, other)
            up = up.to(tl.float32) * (sx[:, None] * sw_up[None, :])
    if FUSE_SILU:
        # 保留 BF16 矩阵乘法和 SiLU 分开执行时的两次舍入。
        gate = acc.to(tl.bfloat16).to(tl.float32)
        acc = (gate / (1 + tl.exp(-gate))).to(tl.bfloat16) * up.to(tl.bfloat16)
    if ROUTING is not None:
        acc *= tl.load(ROUTING + pair)[:, None]
    store_mask = valid[:, None]
    if out_width % BLOCK_N:
        store_mask = store_mask & mask_n[None, :]
    tl.store(OUT + pair[:, None] * out_width + n[None, :], acc, mask=store_mask)


@triton.jit
def _expert_tiles_mm(
    X, W, ROUTING, OUT, META, ROWS,
    N: tl.constexpr, K: tl.constexpr, FANOUT: tl.constexpr,
    M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, PACKED: tl.constexpr,
    FUSE_SILU: tl.constexpr = False,
    XS=None, WS=None,
):
    tile = tl.program_id(1)
    if tile >= tl.load(META):
        return
    info = tl.load(META + 1 + tile)
    expert = (info >> 16) & 0xFFFF
    rows = ROWS + tile * M
    count = info & 0xFFFF

    # 行数较多时，每 32 行复用同一份专家权重。若尾块不超过 16 行，
    # 每个 K/N 分块只需一条处理 16 行的矩阵指令。
    if M == 32:
        if count <= 16:
            _project_rows(
                X, W, ROUTING, OUT, XS, WS, rows, expert, count, N, K, FANOUT, 16, BLOCK_N, BLOCK_K, PACKED, FUSE_SILU
            )
            return
    _project_rows(X, W, ROUTING, OUT, XS, WS, rows, expert, count, N, K, FANOUT, M, BLOCK_N, BLOCK_K, PACKED, FUSE_SILU)


@triton.jit
def _sum_experts(
    X, Y, IDS, EXPERTS: tl.constexpr, N: tl.constexpr, TOPK: tl.constexpr, B: tl.constexpr, PACKED: tl.constexpr
):
    row = tl.program_id(0)
    n = tl.program_id(1) * B + tl.arange(0, B)
    total = tl.zeros((B,), tl.float32)
    # 保持原有的 FP32 求和顺序。被掩码排除的配对没有对应的输出块。
    for i in tl.static_range(TOPK):
        pair = row * TOPK + i
        expert = tl.load(IDS + pair)
        valid = (expert >= 0) & (expert < EXPERTS)
        if N % B:
            valid = valid & (n < N)
        total += tl.load(X + pair * N + n, mask=valid, other=0.).to(tl.float32)
    if PACKED:
        shard: tl.constexpr = N // 4
        dst = (n // shard * tl.num_programs(0) + row) * shard + n % shard
    else:
        dst = row * N + n
    tl.store(Y + dst, total, mask=n < N if N % B else None)


def _reduce_experts(down, hidden, topk_ids, experts, packed_output):
    tokens, topk, hidden_size = down.shape
    output = hidden.view(4, tokens, -1) if packed_output else hidden
    _sum_experts[(tokens, triton.cdiv(hidden_size, 512))](
        down, output, topk_ids, experts, hidden_size, topk, 512, packed_output, num_warps=4
    )
    return output


def _quantize_rows(x):
    rows, width = x.shape
    q = torch.empty_like(x, dtype=torch.int8)
    scale = x.new_empty((rows,), dtype=torch.float32)
    if width % 128:
        _quantize_rows_kernel[(rows,)](x, q, scale, width, triton.next_power_of_2(width))
    else:
        import ixformer.inference.functions as ixf

        ixf.dynamic_scaled_int8_quant(q, x, scale)
    return q, scale


def tiled_experts_(
    hidden, w13, w2, topk_weights, topk_ids, w13_scale=None, w2_scale=None, *,
    packed_output=False, limit=None, alpha=None, clamp_up_add_one=True,
):
    """将各专家的输出求和后写回 hidden，可选用 TP4 集合通信所需的特征维优先布局。"""
    tokens, topk = topk_ids.shape
    up_pack = w13.shape[-1] if w13.ndim == 4 else 0
    experts, width, hidden_size = w13.shape[0], w13.shape[-2], hidden.shape[-1]
    intermediate = width // 2
    pack = w2.shape[-1] if w2.ndim == 4 else 0
    pairs = tokens * topk
    scan_pairs = pairs <= 2048
    m = 16 if scan_pairs else (32 if tokens < 2048 else 64)
    quant = w13_scale is not None
    if quant:
        # 门控和上投影共享输入。MR-V100 的 64 行分块用半个权重块
        # 和 4 个 warp，减少两个 INT32 累加器并存时的寄存器压力。
        if up_pack:
            bn = 256
            if m == 64:
                bk, up_warps = 64, 4
            else:
                bk, up_warps = (64 if 16 <= tokens <= 36 else 128), 8
        else:
            bn, bk, up_warps = (256, 128, 8) if tokens >= 32 else (128, 128, 4)
        down_bn, down_bk, down_warps = 256, pack or 64, 8
    else:
        bn, bk, down_warps = (128, 64, 4) if tokens <= 512 else (256, 32, 8)
        up_warps = 4
        down_bn, down_bk = (256, pack) if pack else (bn, bk)
    # 路由块包含 2048 个元素时，CoreX 编译器无法为前缀和与量化的融合计算生成代码。
    # 较大批次和更宽的输入改用独立的逐行量化算子。
    programs = experts
    quant_args = ()
    x, x_scale = hidden, None
    if quant and pairs <= 1024 and hidden_size <= 2048:
        x = torch.empty_like(hidden, dtype=torch.int8)
        x_scale = hidden.new_empty((tokens,), dtype=torch.float32)
        programs += tokens
        quant_args = (hidden, x, x_scale, hidden_size, triton.next_power_of_2(hidden_size))
    elif quant:
        x, x_scale = _quantize_rows(hidden)

    down = hidden.new_empty((tokens, topk, hidden_size))
    capacity = min(pairs, experts + pairs // m)
    rows = topk_ids.new_empty((capacity, m), dtype=torch.int32)
    # 配对数超过 2048 时，单次扫描打包需要为每个专家扫描至少 4096 个元素。
    # 此时先按专家分发配对，在建立分块索引时一并压缩行号表。
    if scan_pairs:
        meta = topk_ids.new_zeros((capacity + 1,), dtype=torch.int32)
        block = max(m, triton.next_power_of_2(pairs))
        _pack_expert_tiles[(programs,)](topk_ids, meta, rows, pairs, block, m, experts, *quant_args, num_warps=4)
    else:
        # 前半段记录每个专家的配对数，后半段存分块索引，一次清零。
        counts = topk_ids.new_zeros((experts + capacity + 1,), dtype=torch.int32)
        meta = counts[experts:]
        # 每个 INT32 行号占两个 BF16 元素，暂存区允许同一 token 多次选择同一专家。
        scratch = _reuse_down_buffer(down, pairs, 2 * experts).view(torch.int32)
        _scatter_pairs[(triton.cdiv(pairs, 128),)](topk_ids, scratch, counts, pairs, experts, 128, num_warps=2)
        _index_expert_tiles[(experts,)](counts, meta, scratch, rows, pairs, m, num_warps=4)

    activated = hidden.new_empty((pairs, intermediate))
    fuse_silu = limit is None and not ffn_use_tanh_approximate_gelu()
    if fuse_silu:
        gate_up, up_bn = activated, bn // 2
    else:
        gate_up, up_bn = _reuse_down_buffer(down, pairs, width), bn
    _expert_tiles_mm[(triton.cdiv(width, bn), capacity)](
        x, w13, None, gate_up, meta, rows, width, hidden_size, topk, m,
        up_bn, bk, up_pack, FUSE_SILU=fuse_silu, XS=x_scale, WS=w13_scale,
        num_warps=up_warps, num_stages=1,
    )
    if not fuse_silu:
        silu_and_mul_fwd(
            gate_up, activated, limit=limit, alpha=alpha, clamp_up_add_one=clamp_up_add_one, run_config=_ACTIVATION_CONFIG
        )
    if quant:
        activated, x_scale = _quantize_rows(activated)
    _expert_tiles_mm[(triton.cdiv(hidden_size, down_bn), capacity)](
        activated, w2, topk_weights, down, meta, rows, hidden_size, intermediate, 1,
        m, down_bn, down_bk, pack, XS=x_scale, WS=w2_scale,
        num_warps=down_warps, num_stages=1,
    )
    return _reduce_experts(down, hidden, topk_ids, experts, packed_output)
