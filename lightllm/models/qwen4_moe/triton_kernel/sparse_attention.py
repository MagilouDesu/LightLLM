"""对 QSA 选出的物理 KV 槽位执行分组注意力，支持 CoreX 分页缓存。"""

import torch
import triton
import triton.language as tl

MIN_SPARSE_ROWS = 768


@triton.jit
def _selected_length(visible, WIDTH: tl.constexpr, RATIO: tl.constexpr):
    # 完整压缩块受预算限制，最后一个未压满的块按实际长度读取。
    return tl.minimum(visible // RATIO * RATIO, WIDTH - RATIO + 1) + visible % RATIO


# 拼批分段后槽位表和可见长度的首地址可能不对齐，复用同一份编译结果。
@triton.jit(do_not_specialize=["SLOTS", "LENGTHS"])
def _selected_attention(
    Q,
    K,
    V,
    SLOTS,
    LENGTHS,
    OUT,
    STATS,
    STRIDE_Q: tl.constexpr,
    HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    DIM: tl.constexpr,
    PAGE: tl.constexpr,
    STRIDE_PAGE: tl.constexpr,
    STRIDE_HEAD: tl.constexpr,
    STRIDE_TOKEN: tl.constexpr,
    WIDTH: tl.constexpr,
    RATIO: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
    TILE_HEADS: tl.constexpr,
    PARTS: tl.constexpr,
    PART_SIZE: tl.constexpr,
    ROWS: tl.constexpr,
    REQ_IDS=None,
):
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    part = tl.program_id(2)
    col = tl.arange(0, DIM)
    lane = tl.arange(0, TILE_HEADS)
    # 密集前缀中的相邻查询共用同一组有序 KV 槽位。
    # 利用因果掩码，一个分块可处理多个完整的 GQA 分组。
    active = lane < GROUP * ROWS
    seq_start = 0
    if REQ_IDS is not None:
        # 先调度完整块的首行，从末块开始，让可见上下文较长的查询尽早执行。
        blocks = tl.maximum(tl.num_programs(0) // ROWS, 1)
        row = tl.where(row < blocks * ROWS, (blocks - 1 - row % blocks) * ROWS + row // blocks, row)
        # 每个块首或请求首启动一次，块内跨请求时只处理属于本请求的查询。
        slot_row = tl.load(REQ_IDS + row)
        previous = tl.load(REQ_IDS + row - 1, row > 0, -1)
        if (row % ROWS != 0) & (previous == slot_row):
            return
        q_row = row + lane // GROUP
        head = kv_head * GROUP + lane % GROUP
        valid_row = (q_row < tl.num_programs(0)) & (q_row // ROWS == row // ROWS)
        active = active & valid_row & (tl.load(REQ_IDS + q_row, valid_row, -1) == slot_row)
        visible = tl.load(LENGTHS + q_row, active, 0)
        length = tl.max(visible, 0)
        if SLOTS is None:
            # 无历史的首块直接读本次投影的 KV，行号减去请求内的位置即为段首。
            seq_start = row + 1 - tl.load(LENGTHS + row)
    elif ROWS > 1:
        q_row = row * ROWS + lane // GROUP
        head = kv_head * GROUP + lane % GROUP
        length = (row + 1) * ROWS
        slot_row = length - 1
        visible = q_row + 1
    else:
        q_row = row + tl.full((TILE_HEADS,), 0, tl.int32)
        head = kv_head * GROUP + lane
        slot_row = row
        length = _selected_length(tl.load(LENGTHS + row), WIDTH, RATIO)
    offset_q = q_row * STRIDE_Q + head * DIM
    q = tl.load(Q + offset_q[:, None] + col[None, :], active[:, None], 0)
    end = length if REQ_IDS is not None else tl.minimum(length, (part + 1) * PART_SIZE)
    maximum = tl.full((TILE_HEADS,), -float("inf"), tl.float32)
    denom = tl.zeros((TILE_HEADS,), tl.float32)
    acc = tl.zeros((TILE_HEADS, DIM), tl.float32)
    for start in range(part * PART_SIZE, end, BLOCK):
        idx = start + tl.arange(0, BLOCK)
        if SLOTS is None:
            # 提示首块连续时，密集前缀直接使用 token 的逻辑位置。
            valid = idx < end
            slots = tl.where(valid, seq_start + idx, 0)
        else:
            slots = tl.load(SLOTS + slot_row * WIDTH + idx, idx < end, other=-1)
            valid = slots >= 0
        if STRIDE_PAGE == PAGE * STRIDE_TOKEN:
            offset = tl.maximum(slots, 0) * STRIDE_TOKEN + kv_head * STRIDE_HEAD
            addresses = offset[:, None] + col[None, :]
            # 无效通道会读取槽位 0，该槽位可能包含未初始化的数据，
            # 因此必须在点积前屏蔽这些值。
            k = tl.load(K + addresses)
            v = tl.load(V + addresses)
            v = tl.where(valid[:, None], v, 0.0)
        else:
            offset = slots // PAGE * STRIDE_PAGE + kv_head * STRIDE_HEAD + slots % PAGE * STRIDE_TOKEN
            addresses = offset[:, None] + col[None, :]
            k = tl.load(K + addresses, valid[:, None], other=0)
            v = tl.load(V + addresses, valid[:, None], other=0)
        scores = tl.dot(q, tl.trans(k)) * SCALE
        scores = tl.where(valid[None, :], scores, -float("inf"))
        if ROWS > 1 or REQ_IDS is not None:
            scores = tl.where(idx[None, :] < visible[:, None], scores, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(scores, axis=1))
        p = tl.exp(scores - new_max[:, None])
        alpha = tl.exp(maximum - new_max)
        denom = denom * alpha + tl.sum(p, axis=1)
        # 对 V 做加权归约时，保留 FP32 softmax 概率的低位信息。
        hi = p.to(v.dtype)
        lo = (p - hi.to(tl.float32)).to(v.dtype)
        acc = tl.dot(hi, v, acc * alpha[:, None])
        acc = tl.dot(lo, v, acc)
        maximum = new_max
    dst = (q_row * PARTS + part) * HEADS + head
    if PARTS == 1:
        acc = acc / tl.maximum(denom[:, None], 1.0)
    else:
        tl.store(STATS + 2 * dst, maximum, lane < GROUP)
        tl.store(STATS + 2 * dst + 1, denom, lane < GROUP)
    tl.store(OUT + dst[:, None] * DIM + col[None, :], acc, active[:, None])


@triton.jit
def _merge_parts(PARTIAL, STATS, OUT, HEADS: tl.constexpr, DIM: tl.constexpr, PARTS: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    head = tl.program_id(1)
    col = tl.arange(0, DIM)
    part = tl.arange(0, TILE)
    idx = (row * PARTS + part) * HEADS + head
    maxima = tl.load(STATS + 2 * idx, part < PARTS, -float("inf"))
    sums = tl.load(STATS + 2 * idx + 1, part < PARTS, 0.0)
    peak = tl.max(maxima, 0)
    weights = tl.exp(maxima - tl.where(peak == -float("inf"), 0.0, peak))
    denom = tl.sum(sums * weights, 0)
    values = tl.load(PARTIAL + idx[:, None] * DIM + col[None, :], part[:, None] < PARTS, 0.0)
    out = tl.sum(values * weights[:, None], 0) / tl.maximum(denom, 1.0)
    tl.store(OUT + (row * HEADS + head) * DIM + col, out)


@triton.jit(do_not_specialize=["SLOTS", "LENGTHS"])
def _sparse_scores(
    Q, K, SLOTS, LENGTHS, SCORES, STRIDE_Q: tl.constexpr, WIDTH: tl.constexpr, PITCH: tl.constexpr,
    HEADS: tl.constexpr, DIM: tl.constexpr, RATIO: tl.constexpr, SCALE: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.program_id(1) * 32 + tl.arange(0, 32)
    col = tl.arange(0, DIM)
    head = tl.arange(0, 16)
    visible = tl.load(LENGTHS + row)
    length = _selected_length(visible, WIDTH, RATIO)
    # 填充位置复用有效槽位，其分数不参与 softmax。
    slots = tl.load(SLOTS + row * WIDTH + tl.minimum(idx, tl.maximum(length - 1, 0)))
    q = tl.load(Q + row * STRIDE_Q + head[:, None] * DIM + col[None, :], head[:, None] < HEADS, 0)
    k = tl.load(K + tl.maximum(slots, 0)[:, None] * DIM + col[None, :])
    # 在 MR-V100 上，采用 32×256 乘以 256×16 的矩阵布局可避免开销较大的 K 分块转置。
    scores = tl.trans(tl.dot(k, tl.trans(q))) * SCALE
    dst = (row * HEADS + head[:, None]) * PITCH + idx[None, :]
    valid = (idx < length) & (slots >= 0)
    tl.store(SCORES + dst, tl.where(valid[None, :], scores, -float("inf")), head[:, None] < HEADS)


@triton.jit
def _sparse_softmax(SCORES, PITCH: tl.constexpr, BLOCK: tl.constexpr):
    col = tl.arange(0, BLOCK)
    ptr = SCORES + tl.program_id(0) * PITCH + col
    scores = tl.load(ptr, col < PITCH, -float("inf"))
    peak = tl.max(scores, 0)
    weights = tl.exp(scores - tl.where(peak == -float("inf"), 0.0, peak))
    tl.store(ptr, weights / tl.maximum(tl.sum(weights, 0), 1.0), col < PITCH)


@triton.jit(do_not_specialize=["SLOTS", "LENGTHS"])
def _sparse_values(
    PROBS, V, SLOTS, LENGTHS, OUT, WIDTH: tl.constexpr, PITCH: tl.constexpr,
    HEADS: tl.constexpr, DIM: tl.constexpr, RATIO: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, DIM)
    head = tl.arange(0, 16)
    visible = tl.load(LENGTHS + row)
    length = _selected_length(visible, WIDTH, RATIO)
    acc = tl.zeros((16, DIM), tl.float32)
    for start in range(0, WIDTH, 16):
        idx = start + tl.arange(0, 16)
        offset = (row * HEADS + head[:, None]) * PITCH + idx[None, :]
        p = tl.load(PROBS + offset, head[:, None] < HEADS, 0.0)
        slots = tl.load(SLOTS + row * WIDTH + tl.minimum(idx, tl.maximum(length - 1, 0)))
        v = tl.load(V + tl.maximum(slots, 0)[:, None] * DIM + col[None, :])
        v = tl.where((slots[:, None] >= 0) & (idx[:, None] < length), v, 0.0)
        hi = p.to(v.dtype)
        lo = (p - hi.to(tl.float32)).to(v.dtype)
        acc = tl.dot(hi, v, acc)
        acc = tl.dot(lo, v, acc)
    tl.store(OUT + (row * HEADS + head[:, None]) * DIM + col[None, :], acc, head[:, None] < HEADS)


@triton.jit(do_not_specialize=["rows", "end", "ld"])
def _prompt_scores(Q, K, SCORES, rows, end, STRIDE_Q: tl.constexpr, ld, HEADS: tl.constexpr, DIM: tl.constexpr):
    # 每个分块处理 128 个查询头，按 token 的实际头数换算行号。
    i = tl.program_id(0) * 128 + tl.arange(0, 128)
    j = tl.program_id(1) * 128 + tl.arange(0, 128)
    offset = (i // HEADS) * STRIDE_Q + (i % HEADS) * DIM
    acc = tl.zeros((128, 128), tl.float32)
    for step in range(DIM // 32):
        col = step * 32 + tl.arange(0, 32)
        q = tl.load(Q + offset[:, None] + col[None, :], i[:, None] < rows * HEADS, 0)
        k = tl.load(K + j[None, :] * DIM + col[:, None], j[None, :] < end, 0)
        acc = tl.dot(q, k, acc)
    tl.store(SCORES + i[:, None] * ld + j[None, :], acc, i[:, None] < rows * HEADS)


@triton.jit(do_not_specialize=["ld"])
def _gather_prompt_softmax(
    SCORES, SLOTS, LENGTHS, PROBS, ld, WIDTH: tl.constexpr, PITCH: tl.constexpr,
    HEADS: tl.constexpr, SCALE: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    visible = tl.load(LENGTHS + row // HEADS)
    idx = tl.load(SLOTS + row // HEADS * WIDTH + col, col < WIDTH, -1)
    scores = tl.load(SCORES + row * ld + idx, (idx >= 0) & (idx < visible), -float("inf")) * SCALE
    peak = tl.max(scores, 0)
    weights = tl.exp(scores - tl.where(peak == -float("inf"), 0.0, peak))
    probs = weights / tl.maximum(tl.sum(weights, 0), 1.0)
    tl.store(PROBS + row * PITCH + col, probs, col < PITCH)


def _ordered_prompt_attention(query, key, value, slots, lengths, output, prefix, ratio=4):
    # 完整首块按 token 的逻辑顺序排列。不同查询复用连续的键分块，
    # 只对选中的 KV 位置做归一化和归约。
    tokens, heads, dim = query.shape
    # 每个分数块都写满 128 列，包括最后一个不足 128 列的分块。
    ld = triton.cdiv(tokens, 128) * 128
    width = slots.shape[1]
    pitch = triton.cdiv(width, 32) * 32
    # 每批最多处理 2048 个查询头，避免头数增加时扩大临时缓冲区。
    chunk = 2048 // heads
    block = triton.next_power_of_2(pitch)
    # 使用一维缓冲区，避免 CoreX 根据行步长特化点积内核。
    scores = query.new_empty((chunk * heads * ld,), dtype=torch.float32)
    probs = query.new_empty((chunk, heads, pitch), dtype=torch.float32)
    for start in range(prefix, tokens, chunk):
        count = min(chunk, tokens - start)
        end = start + count
        _prompt_scores[(triton.cdiv(count * heads, 128), triton.cdiv(end, 128))](
            query[start:], key, scores, count, end, query.stride(0), ld, heads, dim,
            num_warps=8, num_stages=1
        )
        selected = slots[start - prefix :]
        _gather_prompt_softmax[(count * heads,)](
            scores, selected, lengths[start:], probs, ld, width, pitch, heads, dim**-0.5, block, num_warps=4
        )
        _sparse_values[(count,)](
            probs, value, selected, lengths[start:], output[start:], width, pitch, heads, dim, ratio,
            num_warps=2, num_stages=1
        )


def _split_sparse_prefill(query, key, value, slots, lengths, output, ratio):
    tokens, heads, dim = query.shape
    width = slots.shape[1]
    pitch = triton.cdiv(width, 32) * 32
    block = triton.next_power_of_2(pitch)
    # 将 FP32 分数缓冲区限制在 65 MiB 内。
    rows = min(tokens, 2048, (65 << 18) // (heads * pitch))
    scores = query.new_empty((rows, heads, pitch), dtype=torch.float32)
    for start in range(0, query.shape[0], rows):
        count = min(rows, query.shape[0] - start)
        indices = slots[start:]
        visible = lengths[start:]
        _sparse_scores[(count, pitch // 32)](
            query[start:], key, indices, visible, scores, query.stride(0), width, pitch, heads, dim, ratio,
            dim**-0.5, num_warps=2, num_stages=1
        )
        _sparse_softmax[(heads * count,)](scores, pitch, block, num_warps=4)
        _sparse_values[(count,)](
            scores, value, indices, visible, output[start:], width, pitch, heads, dim, ratio,
            num_warps=2, num_stages=1
        )


def warmup_split_sparse_prefill(device, heads=4, dim=256, budget=2048, ratio=4, *, page_size=1, request_table=None):
    # 启动预热会走有序首块路径，只有后续分块才会从分页 KV 缓存读取选中的槽位。
    # 单行输入即可生成相同的 JIT 签名。预热时应保持 Q 的步长
    # 与打包的 [Q, K, V, gate] 视图一致。
    q = torch.zeros((1, 2 * heads + 2, dim), device=device, dtype=torch.bfloat16)[:, :heads]
    kv = q.new_zeros((1, 1, 1, dim))
    slots = torch.zeros((1, budget + ratio - 1), device=device, dtype=torch.int32)
    lengths = slots.new_full((1,), budget)
    _split_sparse_prefill(q, kv, kv, slots, lengths, torch.empty_like(q), ratio)
    if page_size > 1 and request_table is not None:
        # 短提示在缓存边界切分后，尾块用请求表读取分页 KV。表宽和页大小参与编译。
        page = q.new_zeros((1, 1, page_size, dim))
        table = torch.zeros_like(request_table[:1])
        selected_attention(q, page, page, table, lengths.new_ones((1,)), ratio, request_rows=lengths.new_zeros((1,)))


def selected_attention(
    query,
    key,
    value,
    slots,
    visible_lengths,
    compress_ratio,
    dense_prefix=0,
    full_sparse=False,
    ordered_kv=False,
    *,
    corex_decode=False,
    request_rows=None,
    tiled_ranges=(),
    split_at=0,
):
    if split_at:
        # 保持原来两段各自的归约顺序，尤其是短尾块的分段 softmax。
        return torch.cat([
            selected_attention(
                query[part], key, value, slots[part], visible_lengths[part], compress_ratio, full_sparse=full_sparse
            )
            for part in (slice(None, split_at), slice(split_at, None))
        ])
    tokens, heads, dim = query.shape
    group = heads // key.shape[1]
    page = key.shape[2] if key.ndim == 4 else 1
    output = torch.empty(query.shape, dtype=query.dtype, device=query.device)
    # 小批次需要同时沿 token 维度和选中序列的长度维度并行计算。
    width = slots.shape[1] if slots is not None else 0
    tile_heads = max(32 if request_rows is not None else 16, triton.next_power_of_2(group))
    rows = tile_heads // group if tile_heads % group == 0 else 1
    # 有序首块只为稀疏后缀分配槽位表，前缀长度必须与索引器使用的起点一致。
    prefix = dense_prefix // rows * rows if tokens > 48 and (rows > 1 or ordered_kv) else 0
    # 小批量按 128 列拆分。CoreX 中等批量解码按 256 列拆分，增加并行度。
    part_size = width
    if tokens <= 48 and request_rows is None:
        part_size = 128
    elif corex_decode and tokens <= 96:
        part_size = 256
    parts = 1 if request_rows is not None else triton.cdiv(width, part_size)
    partial, stats = output, None
    if parts > 1:
        partial = torch.empty((tokens, parts, heads, dim), device=query.device, dtype=torch.float32)
        stats = partial.new_empty((tokens, parts, heads, 2))
    args = (
        query.stride(0),
        heads,
        group,
        dim,
        page,
        key.stride(0),
        key.stride(1),
        key.stride(2) if page > 1 else key.stride(0),
        width,
        compress_ratio,
        dim**-0.5,
        16,
        tile_heads,
    )
    if prefix:
        prefix_slots = None if ordered_kv else slots
        _selected_attention[(prefix // rows, key.shape[1], 1)](
            query, key, value, prefix_slots, visible_lengths, output, None, *args, 1, width, rows, num_warps=2, num_stages=1
        )
    if ordered_kv:
        _ordered_prompt_attention(query, key, value, slots, visible_lengths, output, prefix, compress_ratio)
        return output
    if (
        (full_sparse or tiled_ranges)
        and tokens - prefix >= MIN_SPARSE_ROWS
        and group == heads
        and heads <= 16
        and query.dtype == key.dtype == value.dtype == torch.bfloat16
        and key.is_contiguous()
        and value.is_contiguous()
    ):
        # 物理槽位表已包含各请求的地址，分段只需移动查询和输出的起点。
        for start, end in tiled_ranges or ((prefix, tokens),):
            if prefix < start:
                _selected_attention[(start - prefix, 1, 1)](
                    query[prefix:], key, value, slots[prefix:], visible_lengths[prefix:], output[prefix:], None,
                    *args, 1, width, 1, num_warps=2, num_stages=1
                )
            _split_sparse_prefill(
                query[start:end], key, value, slots[start:end], visible_lengths[start:end], output[start:end],
                compress_ratio,
            )
            prefix = end
        if prefix == tokens:
            return output
    _selected_attention[(tokens - prefix, key.shape[1], parts)](
        query[prefix:],
        key,
        value,
        slots[prefix:] if slots is not None else None,
        visible_lengths[prefix:],
        partial[prefix:],
        stats,
        *args,
        parts,
        part_size,
        rows if request_rows is not None else 1,
        request_rows,
        num_warps=2,
        num_stages=1,
    )
    if parts > 1:
        _merge_parts[(tokens - prefix, heads)](
            partial[prefix:], stats[prefix:], output[prefix:], heads, dim, parts, triton.next_power_of_2(parts)
        )
    return output
