import torch
import triton
import triton.language as tl


# 限定每张图的请求容量，避免短提示为大量空段启动卷积和注意力。
PREFILL_GRAPH_REQUESTS = 4
# 短查询分桶同时覆盖稀疏长前缀，较大分桶保留稠密注意力。
SPARSE_GRAPH_TOKENS = 512


@triton.jit
def _maximum(a, b):
    return tl.maximum(a, b)


@triton.jit
def _store_lengths(visible_ptr, pools_ptr, row, visible, mask, RATIO: tl.constexpr, BUDGET: tl.constexpr):
    tl.store(visible_ptr + row, visible, mask)
    if pools_ptr is not None:
        # 完整池数未超过预算时，ixFormer 跳过该行的 top-k 计算。
        complete = visible // RATIO
        tl.store(pools_ptr + row, tl.where(complete > BUDGET // RATIO, complete, 0), mask)


@triton.jit(do_not_specialize=["batch_size"])
def _build_decode_metadata(
    b_req_idx_ptr,
    b_seq_len_ptr,
    b1_cu_q_seq_len_ptr,
    active_req_idx_ptr,
    active_kv_seq_len_ptr,
    q_kv_seq_len_ptr,
    token_mask_ptr,
    pools_ptr,
    RATIO: tl.constexpr,
    BUDGET: tl.constexpr,
    batch_size,
    HOLD_REQUEST_ID: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
):
    row = tl.arange(0, BLOCK_TOKENS)
    valid = row < batch_size
    request = tl.load(b_req_idx_ptr + row, valid, -1)
    previous = tl.load(b_req_idx_ptr + row - 1, (row > 0) & valid, -1)
    following = tl.load(b_req_idx_ptr + row + 1, row + 1 < batch_size, -1)
    first = (row == 0) | (request != previous) | (request == HOLD_REQUEST_ID)
    last = (row == batch_size - 1) | (request != following)
    start = tl.associative_scan(tl.where(first, row, 0), 0, _maximum)
    # 调度器已提供每个验证行的可见长度，包括各个连续草稿 token 对应的长度，
    # 因此无需反向扫描分段。
    length = tl.load(b_seq_len_ptr + row, valid, 0)
    real = request != HOLD_REQUEST_ID
    active = last & real
    tl.store(b1_cu_q_seq_len_ptr + row, start, valid)
    tl.store(b1_cu_q_seq_len_ptr + batch_size, batch_size)
    tl.store(active_req_idx_ptr + row, tl.where(active, request, -1), valid)
    tl.store(active_kv_seq_len_ptr + row, tl.where(active, length, 0), valid)
    _store_lengths(q_kv_seq_len_ptr, pools_ptr, row, tl.where(real, length, 0), valid, RATIO, BUDGET)
    tl.store(token_mask_ptr + row, real, valid)


@triton.jit
def _build_prefill_metadata(
    b_req_idx_ptr,
    b_seq_len_ptr,
    offsets_ptr,
    grouped_offsets_ptr,
    active_req_idx_ptr,
    active_kv_seq_len_ptr,
    q_req_idx_ptr,
    q_start_ptr,
    q_kv_seq_len_ptr,
    token_mask_ptr,
    pools_ptr,
    RATIO: tl.constexpr,
    BUDGET: tl.constexpr,
    HOLD_REQUEST_ID: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
):
    row = tl.program_id(0)
    request = tl.load(b_req_idx_ptr + row)
    # 同一投机请求的验证行相邻，只有最后一行记录合并后的完整区间。
    # 每个填充行始终独立成段。
    first_row = row
    prev = tl.load(b_req_idx_ptr + row - 1, row > 0, -1)
    while (first_row > 0) & (request != HOLD_REQUEST_ID) & (prev == request):
        first_row -= 1
        prev = tl.load(b_req_idx_ptr + first_row - 1, first_row > 0, -1)
    start = tl.load(offsets_ptr + first_row)
    end = tl.load(offsets_ptr + row + 1)
    following = tl.load(b_req_idx_ptr + row + 1, row + 1 < tl.num_programs(0), -1)
    last = (row + 1 == tl.num_programs(0)) | (request != following) | (request == HOLD_REQUEST_ID)
    count = tl.where(last, end - start, 0)
    tl.store(grouped_offsets_ptr + row, start)
    if row + 1 == tl.num_programs(0):
        tl.store(grouped_offsets_ptr + row + 1, end)
    length = tl.load(b_seq_len_ptr + row)
    active = (request != HOLD_REQUEST_ID) & (count > 0)
    tl.store(active_req_idx_ptr + row, tl.where(active, request, -1))
    tl.store(active_kv_seq_len_ptr + row, tl.where(active, length, 0))
    for first in range(0, tl.cdiv(count, BLOCK_TOKENS)):
        offset = first * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
        mask = offset < count
        tl.store(q_req_idx_ptr + start + offset, request, mask)
        tl.store(q_start_ptr + start + offset, start, mask)
        visible = tl.where(active, length - count + offset + 1, 0)
        _store_lengths(q_kv_seq_len_ptr, pools_ptr, start + offset, visible, mask, RATIO, BUDGET)
        tl.store(token_mask_ptr + start + offset, active, mask)


def build_qwen4_decode_metadata(requests, lengths, hold_request, *, pool_lengths=None, ratio=1, budget=0):
    batch = requests.numel()
    b1_cu_q_seq_len = requests.new_empty((batch + 1,), dtype=torch.int32)
    active, key_lengths, visible = (torch.empty_like(requests) for _ in range(3))
    token_mask = requests.new_empty((batch,), dtype=torch.bool)
    _build_decode_metadata[(1,)](
        b_req_idx_ptr=requests,
        b_seq_len_ptr=lengths,
        b1_cu_q_seq_len_ptr=b1_cu_q_seq_len,
        active_req_idx_ptr=active,
        active_kv_seq_len_ptr=key_lengths,
        q_kv_seq_len_ptr=visible,
        token_mask_ptr=token_mask,
        pools_ptr=pool_lengths,
        RATIO=ratio,
        BUDGET=budget,
        batch_size=batch,
        HOLD_REQUEST_ID=hold_request,
        BLOCK_TOKENS=max(32, triton.next_power_of_2(batch)),
    )
    return b1_cu_q_seq_len, active, key_lengths, requests, visible, token_mask


def build_qwen4_prefill_metadata(
    requests, lengths, offsets, token_count, hold_request, *, use_graph=False, pool_lengths=None, ratio=1, budget=0
):
    # 复用 InferStateInfo 中的累计查询长度。注意力仍需按原始行读取，
    # 因此分组时不能覆盖这些长度。
    batch = requests.numel()
    if use_graph:
        # 调度器对齐到分桶长度时，最后可能追加一段填充。
        rows = PREFILL_GRAPH_REQUESTS + 1
        grouped_offsets = offsets.new_full((rows + 1,), token_count)
        active = requests.new_full((rows,), -1, dtype=torch.int32)
        key_lengths = torch.zeros_like(active)
    else:
        grouped_offsets = torch.empty_like(offsets)
        active = requests.new_empty((batch,), dtype=torch.int32)
        key_lengths = torch.empty_like(active)
    starts = torch.empty(token_count, dtype=torch.int32, device=requests.device)
    query_rows = torch.empty(token_count, dtype=torch.int32, device=requests.device)
    visible = torch.empty_like(query_rows)
    token_mask = torch.empty(token_count, dtype=torch.bool, device=requests.device)
    _build_prefill_metadata[(batch,)](
        b_req_idx_ptr=requests,
        b_seq_len_ptr=lengths,
        offsets_ptr=offsets,
        grouped_offsets_ptr=grouped_offsets,
        active_req_idx_ptr=active,
        active_kv_seq_len_ptr=key_lengths,
        q_req_idx_ptr=query_rows,
        q_start_ptr=starts,
        q_kv_seq_len_ptr=visible,
        token_mask_ptr=token_mask,
        pools_ptr=pool_lengths,
        RATIO=ratio,
        BUDGET=budget,
        HOLD_REQUEST_ID=hold_request,
        BLOCK_TOKENS=256,
    )
    return grouped_offsets, active, key_lengths, query_rows, visible, token_mask, starts


@triton.jit(do_not_specialize=["num_chunks"])
def _update_prefill_graph(
    active,
    lengths,
    query_offsets,
    requests,
    ready,
    has_initial_state,
    cu,
    cu_kv,
    ssm_slots,
    indices,
    offsets,
    num_chunks,
    HOLD: tl.constexpr,
    WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    chunk = tl.arange(0, BLOCK)
    # 未用分块指向首段末尾以外，各算子按实际段长跳过。
    seq = tl.full((BLOCK,), 0, tl.int32)
    local = tl.full((BLOCK,), num_chunks, tl.int32)
    tokens = 0
    keys = 0
    start = 0
    for i in tl.static_range(ROWS):
        req = tl.load(active + i)
        kv = tl.load(lengths + i)
        count = tl.load(query_offsets + i + 1) - tl.load(query_offsets + i)
        length = tl.where(req < 0, 0, count)
        tl.store(ready + i, kv - length)
        # 卷积各层共用当前批次的缓存掩码，回放时原地刷新。
        tl.store(has_initial_state + i, kv > length)
        keys += kv
        tl.store(cu_kv + i + 1, keys)
        slot = tl.where(req < 0, HOLD, req)
        tl.store(requests + i, slot)
        tl.store(ssm_slots + i, slot * WIDTH)
        # 各请求独立分块，空段和末尾的填充 token 不占分块。
        tokens += length
        end = start + tl.cdiv(length, 64)
        tl.store(cu + i + 1, tokens)
        tl.store(offsets + i + 1, end)
        valid = (chunk >= start) & (chunk < end)
        seq = tl.where(valid, i, seq)
        local = tl.where(valid, chunk - start, local)
        start = end
    tl.store(indices + chunk * 2, seq, chunk < num_chunks)
    tl.store(indices + chunk * 2 + 1, local, chunk < num_chunks)


def update_prefill_graph(meta, requests, ready, has_initial_state, cu, cu_kv, ssm_slots, indices, offsets, hold, width):
    _update_prefill_graph[(1,)](
        meta.active_rows,
        meta.key_lengths,
        meta.b1_cu_q_seq_len,
        requests,
        ready,
        has_initial_state,
        cu,
        cu_kv,
        ssm_slots,
        indices,
        offsets,
        len(indices),
        HOLD=hold,
        WIDTH=width,
        ROWS=requests.numel(),
        BLOCK=triton.next_power_of_2(len(indices)),
        num_warps=1,
    )


@triton.jit(do_not_specialize=["NUM_TOKENS", "COS_AXIS_STRIDE", "SIN_AXIS_STRIDE"])
def _combine_mrope(
    cos_ptr,
    sin_ptr,
    output_cos_ptr,
    output_sin_ptr,
    NUM_TOKENS,
    HALF_ROTARY_DIM: tl.constexpr,
    COS_AXIS_STRIDE,
    COS_TOKEN_STRIDE: tl.constexpr,
    COS_DIM_STRIDE: tl.constexpr,
    SIN_AXIS_STRIDE,
    SIN_TOKEN_STRIDE: tl.constexpr,
    SIN_DIM_STRIDE: tl.constexpr,
    HEIGHT_SECTION: tl.constexpr,
    WIDTH_SECTION: tl.constexpr,
    HAS_MROPE_AXES: tl.constexpr,
    BLOCK_ELEMENTS: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK_ELEMENTS + tl.arange(0, BLOCK_ELEMENTS)
    row, col = index // (2 * HALF_ROTARY_DIM), index % HALF_ROTARY_DIM
    axis = tl.full((BLOCK_ELEMENTS,), 0, tl.int32)
    if HAS_MROPE_AXES:
        height = (col % 3 == 1) & (col <= 3 * HEIGHT_SECTION)
        width = (col % 3 == 2) & (col <= 3 * WIDTH_SECTION)
        axis = tl.where(height, 1, tl.where(width, 2, 0))
    cosine = tl.load(
        cos_ptr + axis * COS_AXIS_STRIDE + row * COS_TOKEN_STRIDE + col * COS_DIM_STRIDE, row < NUM_TOKENS, 0
    )
    sine = tl.load(
        sin_ptr + axis * SIN_AXIS_STRIDE + row * SIN_TOKEN_STRIDE + col * SIN_DIM_STRIDE, row < NUM_TOKENS, 0
    )
    tl.store(output_cos_ptr + index, cosine, row < NUM_TOKENS)
    tl.store(output_sin_ptr + index, sine, row < NUM_TOKENS)


def combine_mrope(cos: torch.Tensor, sin: torch.Tensor, sections):
    num_tokens, half_rotary_dim = cos.shape[-2:]
    out_cos = cos.new_empty((num_tokens, 2 * half_rotary_dim))
    out_sin = torch.empty_like(out_cos)
    has_axes = cos.ndim == 3
    cos_strides, sin_strides = cos.stride(), sin.stride()
    if has_axes:
        height, width = sections[1], sections[2]
    else:
        cos_strides, sin_strides = (0, *cos_strides), (0, *sin_strides)
        height = width = 0
    _combine_mrope[(triton.cdiv(num_tokens * 2 * half_rotary_dim, 256),)](
        cos,
        sin,
        out_cos,
        out_sin,
        num_tokens,
        half_rotary_dim,
        *cos_strides,
        *sin_strides,
        height,
        width,
        has_axes,
        256,
    )
    return out_cos, out_sin
