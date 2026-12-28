import triton
import triton.language as tl

from lightllm.utils.device_utils import is_corex

QSA_POOL_TILE = 64


@triton.jit
def _normalize_rotate_query_kernel(
    query_ptr,
    weight_ptr,
    cos_ptr,
    sin_ptr,
    rotated_query_ptr,
    STRIDE: tl.constexpr,
    EPS: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    INDEX_HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    BLOCK_HEAD_DIM: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    col = tl.arange(0, BLOCK_HEAD_DIM)
    # 从打包的 [Q 头, K] 投影结果中直接读取 Q。按头归一化后，
    # 先舍入到激活值的数据类型，再执行 RoPE。
    src = query_ptr + row * STRIDE + head * INDEX_HEAD_DIM
    x = tl.load(src + col, col < INDEX_HEAD_DIM, 0).to(tl.float32)
    weight = tl.load(weight_ptr + col, col < INDEX_HEAD_DIM, 0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / INDEX_HEAD_DIM + EPS)
    x = ((x * inv) * (1.0 + weight)).to(query_ptr.dtype.element_ty)
    partner = tl.where(col < ROTARY_DIM // 2, col + ROTARY_DIM // 2, col - ROTARY_DIM // 2)
    other = tl.load(src + partner, col < ROTARY_DIM, 0).to(tl.float32)
    other_w = tl.load(weight_ptr + partner, col < ROTARY_DIM, 0).to(tl.float32)
    other = ((other * inv) * (1.0 + other_w)).to(query_ptr.dtype.element_ty).to(tl.float32)
    other = tl.where(col < ROTARY_DIM // 2, -other, other)
    cos = tl.load(cos_ptr + row * ROTARY_DIM + col, col < ROTARY_DIM, other=0).to(tl.float32)
    sin = tl.load(sin_ptr + row * ROTARY_DIM + col, col < ROTARY_DIM, other=0).to(tl.float32)
    left = (x.to(tl.float32) * cos).to(query_ptr.dtype.element_ty).to(tl.float32)
    right = (other * sin).to(query_ptr.dtype.element_ty).to(tl.float32)
    x = tl.where(col < ROTARY_DIM, left + right, x.to(tl.float32))
    tl.store(rotated_query_ptr + (row * NUM_QUERY_HEADS + head) * INDEX_HEAD_DIM + col, x, col < INDEX_HEAD_DIM)


@triton.jit(do_not_specialize=["query_start", "num_pool_blocks", "num_queries"])
def _compute_index_scores_kernel(
    query_ptr,
    pooled_keys_ptr,
    q_req_idx_ptr,
    q_kv_seq_len_ptr,
    req_to_token_indexs_ptr,
    scores_ptr,
    query_start,
    NUM_QUERY_HEADS: tl.constexpr,
    INDEX_HEAD_DIM: tl.constexpr,
    num_pool_blocks,
    REQ_TO_TOKEN_STRIDE: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    BLOCK_HEAD_DIM: tl.constexpr,
    BLOCK_POOLS: tl.constexpr,
    MIN_VISIBLE_POOLS: tl.constexpr,
    BLOCK_QUERIES: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
    SINGLE_HEADS: tl.constexpr,
    num_queries,
    KV_SLOTS_PER_POOL_ROW: tl.constexpr,
    STRIDED_DECODE: tl.constexpr,
):
    group = tl.program_id(0)
    rows = group * BLOCK_QUERIES + tl.arange(0, BLOCK_QUERIES)
    valid = rows < num_queries
    requests = tl.load(q_req_idx_ptr + query_start + rows, valid, 0).to(tl.int64)
    lengths = tl.load(q_kv_seq_len_ptr + query_start + rows, valid, 0) // COMPRESS_RATIO
    # 池数未超过 top-k 预算的行保留所有池，无需读取分数。
    # 若整个查询块都满足条件，则跳过逐请求循环。
    maximum = tl.max(lengths)
    if MIN_VISIBLE_POOLS > 0:
        if maximum < MIN_VISIBLE_POOLS:
            return
    # 即使序列很短，解码图也保留完整的分数行步长。
    # 只有按有效长度选择 top-k 的 ixFormer 实现允许不写入无效后缀。
    first_pool = tl.program_id(1)
    if STRIDED_DECODE:
        limit = tl.cdiv(tl.minimum(maximum, num_pool_blocks), BLOCK_POOLS)
        iterations = tl.cdiv(tl.maximum(limit - first_pool, 0), tl.num_programs(1))
    else:
        iterations = 1
    # 当前查询块遍历不同的池时，各查询所属的请求保持不变。
    first_request = tl.min(tl.where(valid, requests, 0x7FFFFFFF))
    shared_request = first_request == tl.max(tl.where(valid, requests, 0))
    for step in range(iterations):
        pool_id = first_pool + step * tl.num_programs(1)
        block = pool_id * BLOCK_POOLS + tl.arange(0, BLOCK_POOLS)
        col = tl.arange(0, BLOCK_HEAD_DIM)
        kv_positions = block * COMPRESS_RATIO + COMPRESS_RATIO - 1
        if shared_request:
            request = first_request
            scores = tl.full((BLOCK_QUERIES, BLOCK_POOLS), -float("inf"), tl.float32)
            if pool_id * BLOCK_POOLS < maximum:
                head = tl.arange(0, BLOCK_QUERIES * BLOCK_HEADS)
                query_rows = query_start + group * BLOCK_QUERIES + head // BLOCK_HEADS
                q = tl.load(
                    query_ptr
                    + (query_rows[:, None].to(tl.int64) * NUM_QUERY_HEADS + (head % BLOCK_HEADS)[:, None])
                    * INDEX_HEAD_DIM
                    + col[None, :],
                    (query_rows[:, None] < query_start + num_queries)
                    & (head[:, None] % BLOCK_HEADS < NUM_QUERY_HEADS) & (col[None, :] < INDEX_HEAD_DIM),
                    0.0,
                )
                key_rows = tl.load(
                    req_to_token_indexs_ptr + request * REQ_TO_TOKEN_STRIDE + kv_positions,
                    (block < maximum) & (block < num_pool_blocks),
                    0,
                ).to(tl.int64)
                key_rows //= KV_SLOTS_PER_POOL_ROW
                k = tl.load(
                    pooled_keys_ptr + key_rows[None, :] * INDEX_HEAD_DIM + col[:, None],
                    (block[None, :] < maximum) & (col[:, None] < INDEX_HEAD_DIM),
                    0.0,
                )
                logits = tl.dot(q, k, input_precision="ieee")
                scores = tl.sum(tl.maximum(logits, 0).reshape(BLOCK_QUERIES, BLOCK_HEADS, BLOCK_POOLS), 1) * (
                    INDEX_HEAD_DIM**-0.5
                )
                scores = tl.where(block[None, :] < lengths[:, None], scores, -float("inf"))
            tl.store(
                scores_ptr + rows[:, None].to(tl.int64) * num_pool_blocks + block[None, :],
                scores,
                valid[:, None]
                & (block[None, :] < num_pool_blocks)
                & ((MIN_VISIBLE_POOLS == 0) | (lengths[:, None] >= MIN_VISIBLE_POOLS)),
            )
        else:
            # 查询块可能跨越请求边界，因此块内查询可能使用不同的压缩键向量。
            for offset in range(BLOCK_QUERIES):
                row = group * BLOCK_QUERIES + offset
                if row < num_queries:
                    query_row = row + query_start
                    request = tl.load(q_req_idx_ptr + query_row).to(tl.int64)
                    visible = tl.load(q_kv_seq_len_ptr + query_row) // COMPRESS_RATIO

                    scores = tl.full((BLOCK_POOLS,), -float("inf"), tl.float32)
                    if (pool_id * BLOCK_POOLS < visible) & (visible >= MIN_VISIBLE_POOLS):
                        head = tl.arange(0, SINGLE_HEADS)
                        q = tl.load(
                            query_ptr
                            + (query_row.to(tl.int64) * NUM_QUERY_HEADS + head[:, None]) * INDEX_HEAD_DIM
                            + col[None, :],
                            (head[:, None] < NUM_QUERY_HEADS) & (col[None, :] < INDEX_HEAD_DIM),
                            other=0.0,
                        )
                        key_rows = tl.load(
                            req_to_token_indexs_ptr + request * REQ_TO_TOKEN_STRIDE + kv_positions,
                            (block < visible) & (block < num_pool_blocks),
                            other=0,
                        ).to(tl.int64)
                        key_rows //= KV_SLOTS_PER_POOL_ROW
                        k = tl.load(
                            pooled_keys_ptr + key_rows[None, :] * INDEX_HEAD_DIM + col[:, None],
                            (block[None, :] < visible) & (col[:, None] < INDEX_HEAD_DIM),
                            other=0.0,
                        )
                        logits = tl.dot(q, k, input_precision="ieee")
                        logits = tl.where(head[:, None] < NUM_QUERY_HEADS, tl.maximum(logits, 0), 0)
                        scores = tl.sum(logits, 0) * (INDEX_HEAD_DIM**-0.5)
                        scores = tl.where(block < visible, scores, -float("inf"))
                    tl.store(
                        scores_ptr + row.to(tl.int64) * num_pool_blocks + block,
                        scores,
                        (block < num_pool_blocks) & ((MIN_VISIBLE_POOLS == 0) | (visible >= MIN_VISIBLE_POOLS)),
                    )


@triton.jit
def _resolve_cutoff_ties(scores, dst, pos, pools, limit, BUDGET: tl.constexpr):
    # ixFormer 返回的候选没有固定顺序。多取一个池，只有末位并列时才扫描分数行。
    valid = pos < BUDGET
    values = tl.load(scores + pools, valid, float("inf"))
    extra = tl.load(dst + BUDGET)
    extra_score = tl.load(scores + extra)
    cutoff = tl.minimum(tl.min(values, 0), extra_score)
    tied = values == cutoff
    if tl.sum(tied.to(tl.int32), 0) + (extra_score == cutoff).to(tl.int32) == 1:
        pools = tl.where(tied, extra, pools)
    else:
        # 高于边界的池全部保留，并列名额按逻辑池号从小到大分配。
        keep = valid & (values > cutoff)
        offsets = tl.cumsum(keep.to(tl.int32), 0)
        tl.store(dst + offsets - 1, pools, keep)
        used = tl.sum(keep.to(tl.int32), 0)
        if extra_score > cutoff:
            tl.store(dst + used, extra)
            used += 1
        # 已选池中至少有一个并列项要剔除。凑足预算后无需扫描后续分数。
        start = 0
        while (used < BUDGET) & (start < limit):
            ids = start + tl.arange(0, 1024)
            v = tl.load(scores + ids, ids < limit, -float("inf"))
            hits = (v == cutoff).to(tl.int32)
            count = tl.sum(hits, 0)
            if count > 0:
                ranks = used + tl.cumsum(hits, 0)
                tl.store(dst + ranks - 1, ids, (hits != 0) & (ranks <= BUDGET))
                used += count
            start += 1024
        tl.debug_barrier()
        pools = tl.load(dst + pos, valid, 2147483647)
    return pools


@triton.jit(do_not_specialize=["query_start", "score_stride"])
def _expand_selected_pools_kernel(
    topk_pool_indices_ptr,
    scores_ptr,
    score_stride,
    q_req_idx_ptr,
    q_kv_seq_len_ptr,
    req_to_token_indexs_ptr,
    topk_mem_indices_ptr,
    query_start,
    NUM_TOPK_POOLS: tl.constexpr,
    POOL_BUDGET: tl.constexpr,
    REQ_TO_TOKEN_STRIDE: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    MAX_SELECTED_TOKENS: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    SORT_POOLS: tl.constexpr,
):
    row = tl.program_id(0)
    query_row = row + query_start
    request = tl.load(q_req_idx_ptr + query_row).to(tl.int64)
    visible = tl.load(q_kv_seq_len_ptr + query_row)
    complete = visible // COMPRESS_RATIO
    chosen = tl.minimum(complete, POOL_BUDGET)
    col = tl.arange(0, BLOCK_TOKENS)
    rank = col // COMPRESS_RATIO
    block = tl.full((BLOCK_TOKENS,), 0, tl.int64)
    if NUM_TOPK_POOLS > 0:
        # CoreX 的 top-k 返回顺序不固定。在临时缓冲区按逻辑池号排序，固定注意力的累加顺序。
        if SORT_POOLS:
            if complete > POOL_BUDGET:
                pos = tl.arange(0, triton.next_power_of_2(POOL_BUDGET))
                dst = topk_pool_indices_ptr + row * NUM_TOPK_POOLS
                ptr = dst + pos
                pools = tl.load(ptr, pos < POOL_BUDGET, 2147483647).to(tl.int32)
                if NUM_TOPK_POOLS > POOL_BUDGET:
                    pools = _resolve_cutoff_ties(
                        scores_ptr + row * score_stride, dst, pos, pools, complete, POOL_BUDGET
                    )
                tl.store(ptr, tl.sort(pools), pos < POOL_BUDGET)
                tl.debug_barrier()
        block = tl.load(
            topk_pool_indices_ptr + row.to(tl.int64) * NUM_TOPK_POOLS + rank,
            (complete > POOL_BUDGET) & (rank < chosen) & (col < MAX_SELECTED_TOKENS),
            other=0,
        ).to(tl.int64)
    # 完整池数未超过预算时，所有池都会保留，无需考虑分数和排名。
    block = tl.where(complete <= POOL_BUDGET, rank.to(tl.int64), block)
    full = col < chosen * COMPRESS_RATIO
    tail_col = col - chosen * COMPRESS_RATIO
    tail = (tail_col >= 0) & (tail_col < visible % COMPRESS_RATIO)
    position = tl.where(full, block * COMPRESS_RATIO + col % COMPRESS_RATIO, complete * COMPRESS_RATIO + tail_col)
    if req_to_token_indexs_ptr is None:
        slot = tl.where(full | tail, position, -1)
    else:
        slot = tl.load(
            req_to_token_indexs_ptr + request * REQ_TO_TOKEN_STRIDE + position,
            (col < MAX_SELECTED_TOKENS) & (full | tail),
            other=-1,
        )
    tl.store(topk_mem_indices_ptr + query_row.to(tl.int64) * MAX_SELECTED_TOKENS + col, slot, col < MAX_SELECTED_TOKENS)


def qsa_normalize_rotate_query(projected, weight, cos, sin, eps):
    tokens, width = projected.shape
    head_dim = weight.numel()
    heads = width // head_dim - 1
    output = projected.new_empty((tokens, heads, head_dim))
    # 在 MR-V100 上，单个 warp 会改变 RMS 归约顺序。索引头宽度为 128 时，
    # 使用两个 warp 的归一化结果与原先使用四个 warp 的结果一致。
    warps = 2 if is_corex() and head_dim == 128 else 4
    _normalize_rotate_query_kernel[(tokens, heads)](
        projected, weight, cos, sin, output, projected.stride(0), eps, heads,
        head_dim, cos.shape[1], triton.next_power_of_2(head_dim), num_warps=warps,
    )
    return output


def qsa_compute_scores(
    query,
    pooled_keys,
    requests,
    visible_lengths,
    indices,
    scores,
    first,
    compress_ratio,
    physical_stride,
    min_visible_pools=0,
    is_decode=False,
):
    count, blocks = scores.shape
    _, heads, head_dim = query.shape
    # 固定步数的 MTP 请求有 4 个查询，共用同一组压缩键向量。
    # 若按 16 行分块，就会跨越 4 个请求，从而退回逐行点积。
    strided_decode = is_decode and min_visible_pools > 0
    query_tile, warps = (16, 8) if count >= 64 and not strided_decode else (4, 4)
    # 同请求合并点积至少需要 16 行，非二次幂的头数按零补齐。
    head_tile = triton.next_power_of_2(heads)
    query_tile = min(query_tile, max(1, 128 // head_tile))
    pool_tiles = triton.cdiv(blocks, QSA_POOL_TILE)
    if strided_decode:
        pool_tiles = min(pool_tiles, 64)
    _compute_index_scores_kernel[(triton.cdiv(count, query_tile), pool_tiles)](
        query_ptr=query,
        pooled_keys_ptr=pooled_keys,
        q_req_idx_ptr=requests,
        q_kv_seq_len_ptr=visible_lengths,
        req_to_token_indexs_ptr=indices,
        # 即使设置了 do_not_specialize，CoreX 仍会按二维张量的行步长特化内核。
        # 这块连续的临时缓冲区已用 num_pool_blocks 计算偏移。
        scores_ptr=scores.view(-1),
        query_start=first,
        NUM_QUERY_HEADS=heads,
        INDEX_HEAD_DIM=head_dim,
        num_pool_blocks=blocks,
        REQ_TO_TOKEN_STRIDE=indices.shape[1],
        COMPRESS_RATIO=compress_ratio,
        BLOCK_HEAD_DIM=max(32, triton.next_power_of_2(head_dim)),
        BLOCK_POOLS=QSA_POOL_TILE,
        MIN_VISIBLE_POOLS=min_visible_pools,
        BLOCK_QUERIES=query_tile,
        BLOCK_HEADS=max(16 // query_tile, head_tile),
        SINGLE_HEADS=max(16, head_tile),
        num_queries=count,
        KV_SLOTS_PER_POOL_ROW=physical_stride,
        STRIDED_DECODE=strided_decode,
        num_warps=warps,
        num_stages=1,
    )


def qsa_expand_indices(
    selected, requests, visible_lengths, indices, output, first, block_budget, compress_ratio, scores=None
):
    count, topk = selected.shape
    width = output.shape[1]
    sort_pools = is_corex() and topk >= block_budget
    _expand_selected_pools_kernel[(count,)](
        topk_pool_indices_ptr=selected,
        scores_ptr=scores.view(-1) if scores is not None else None,
        score_stride=scores.shape[1] if scores is not None else 0,
        q_req_idx_ptr=requests,
        q_kv_seq_len_ptr=visible_lengths,
        req_to_token_indexs_ptr=indices,
        topk_mem_indices_ptr=output,
        query_start=first,
        NUM_TOPK_POOLS=topk,
        POOL_BUDGET=block_budget,
        REQ_TO_TOKEN_STRIDE=indices.shape[1] if indices is not None else 0,
        COMPRESS_RATIO=compress_ratio,
        MAX_SELECTED_TOKENS=width,
        BLOCK_TOKENS=triton.next_power_of_2(width),
        SORT_POOLS=sort_pools,
        num_warps=8 if sort_pools else 4,
    )
