import torch
import triton
import triton.language as tl


@triton.jit
def _block_maxima(probs, maxima, WIDTH: tl.constexpr, BLOCK: tl.constexpr, GROUP: tl.constexpr):
    blocks_per_row: tl.constexpr = (WIDTH + BLOCK - 1) // BLOCK
    groups: tl.constexpr = (blocks_per_row + GROUP - 1) // GROUP
    pid = tl.program_id(0)
    row = (pid // groups).to(tl.int64)
    blocks = pid % groups * GROUP + tl.arange(0, GROUP)
    valid = blocks < blocks_per_row
    cols = blocks[:, None] * BLOCK + tl.arange(0, BLOCK)[None, :]
    mask = cols < WIDTH if WIDTH % BLOCK else valid[:, None]
    values = tl.load(probs + row * WIDTH + cols, mask, other=-float("inf"))
    largest = tl.max(values, axis=1)
    # torch.topk 会优先选取 NaN，因此含 NaN 的块也要优先进入候选集。
    has_nan = tl.sum((values != values).to(tl.int32), axis=1) > 0
    tl.store(maxima + row * blocks_per_row + blocks, tl.where(has_nan, float("nan"), largest), valid)


@triton.jit(do_not_specialize=["k"])
def _stable_prefix(X, BLOCK_IDS, VALUES, IDS, k, WIDTH: tl.constexpr, BLOCK: tl.constexpr, SIZE: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, SIZE)
    if BLOCK_IDS is None:
        valid = lane < WIDTH
        idx = lane
    else:
        valid = lane < k * BLOCK
        block = tl.load(BLOCK_IDS + row * k + lane // BLOCK, valid, 0)
        idx = block * BLOCK + lane % BLOCK
        if WIDTH % BLOCK:
            valid = valid & (idx < WIDTH)

    # 非负 FP32 概率可按位模式排序。NaN 优先，
    # 概率相同时优先选择词表 ID 较小的 token，跨块也遵循这一规则。
    x = tl.load(X + row.to(tl.int64) * WIDTH + idx, valid, 0.0)
    bits = tl.where(x != x, 0x7FFFFFFF, x.to(tl.int32, bitcast=True) & 0x7FFFFFFF)
    key = (bits.to(tl.int64) << 18) | (0x3FFFF - idx)
    key = tl.where(valid, key, -1)
    for i in range(k):
        best = tl.max(key, 0)
        selected = 0x3FFFF - (best & 0x3FFFF).to(tl.int32)
        tl.store(IDS + row * k + i, selected)
        if VALUES is not None:
            tl.store(VALUES + row * k + i, (best >> 18).to(tl.int32).to(tl.float32, bitcast=True))
        key = tl.where(key == best, -1, key)


def topk_decode_probs(probs: torch.Tensor, k: int, *, stable: bool = False):
    rows, vocab_size = probs.shape
    probs = probs.contiguous()
    block = 128
    blocks_per_row = triton.cdiv(vocab_size, block)
    if not stable and (vocab_size % block or not 0 < k <= min(32, blocks_per_row)):
        return probs.topk(k, dim=1)

    maxima = probs.new_empty((rows, blocks_per_row))
    groups = triton.cdiv(blocks_per_row, 16)
    _block_maxima[(rows * groups,)](probs, maxima, vocab_size, block, 16, num_warps=4)

    if stable and probs.dtype == torch.float32 and 0 < k <= 32 and k <= blocks_per_row <= 2048:
        # 18 位词表 ID 可覆盖 2048 个块，第二轮最多处理 32 个候选块。
        # 将 k 作为运行时参数，使不同 top-k 的请求复用同一组内核。
        blocks = probs.new_empty((rows, k), dtype=torch.int32)
        values = probs.new_empty((rows, k))
        ids = probs.new_empty((rows, k), dtype=torch.long)
        _stable_prefix[(rows,)](maxima, None, None, blocks, k, blocks_per_row, block, 2048, num_warps=8, num_stages=1)
        _stable_prefix[(rows,)](probs, blocks, values, ids, k, vocab_size, block, 4096, num_warps=8, num_stages=1)
        return values, ids

    # 保留块各有一个 token 的概率大于或等于被丢弃块的最大值，因此只需保留 k 个块。
    # 块最大值相同时，稳定排序优先保留词表中靠前的块。
    best_blocks = maxima.argsort(dim=1, descending=True, stable=True)[:, :k]
    block_ids = best_blocks.sort(dim=1).values
    # 按原词表顺序收集候选 token，保留概率相同的 token 之间的相对顺序。
    if vocab_size % block:
        probs = torch.nn.functional.pad(probs, (0, -vocab_size % block), value=-float("inf"))
    candidates = probs.view(rows, blocks_per_row, block).gather(1, block_ids.unsqueeze(-1).expand(-1, -1, block))
    candidates = candidates.flatten(1)
    if stable:
        # CoreX 对完整词表排序时，概率相同的 token 按 ID 升序排列。
        # 单独使用 topk 可能在截断位置选中不同的 token。
        values, local_ids = candidates.sort(dim=1, descending=True, stable=True)
        values, local_ids = values[:, :k].contiguous(), local_ids[:, :k]
    else:
        values, local_ids = candidates.topk(k, dim=1)
    token_ids = block_ids.gather(1, local_ids // block) * block + local_ids % block
    return values, token_ids
