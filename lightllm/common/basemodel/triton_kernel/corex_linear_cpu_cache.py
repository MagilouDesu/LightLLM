import torch
import triton
import triton.language as tl


# 尾页的页号和就绪标志来自切片，只做标量读取，无需按地址对齐方式重复编译。
@triton.jit(do_not_specialize_on_alignment=["pages", "ready"])
def _copy_page_rows(
    device, host, rows, pages, ready, page_stride, rows_per_page, layer_stride,
    WIDTH: tl.constexpr, BLOCK: tl.constexpr,
):
    # 一个逻辑 CPU 页可包含多个物理 KV 页，尾页只搬运实际分配的部分。
    row = tl.program_id(0)
    layer = tl.program_id(1)
    page = row // rows_per_page
    page_id = tl.load(pages + page).to(tl.int64)
    if page_id < 0:
        return
    if ready is not None:
        if tl.load(ready + page):
            return
    src_row = tl.load(rows + row).to(tl.int64)
    col = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    local = device + layer * layer_stride.to(tl.int64) + src_row * WIDTH + col
    remote = host + page_id * page_stride + (layer * rows_per_page + row % rows_per_page) * WIDTH + col
    if ready is None:
        tl.store(local, tl.load(remote, col < WIDTH, other=0), col < WIDTH)
    else:
        tl.store(remote, tl.load(local, col < WIDTH, other=0), col < WIDTH)


def copy_corex_cpu_pages(manager, req_manager, buffers, state_ids, mem_indexes, pages, ready, cache, rank, page_tokens):
    """在共享 CPU 页和 CoreX 分页缓存间双向搬运。ready 仅在写入 CPU 时提供。"""
    config = manager.linear_config
    tp = config.tp_world_size
    page_size = manager.k_cache.shape[3]
    blocks = page_tokens // page_size
    block_ids = mem_indexes[::page_size] // page_size
    host = cache.view(torch.int32).flatten(1)
    offset = 0

    def transfer(tensor, rows, rows_per_page, parts):
        nonlocal offset
        # 按原始位模式复制，避免转换 BF16、FP32 和 token ID。
        layers, count = tensor.shape[:2]
        local = tensor.view(layers, count, -1).view(torch.int32)
        width = local.shape[-1]
        part_size = layers * rows_per_page * width
        replicas = tp // parts
        start = offset + rank // replicas * part_size
        offset += parts * part_size
        assert offset <= host.shape[1]
        # 重复的 KV 头及各 rank 相同的辅助状态只写一份，读取时各自恢复。
        if ready is not None and rank % replicas:
            return
        block = min(1024, triton.next_power_of_2(width))
        _copy_page_rows[(len(rows), layers, triton.cdiv(width, block))](
            local, host[:, start:], rows, pages, ready, host.stride(0), rows_per_page, local.stride(0), width, block
        )

    kv_parts = min(tp, config.full_att_all_num_kv_heads)
    for kv in (manager.k_cache, manager.v_cache):
        transfer(kv, block_ids, blocks, kv_parts)
    for state in (buffers.conv_state_cache.buffer, buffers.ssm_state_cache.buffer):
        transfer(state.unsqueeze(0), state_ids, 1, tp)
    for _, history in buffers.histories:
        transfer(history.unsqueeze(0), state_ids, 1, 1)
    for stride, tensors in req_manager.kv_slot_states.items():
        for tensor in tensors:
            transfer(tensor.view(1, -1, page_size // stride, *tensor.shape[1:]), block_ids, blocks, 1)
    assert triton.cdiv(offset, 4) * 4 == host.shape[1]
