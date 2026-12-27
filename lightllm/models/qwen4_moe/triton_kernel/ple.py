import torch
import triton
import triton.language as tl


@triton.jit
def _lookup_ple_rows(ids, weight, out, start, size, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    # 单个 TP 分片可能包含超过 2**31 个元素。
    local = tl.load(ids + row).to(tl.int64) - start
    col = tl.arange(0, BLOCK)
    valid = (local >= 0) & (local < size) & (col < WIDTH)
    value = tl.load(weight + local * WIDTH + col, valid, 0)
    tl.store(out + row * WIDTH + col, value, col < WIDTH)


def lookup_ple_rows(ids, weight, start):
    size, width = weight.shape
    out = weight.new_empty((ids.shape[0], ids.shape[1] * width))
    if ids.numel():
        _lookup_ple_rows[(ids.numel(),)](
            ids.contiguous(), weight, out, start, size, width, triton.next_power_of_2(width), num_warps=1
        )
    return out


def ple_gate(key, query, value, branches, mask):
    num_tokens, hidden_size = value.shape
    output = torch.empty_like(query)
    if num_tokens:
        _ple_gate_kernel[(num_tokens, branches)](
            key,
            query,
            value,
            mask,
            output,
            hidden_size,
            branches,
            triton.next_power_of_2(hidden_size),
        )
    return output


def add_ple_convolution_(conv_inputs, weight, metadata, cache, dilation, gated):
    num_tokens, conv_channels = conv_inputs.shape
    if num_tokens:
        block_features = 256
        _ple_conv_kernel[(num_tokens, triton.cdiv(conv_channels, block_features))](
            conv_inputs,
            gated,
            weight,
            metadata.query_starts if metadata.query_starts is not None else metadata.b1_cu_q_seq_len,
            metadata.query_rows,
            metadata.visible_lengths,
            cache,
            cache.shape[1] if cache is not None else 0,
            conv_channels,
            weight.shape[1],
            dilation,
            block_features,
        )


@triton.jit
def _ple_gate_kernel(
    key_ptr,
    query_ptr,
    value_ptr,
    token_mask_ptr,
    gated_ptr,
    HIDDEN_SIZE: tl.constexpr,
    NUM_STREAMS: tl.constexpr,
    BLOCK_HIDDEN: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    branch = tl.program_id(1)
    col = tl.arange(0, BLOCK_HIDDEN)
    offset = token * NUM_STREAMS * HIDDEN_SIZE + branch * HIDDEN_SIZE + col
    key = tl.load(key_ptr + offset, col < HIDDEN_SIZE, other=0).to(tl.float32)
    query = tl.load(query_ptr + offset, col < HIDDEN_SIZE, other=0).to(tl.float32)

    product = (key * query).to(key_ptr.dtype.element_ty).to(tl.float32)
    dot = tl.sum(product, 0).to(key_ptr.dtype.element_ty).to(tl.float32)
    dot = (dot / tl.sqrt(HIDDEN_SIZE * 1.0)).to(key_ptr.dtype.element_ty).to(tl.float32)
    magnitude = tl.maximum(tl.abs(dot), 1e-6).to(key_ptr.dtype.element_ty).to(tl.float32)
    root = tl.sqrt(magnitude).to(key_ptr.dtype.element_ty).to(tl.float32)
    signed = tl.where(dot > 0, root, tl.where(dot < 0, -root, 0.0))
    gate = tl.sigmoid(signed).to(key_ptr.dtype.element_ty).to(tl.float32)
    value = tl.load(value_ptr + token * HIDDEN_SIZE + col, col < HIDDEN_SIZE, other=0).to(tl.float32)
    keep = tl.load(token_mask_ptr + token)
    result = tl.where(keep, value * gate, 0.0)
    tl.store(gated_ptr + offset, result, col < HIDDEN_SIZE)


@triton.jit
def _ple_conv_kernel(
    conv_inputs_ptr,
    gated_ptr,
    conv_weight_ptr,
    query_starts,
    request_ids,
    lengths,
    cache,
    CAP: tl.constexpr,
    FEATURE_WIDTH: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    DILATION: tl.constexpr,
    BLOCK_FEATURES: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK_FEATURES + tl.arange(0, BLOCK_FEATURES)
    start = tl.load(query_starts + token)
    if cache is not None:
        request = tl.load(request_ids + token).to(tl.int64)
        length = tl.load(lengths + token)
    history_len: tl.constexpr = (KERNEL_SIZE - 1) * DILATION
    position = token - start
    acc = tl.full((BLOCK_FEATURES,), 0, tl.float32)
    for tap in tl.static_range(KERNEL_SIZE):
        source = position - history_len + tap * DILATION
        current = tl.load(
            conv_inputs_ptr + (start + source) * FEATURE_WIDTH + col, (col < FEATURE_WIDTH) & (source >= 0), other=0
        )
        if cache is not None and tap < KERNEL_SIZE - 1:
            # 每个查询都有自己的可见长度，包括投机解码的 token。
            # 填充查询的长度为零，无需读取历史数据。
            pos = length - 1 - history_len + tap * DILATION
            previous = tl.load(
                cache + (request * CAP + pos % CAP) * FEATURE_WIDTH + col,
                (col < FEATURE_WIDTH) & (source < 0) & (pos >= 0),
                other=0,
            )
            current = tl.where(source >= 0, current, previous)
        value = current.to(tl.float32)
        weight = tl.load(conv_weight_ptr + col * KERNEL_SIZE + tap, col < FEATURE_WIDTH, other=0).to(tl.float32)
        acc = acc + value * weight

    conv = acc.to(conv_inputs_ptr.dtype.element_ty).to(tl.float32)
    activated = (conv * tl.sigmoid(conv)).to(conv_inputs_ptr.dtype.element_ty).to(tl.float32)
    offset = token * FEATURE_WIDTH + col
    gated = tl.load(gated_ptr + offset, col < FEATURE_WIDTH, other=0).to(tl.float32)
    tl.store(gated_ptr + offset, gated + activated, col < FEATURE_WIDTH)


@triton.jit
def _store_ple_history(inputs, cu, rows, lengths, cache, CAP: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offset = tl.program_id(1)
    request = tl.load(rows + row).to(tl.int64)
    start = tl.load(cu + row)
    end = tl.load(cu + row + 1)
    if (request >= 0) & (offset < end - start):
        src = end - 1 - offset
        pos = tl.load(lengths + row) - 1 - offset
        col = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
        value = tl.load(inputs + src * WIDTH + col, col < WIDTH, 0)
        tl.store(cache + (request * CAP + pos % CAP) * WIDTH + col, value, col < WIDTH)


def store_ple_history(inputs, metadata, cache):
    _, capacity, width = cache.shape
    _store_ple_history[(metadata.active_rows.numel(), capacity, triton.cdiv(width, 256))](
        inputs,
        metadata.b1_cu_q_seq_len,
        metadata.active_rows,
        metadata.key_lengths,
        cache,
        capacity,
        width,
        256,
    )
