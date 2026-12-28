import torch
import triton
import triton.language as tl


@triton.jit
def softmax_topk_kernel(
    topk_weights_ptr,
    topk_indices_ptr,
    gating_output_ptr,
    input_row_stride,
    input_col_stride,
    output_weights_row_stride,
    output_indices_row_stride,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    top_k: tl.constexpr,
    NEED_MASK: tl.constexpr,
    RENORM: tl.constexpr,
    SHARED_GATE: tl.constexpr,
    ROUTED_SCALING_FACTOR: tl.constexpr,
):
    row_idx = tl.program_id(0)

    row_input_ptr = gating_output_ptr + row_idx * input_row_stride
    row_weights_ptr = topk_weights_ptr + row_idx * output_weights_row_stride
    row_indices_ptr = topk_indices_ptr + row_idx * output_indices_row_stride

    offsets = tl.arange(0, BLOCK_SIZE)
    if NEED_MASK:
        mask = offsets < n_cols
        values = tl.load(row_input_ptr + offsets * input_col_stride, mask=mask, other=-float("inf"))
    else:
        values = tl.load(row_input_ptr + offsets * input_col_stride)

    values = values.to(tl.float32)
    current_max = tl.max(values, axis=0)
    values = values - current_max
    numerators = tl.exp(values)
    denom = tl.sum(numerators, axis=0)

    sum_prob = 0.0
    for i in range(top_k):
        logit = tl.max(values, axis=0)
        idx = tl.argmax(values, axis=0)

        prob = tl.exp(logit) / denom
        sum_prob += prob

        ptr_w = row_weights_ptr + i
        ptr_i = row_indices_ptr + i

        # 路由权重在归一化完成后缩放，共享门控始终单独计算。
        tl.store(ptr_w, prob if RENORM else prob * ROUTED_SCALING_FACTOR)
        tl.store(ptr_i, idx)

        values = tl.where(offsets == idx, -float("inf"), values)

    if RENORM:
        sum_prob = tl.where(sum_prob < 1e-8, 1e-8, sum_prob)
        topk_offd = tl.arange(0, BLOCK_TOPK)
        topk_mask = topk_offd < top_k
        prob = tl.load(row_weights_ptr + topk_offd, mask=topk_mask, other=0.0)
        prob = prob / sum_prob
        tl.store(row_weights_ptr + topk_offd, prob * ROUTED_SCALING_FACTOR, mask=topk_mask)
    if SHARED_GATE:
        # 最后一个门控值属于共享专家，不参与 top-k 选择。
        gate = tl.load(row_input_ptr + n_cols * input_col_stride).to(tl.float32)
        tl.store(row_weights_ptr + top_k, tl.sigmoid(gate))
        tl.store(row_indices_ptr + top_k, n_cols)
    return


def softmax_topk(
    gating_output: torch.Tensor,
    topk: int,
    renorm: bool = False,
    *,
    shared_gate: bool = False,
    routed_scaling_factor: float = 1.0,
):
    assert gating_output.dim() == 2, "The dim of gating_output must be 2."
    num_tokens, num_experts = gating_output.shape
    device = gating_output.device

    # 内核读取后统一转为 FP32，保留原张量的行步长。
    num_experts -= shared_gate
    width = topk + shared_gate
    topk_vals = torch.empty((num_tokens, width), dtype=torch.float32, device=device)
    topk_idxs = torch.empty((num_tokens, width), dtype=torch.int32, device=device)

    BLOCK_SIZE = triton.next_power_of_2(num_experts)
    NEED_MASK = BLOCK_SIZE != num_experts

    num_warps = min(max(1, (BLOCK_SIZE // 8 // 32)), 16)

    grid = (num_tokens,)
    softmax_topk_kernel[grid](
        topk_vals,
        topk_idxs,
        gating_output,
        *gating_output.stride(),
        topk_vals.stride(0),
        topk_idxs.stride(0),
        num_experts,
        BLOCK_SIZE=BLOCK_SIZE,
        BLOCK_TOPK=triton.next_power_of_2(topk),
        top_k=topk,
        NEED_MASK=NEED_MASK,
        RENORM=renorm,
        SHARED_GATE=shared_gate,
        ROUTED_SCALING_FACTOR=routed_scaling_factor,
        num_warps=num_warps,
    )

    return topk_vals, topk_idxs
