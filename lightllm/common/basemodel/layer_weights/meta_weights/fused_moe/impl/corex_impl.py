from lightllm.common.basemodel.triton_kernel.fused_moe.corex_moe import direct_experts_, tiled_experts_
from lightllm.common.basemodel.triton_kernel.fused_moe.grouped_fused_moe import FFN_MOE_CHUNK_SIZE
from .triton_impl import FuseMoeTriton


class FuseMoeCorex(FuseMoeTriton):
    """CoreX 张量并行专家，按本地投影维度选择权重布局。"""

    down_block_size = 32

    def _fused_experts(
        self,
        input_tensor,
        w13,
        w2,
        topk_weights,
        topk_ids,
        router_logits=None,
        is_prefill=False,
        packed_output=False,
        limit=None,
        alpha=None,
        clamp_up_add_one=True,
    ):
        tokens, topk = topk_ids.shape
        if not tokens:
            return input_tensor
        hidden = input_tensor.contiguous()
        topk_ids = topk_ids.contiguous()
        topk_weights = topk_weights.contiguous()
        # 解码时多个 token 常选中同一专家，较小批次就能受益于分块矩阵乘法。
        tile_threshold = 8 if is_prefill is False else 49
        if w13.weight_scale is None and tokens < tile_threshold and limit is None:
            output = direct_experts_(
                hidden, w13.weight, w2.weight, topk_weights, topk_ids, packed_output=packed_output
            )
        else:
            # 行号表和中间张量用 32 位偏移，按最宽的一行限制每块的配对数。
            max_width = max(hidden.shape[1], w13.weight.shape[-2], w13.weight.shape[0])
            chunk_size = min(FFN_MOE_CHUNK_SIZE, (2**31 - 1) // (topk * max_width))
            # 多块无法独立完成整个 token 维度的转置，交由后续通信处理。
            packed_output = packed_output and tokens <= chunk_size
            for offset in range(0, tokens, chunk_size):
                chunk = slice(offset, offset + chunk_size)
                output = tiled_experts_(
                    hidden[chunk],
                    w13.weight,
                    w2.weight,
                    topk_weights[chunk],
                    topk_ids[chunk],
                    w13.weight_scale,
                    w2.weight_scale,
                    packed_output=packed_output,
                    limit=limit,
                    alpha=alpha,
                    clamp_up_add_one=clamp_up_add_one,
                )
        if packed_output:
            return output
        return input_tensor if hidden is input_tensor else input_tensor.copy_(hidden)


class FuseMoeCorexW8A8(FuseMoeCorex):
    """对 W8A8 专家的输入和中间激活值逐行动态量化。"""

    up_block_size = 128
    down_block_size = 64
