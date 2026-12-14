import os

import torch


def _short_mlu_decode(q, k, max_kv_seq_len):
    return (
        q.device.type == "mlu"
        and os.getenv("LIGHTLLM_MLU_SHORT_MHA") == "1"
        and q.dtype == k.dtype == torch.float16
        and q.shape[1:] == k.shape[1:] == (32, 128)
        and max_kv_seq_len <= 1024
    )


def token_decode_attention_flash_decoding(q, infer_state, cache_k, cache_v, out=None, alloc_tensor_func=torch.empty):
    BLOCK_SEQ = 256
    batch_size = infer_state.batch_size
    max_kv_seq_len = infer_state.max_kv_seq_len
    q_head_num, head_dim = q.shape[1], q.shape[2]
    # For short MLU MHA requests, consume a whole 256-token partition at once.
    short_mlu = _short_mlu_decode(q, cache_k, max_kv_seq_len)
    calcu_shape1 = (batch_size, q_head_num, head_dim)

    from .flash_decoding_stage1 import flash_decode_stage1
    from .flash_decoding_stage2 import flash_decode_stage2

    o_tensor = alloc_tensor_func(q.shape, q.dtype, q.device) if out is None else out

    mid_o = alloc_tensor_func(
        [batch_size, q_head_num, max_kv_seq_len // BLOCK_SEQ + 1, head_dim], dtype=torch.float32, device=q.device
    )
    mid_o_logexpsum = alloc_tensor_func(
        [batch_size, q_head_num, max_kv_seq_len // BLOCK_SEQ + 1], dtype=torch.float32, device=q.device
    )

    flash_decode_stage1(
        q.view(calcu_shape1),
        cache_k,
        cache_v,
        infer_state.req_manager.req_to_token_indexs,
        infer_state.b_req_idx,
        infer_state.b_seq_len,
        infer_state.max_kv_seq_len,
        mid_o,
        mid_o_logexpsum,
        BLOCK_SEQ,
        block_n=BLOCK_SEQ if short_mlu else 16,
    )
    flash_decode_stage2(
        mid_o,
        mid_o_logexpsum,
        infer_state.b_seq_len,
        o_tensor.view(calcu_shape1),
        BLOCK_SEQ,
        num_warps=1 if short_mlu else 4,
    )
    return o_tensor
