import torch

from .gen_prefill_params import gen_cumsum_pad0_tensor


@torch.no_grad()
def gen_decode_params(b_seq_len: torch.Tensor):
    position_ids = torch.empty_like(b_seq_len, memory_format=torch.contiguous_format)
    b_q_seq_len = torch.empty(b_seq_len.shape[0], dtype=torch.int32, device=b_seq_len.device)
    b1_cu_q_seq_len, b1_cu_kv_seq_len = gen_cumsum_pad0_tensor(
        b_q_seq_len, b_seq_len, decode_positions=position_ids
    )
    return b_q_seq_len, b1_cu_q_seq_len, b_seq_len, b1_cu_kv_seq_len, position_ids
