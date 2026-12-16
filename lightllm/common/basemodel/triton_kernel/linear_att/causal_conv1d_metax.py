from functools import lru_cache
from typing import Optional

import torch

from lightllm.utils.log_utils import init_logger
from .causal_conv1d import (
    _apply_packed_varlen,
    _causal_conv1d_fn_default,
    _causal_conv1d_fn_pytorch,
)

logger = init_logger(__name__)


@lru_cache(maxsize=1)
def _get_metax_ops():
    try:
        import causal_conv1d
    except ImportError:
        logger.info("MetaX causal_conv1d kernels are unavailable. Using the default implementation.")
        return None, None

    # 部分版本只提供预填充算子。
    return getattr(causal_conv1d, "causal_conv1d_fn", None), getattr(causal_conv1d, "causal_conv1d_update", None)


def _to_channel_last(x: torch.Tensor) -> torch.Tensor:
    if x.stride(-2) == 1:
        return x
    return x.transpose(-1, -2).contiguous().transpose(-1, -2)


def _maca_run_one_varlen_seq(
    fwd,
    seq: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    init_state: Optional[torch.Tensor],
    activation: Optional[str],
    need_final_state: bool,
):
    x_b = _to_channel_last(seq.unsqueeze(0))
    if not need_final_state and init_state is None:
        out = fwd(x_b, weight, bias, activation=activation)
        return out[0], None

    state_len = weight.shape[1] - 1
    if init_state is None:
        init_cl = _to_channel_last(
            torch.zeros(1, seq.shape[0], state_len, device=seq.device, dtype=seq.dtype)
        )
    else:
        init_cl = _to_channel_last(init_state.unsqueeze(0).contiguous())
    final = torch.empty_like(init_cl)
    out, final_states = fwd(
        x_b,
        weight,
        bias,
        initial_states=init_cl,
        return_final_states=True,
        final_states_out=final,
        activation=activation,
    )
    return out[0], final_states[0]


def causal_conv1d_fn_metax(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    query_start_loc: Optional[torch.Tensor] = None,
    cache_indices: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
    conv_states: Optional[torch.Tensor] = None,
    activation: Optional[str] = "silu",
    pad_slot_id: int = -1,
    max_q_seq_len: Optional[int] = None,
):
    fwd, _ = _get_metax_ops()
    if fwd is None:
        return _causal_conv1d_fn_default(
            x,
            weight,
            bias,
            query_start_loc,
            cache_indices,
            has_initial_state,
            conv_states,
            activation,
            pad_slot_id,
            max_q_seq_len=max_q_seq_len,
        )

    if x.stride(-1) != 1:
        x = x.contiguous()

    # MetaX 算子使用 (B, D, L) 布局，变长输入逐条执行。
    if query_start_loc is None:
        return _causal_conv1d_fn_pytorch(
            x,
            weight,
            bias=bias,
            query_start_loc=None,
            cache_indices=cache_indices,
            has_initial_state=has_initial_state,
            conv_states=conv_states,
            activation=activation,
            pad_slot_id=pad_slot_id,
        )

    need_state = conv_states is not None

    def _run_one(seq: torch.Tensor, init):
        return _maca_run_one_varlen_seq(fwd, seq, weight, bias, init, activation, need_state)

    return _apply_packed_varlen(
        x,
        query_start_loc,
        cache_indices,
        has_initial_state,
        conv_states,
        pad_slot_id,
        weight.shape[1] - 1,
        _run_one,
    )
