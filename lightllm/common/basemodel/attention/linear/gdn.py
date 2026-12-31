import dataclasses
from functools import lru_cache
import torch
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Optional
from ..base_att import BaseAttBackend, BasePrefillAttState, BaseDecodeAttState, AttControl
from lightllm.utils.envs_utils import get_env_start_args
from lightllm.utils.device_utils import is_corex, is_maca
from lightllm.common.basemodel.triton_kernel.linear_att.causal_conv1d import causal_conv1d_fn
from lightllm.common.basemodel.triton_kernel.linear_att.fused_gdn_gating import fused_gdn_gating
from lightllm.common.basemodel.triton_kernel.linear_att.gdn_decode_pack import conv_pack_gdn_decode_inputs
from lightllm.common.basemodel.triton_kernel.linear_att.mtp_fused_recurrent import (
    compact_state_fits,
    mtp_fused_recurrent_gated_delta_rule,
)
from lightllm.common.basemodel.triton_kernel.linear_att.mtp_state_params import (
    build_dynamic_mtp_linear_att_state_params,
)
from lightllm.common.basemodel.triton_kernel.linear_att.fla.ops import (
    fused_recurrent_gated_delta_rule,
)
from lightllm.common.basemodel.triton_kernel.linear_att.fla.ops.index import chunk_layout
from lightllm.common.basemodel.triton_kernel.linear_att.fla.ops.l2norm import USE_DEFAULT_FLA_NORM, pack_qkv_l2norm

if TYPE_CHECKING:
    from lightllm.common.basemodel.basemodel import TpPartBaseModel
    from lightllm.common.basemodel.infer_struct import InferStateInfo
    from lightllm.models.qwen3next.infer_struct import Qwen3NextInferStateInfo
    from lightllm.models.qwen3next.layer_infer.transformer_layer_infer import Qwen3NextTransformerLayerWeight


class LinearAttBackend(BaseAttBackend, ABC):
    def __init__(self, model: "TpPartBaseModel"):
        super().__init__(model=model)
        self._init_linear_layer_metadata(network_config=model.config, tp_world_size=model.tp_world_size_)
        self.prefill_kernel = self.get_prefill_kernel()

    @abstractmethod
    def get_prefill_kernel(self):
        pass

    def _init_linear_layer_metadata(self, network_config, tp_world_size):
        start_args = get_env_start_args()
        self.mtp_step = start_args.mtp_step

        # Linear attention specific dimensions
        self.num_v_heads = network_config["linear_num_value_heads"]
        self.num_k_heads = network_config["linear_num_key_heads"]
        self.head_k_dim = network_config["linear_key_head_dim"]
        self.head_v_dim = network_config["linear_value_head_dim"]
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_kernel_dim = network_config["linear_conv_kernel_dim"]
        self.activation = network_config["hidden_act"]

        # Tensor parallelism dimensions
        self.tp_num_k_heads = self.num_k_heads // tp_world_size
        self.tp_num_v_heads = self.num_v_heads // tp_world_size
        self.tp_key_dim = self.key_dim // tp_world_size
        self.tp_value_dim = self.value_dim // tp_world_size
        self.tp_qkv_dim = self.tp_key_dim * 2 + self.tp_value_dim
        self.tp_qkvz_dim = self.tp_qkv_dim + self.tp_value_dim
        self.tp_qkvzb_dim = self.tp_qkvz_dim + self.tp_num_v_heads

        assert self.num_k_heads % tp_world_size == 0, "num_k_heads must be divisible by tp_world_size"
        assert self.num_v_heads % self.num_k_heads == 0, "num_v_heads must be divisible by num_k_heads"
        self.num_v_heads_per_k_head = self.num_v_heads // self.num_k_heads

        # SSM state dtype optimization
        ssm_dtype_dict = {"bfloat16": torch.bfloat16, "float32": torch.float32}
        self.ssm_state_dtype = ssm_dtype_dict.get(start_args.linear_att_ssm_data_type, torch.bfloat16)
        # 主模型固定步数验证时，槽 0 存完整状态，其余槽存增量。
        self.compact_mtp_state = (
            is_maca()
            and not self.model.is_mtp_draft_model
            and not start_args.mtp_dynamic_verify
            and self.ssm_state_dtype == torch.float32
            and compact_state_fits(self.head_k_dim, self.head_v_dim, self.num_v_heads_per_k_head)
        )

        return

    def _split_qkvzba(self, mixed_qkvzba):
        qkv_dim, z_end, b_end = self.tp_qkv_dim, self.tp_qkvz_dim, self.tp_qkvzb_dim
        mixed_qkv = mixed_qkvzba[:, :qkv_dim]
        z = mixed_qkvzba[:, qkv_dim:z_end].view(-1, self.tp_num_v_heads, self.head_v_dim)
        b = mixed_qkvzba[:, z_end:b_end]
        a = mixed_qkvzba[:, b_end:]
        return mixed_qkv, z, b, a

    def _rearrange_mixed_qkv(self, mixed_qkv, decode=False):
        # 保留上游单步解码的批次维度，预填充与 MTP 将查询打包成一条序列。
        query, key, value = torch.split(
            mixed_qkv,
            [self.tp_key_dim, self.tp_key_dim, self.tp_value_dim],
            dim=-1,
        )
        batch, length = (query.shape[0], 1) if decode else (1, query.shape[0])
        query = query.view(batch, length, self.tp_num_k_heads, self.head_k_dim)
        key = key.view(batch, length, self.tp_num_k_heads, self.head_k_dim)
        value = value.view(batch, length, self.tp_num_v_heads, self.head_v_dim)
        return query, key, value

    def create_att_prefill_state(self, infer_state: "InferStateInfo") -> "LinearAttPrefillAttState":
        return LinearAttPrefillAttState(backend=self, infer_state=infer_state)

    def create_att_decode_state(self, infer_state: "InferStateInfo") -> "LinearAttDecodeAttState":
        return LinearAttDecodeAttState(backend=self, infer_state=infer_state)


@dataclasses.dataclass
class LinearAttPrefillAttState(BasePrefillAttState):

    b_conv_buffer_idx: torch.Tensor = None
    b_ssm_buffer_idx: torch.Tensor = None
    chunk_indices: torch.Tensor = None
    snapshot = None
    has_initial_state: torch.Tensor = None

    def init_state(self):
        # 每次 _prefill 都会在 runtime infer_state 上调用 init_state。
        # prefill cuda graph 回调必须走 new_infer_state.prefill_att_state1，
        # 才能读到这里按当前 batch（含 token padding 后的 dummy request）更新的索引。
        self.b_conv_buffer_idx = self.infer_state.b_req_idx
        self.b_ssm_buffer_idx = self.infer_state.req_manager.get_ssm_state_index(self.b_conv_buffer_idx)
        self.has_initial_state = self.infer_state.b_ready_cache_len > 0
        lengths = getattr(self.infer_state, "prefill_q_lengths", None)
        if lengths is not None and is_maca():
            chunk_layout(self.infer_state.b1_cu_q_seq_len).lengths = lengths
        return

    def prefill_att(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        att_control: AttControl = AttControl(),
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        assert att_control.linear_att_prefill, "linear_att_prefill must be True for Linear prefill attention"
        assert att_control.linear_att_prefill_dict is not None, "linear_att_prefill_dict is required"

        linear_att_dict = att_control.linear_att_prefill_dict
        mixed_qkvzba: torch.Tensor = linear_att_dict["mixed_qkvzba"]
        layer_weight = linear_att_dict["layer_weight"]
        layer_num = linear_att_dict["layer_num"]
        backend: LinearAttBackend = self.backend

        conv_states, ssm_states, _ = self.infer_state.req_manager.get_mamba_cache(layer_num)
        # Prefill 只读写已提交的卷积窗口。
        if backend.mtp_step > 0:
            if conv_states.shape[-1] == backend.tp_qkv_dim:
                conv_states = conv_states[:, : backend.conv_kernel_dim - 1, :]
            else:
                conv_states = conv_states[:, :, : -backend.mtp_step]
        mixed_qkv, z, b, a = backend._split_qkvzba(mixed_qkvzba)
        core_attn_out = self._gdn_prefill_kernel(
            mixed_qkv, conv_states, ssm_states, a, b, self.infer_state, layer_weight
        )
        return core_attn_out, z

    def _gdn_prefill_kernel(
        self,
        mixed_qkv: torch.Tensor,
        conv_states: torch.Tensor,
        ssm_states: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        infer_state: "Qwen3NextInferStateInfo",
        layer_weight: "Qwen3NextTransformerLayerWeight",
    ):
        g, beta = fused_gdn_gating(layer_weight.linear_A_log.weight, a, b, layer_weight.linear_dt_bias.weight)
        checkpoint = None
        if self.snapshot is not None:
            checkpoint = self.snapshot.capture_gdn(layer_weight.layer_num_, mixed_qkv)
        mixed_qkv = mixed_qkv.transpose(0, 1)

        backend: LinearAttBackend = self.backend
        out_tensor = causal_conv1d_fn(
            mixed_qkv,
            layer_weight.linear_conv1d.mm_param.weight,
            bias=layer_weight.linear_conv1d.bias,
            query_start_loc=infer_state.b1_cu_q_seq_len,
            chunk_indices=self.chunk_indices,
            cache_indices=self.b_conv_buffer_idx,
            has_initial_state=self.has_initial_state,
            conv_states=conv_states,
            activation=backend.activation,
            max_q_seq_len=getattr(infer_state, "max_q_seq_len", None),
        )
        mixed_qkv = out_tensor.transpose(0, 1)

        # CoreX 分块预填充直接生成连续的 Q、K、V，避免逐个拷贝后再归一化。
        packed = self.chunk_indices is not None and not USE_DEFAULT_FLA_NORM
        if packed:
            query, key, value = pack_qkv_l2norm(
                mixed_qkv, backend.tp_num_k_heads, backend.head_k_dim, backend.tp_num_v_heads, backend.head_v_dim
            )
        else:
            query, key, value = backend._rearrange_mixed_qkv(mixed_qkv)
        inputs = dict(
            q=query,
            k=key,
            v=value,
            g=g.unsqueeze(0),
            beta=beta.unsqueeze(0),
            cu_seqlens=infer_state.b1_cu_q_seq_len,
        )
        if query.device.type == "npu":
            from lightllm.common.basemodel.triton_kernel.linear_att.fla.ops.fused_recurrent_npu import (
                fused_recurrent_gated_delta_rule_npu,
            )

            return fused_recurrent_gated_delta_rule_npu(
                **inputs,
                initial_state=ssm_states,
                state_indices=self.b_ssm_buffer_idx,
                use_qk_l2norm_in_kernel=True,
            )

        # 分块路径按请求槽位原地更新状态，计算图中的空段跳过写回。
        if self.chunk_indices is not None:
            output, _ = backend.prefill_kernel(
                **inputs,
                initial_state=ssm_states,
                state_indices=self.b_ssm_buffer_idx,
                output_final_state=True,
                use_qk_l2norm_in_kernel=not packed,
                checkpoint=checkpoint,
            )
            return output

        # 其他后端按请求取出初始状态，并将最终状态转换为缓存精度后写回。
        initial_state = ssm_states[self.b_ssm_buffer_idx]
        if query.device.type == "mlu":
            from .mlu_gdn import mlu_chunk_gated_delta_rule

            output, final_state = mlu_chunk_gated_delta_rule(**inputs, initial_state=initial_state)
        else:
            output, final_state = backend.prefill_kernel(
                **inputs, initial_state=initial_state, output_final_state=True, use_qk_l2norm_in_kernel=True
            )
        ssm_states[self.b_ssm_buffer_idx] = final_state.to(ssm_states.dtype, copy=False)
        return output


@lru_cache(maxsize=128)
def _mtp_offsets(end: int, step: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    # 只读偏移由同一设备上的各批次共享，图回放时相同地址无需再次拷贝。
    return torch.arange(0, end, step, device=device, dtype=dtype)


@dataclasses.dataclass
class LinearAttDecodeAttState(BaseDecodeAttState):

    b_conv_buffer_idx: torch.Tensor = None
    b_ssm_buffer_idx: torch.Tensor = None
    b1_mtp_cu_q_seq_len: torch.Tensor = None
    fixed_mtp_size: int = 0
    b_num_accepted_tokens: torch.Tensor = None
    b_accepted_ssm_state_indices: Optional[torch.Tensor] = None

    def init_state(self):
        draft_step = self.backend.model.mtp_manager.get_decode_draft_step(self.backend.model.is_mtp_draft_model)
        if draft_step == 0 and self.backend.mtp_step == 0:
            self._init_normal_decode_state()
        elif self.backend.uses_dynamic_spec_verify_layout():
            self._init_dynamic_mtp_decode_state(draft_step + 1)
        else:
            self._init_fixed_mtp_decode_state(draft_step)

    def _init_normal_decode_state(self):
        self.b_conv_buffer_idx = self.infer_state.b_req_idx
        self.b_ssm_buffer_idx = self.infer_state.b_req_idx

    def _init_dynamic_mtp_decode_state(self, mtp_size: int):
        if self.infer_state.b_req_idx.device.type == "npu":
            raise NotImplementedError(
                "Dynamic GDN verification on Ascend requires variable-length convolution "
                "and recurrent kernels; disable mtp_dynamic_verify for fixed-layout decoding."
            )
        (
            self.b1_mtp_cu_q_seq_len,
            self.b_conv_buffer_idx,
            self.b_num_accepted_tokens,
        ) = build_dynamic_mtp_linear_att_state_params(
            b_req_idx=self.infer_state.b_req_idx,
            b_mtp_index=self.infer_state.b_mtp_index,
            req_to_mtp_state_index=self.infer_state.req_manager.req_to_mtp_state_index,
            hold_req_id=self.infer_state.req_manager.HOLD_REQUEST_ID,
        )
        self._init_mtp_ssm_buffer_idx(mtp_size)

    def _init_fixed_mtp_decode_state(self, draft_step: int):
        mtp_size = draft_step + 1
        batch_size = self.infer_state.batch_size
        assert batch_size % mtp_size == 0, (
            "GDN fixed-layout decode requires batch_size to be divisible by draft_step + 1, "
            f"got batch_size={batch_size}, draft_step={draft_step}."
        )

        att_batch_size = batch_size // mtp_size
        self.fixed_mtp_size = mtp_size
        req_idx = self.infer_state.b_req_idx
        self.b1_mtp_cu_q_seq_len = _mtp_offsets(batch_size + 1, mtp_size, req_idx.device, torch.int32)
        self.b_conv_buffer_idx = req_idx.view(att_batch_size, mtp_size)[:, 0].contiguous()
        self.b_num_accepted_tokens = self.infer_state.req_manager.req_to_mtp_state_index[self.b_conv_buffer_idx] + 1
        # CoreX 独立增量与卷积共用请求号，图回放只需更新一次。
        if not is_corex() or getattr(self.infer_state.req_manager, "ssm_deltas", None) is None:
            self._init_mtp_ssm_buffer_idx(mtp_size)

    def _init_mtp_ssm_buffer_idx(self, mtp_size: int):
        att_batch_size = self.b_conv_buffer_idx.shape[0]
        # Cache allocation uses the configured capacity, not the model-local decode width.
        # Keep all slots addressable when the previous acceptance exceeds this step's width.
        state_capacity = self.backend.mtp_step + 1
        assert mtp_size <= state_capacity
        b_ssm_buffer_start_idx = (self.b_conv_buffer_idx * state_capacity).view(att_batch_size, 1)
        req_idx = self.infer_state.b_req_idx
        state_offsets = _mtp_offsets(state_capacity, 1, req_idx.device, req_idx.dtype)
        self.b_ssm_buffer_idx = b_ssm_buffer_start_idx + state_offsets
        # CPU 和 NPU 显式计算读取槽位，NPU 图回放时原地更新该张量。
        if self.b_conv_buffer_idx.device.type in ("cpu", "npu"):
            self.b_accepted_ssm_state_indices = self.b_ssm_buffer_idx[:, 0] + self.b_num_accepted_tokens - 1

    def decode_att(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        att_control: AttControl = AttControl(),
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        assert att_control.linear_att_decode, "linear_att_decode must be True for Linear decode attention"
        assert att_control.linear_att_decode_dict is not None, "linear_att_decode_dict is required"

        linear_att_dict = att_control.linear_att_decode_dict
        mixed_qkvzba = linear_att_dict["mixed_qkvzba"]
        layer_weight = linear_att_dict["layer_weight"]
        layer_num = linear_att_dict["layer_num"]
        backend: LinearAttBackend = self.backend

        mixed_qkv, z, b, a = backend._split_qkvzba(mixed_qkvzba)
        conv_states, ssm_states, deltas = self.infer_state.req_manager.get_mamba_cache(layer_num)

        if self.b_num_accepted_tokens is not None:
            if mixed_qkv.device.type == "npu":
                core_attn_out = self._gdn_mtp_kernel_npu(
                    mixed_qkv,
                    conv_states,
                    ssm_states,
                    a,
                    b,
                    self.infer_state,
                    layer_weight,
                )
            else:
                core_attn_out = self._gdn_mtp_kernel(
                    mixed_qkv, conv_states, ssm_states, a, b, deltas, layer_weight
                )
        else:
            # 非 MTP 模式下，使用线性层 decode 状态。
            core_attn_out, z = self._gdn_decode_kernel(
                mixed_qkv,
                z,
                conv_states,
                ssm_states,
                a,
                b,
                self.infer_state,
                layer_weight,
            )
        return core_attn_out, z

    def _gdn_decode_kernel(
        self,
        mixed_qkv: torch.Tensor,
        z: torch.Tensor,
        conv_states: torch.Tensor,
        ssm_states: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        infer_state: "Qwen3NextInferStateInfo",
        layer_weight: "Qwen3NextTransformerLayerWeight",
    ):
        backend: LinearAttBackend = self.backend

        # Recurrent processing with fused gating. Decode uses a specialized
        # conv+pack kernel to avoid materializing the post-conv qkv tensor
        # before immediately splitting it into q/k/v. NPU uses the 910B
        # recurrent (accurate vs PyTorch). CUDA keeps the GPU-style grid.
        is_npu = mixed_qkv.device.type == "npu"
        conv_weight = layer_weight.linear_conv1d.mm_param.weight
        if is_npu:
            if getattr(layer_weight, "linear_conv1d_mtp_weight_t", None) is None:
                layer_weight.linear_conv1d_mtp_weight_t = conv_weight.transpose(0, 1).contiguous()
            conv_weight = layer_weight.linear_conv1d_mtp_weight_t
        query, key, value, z, a, b = conv_pack_gdn_decode_inputs(
            mixed_qkv,
            z,
            a,
            b,
            conv_states,
            conv_weight,
            layer_weight.linear_conv1d.bias,
            self.b_conv_buffer_idx,
            backend.activation,
            backend.conv_kernel_dim,
            backend.tp_num_k_heads,
            backend.head_k_dim,
            backend.tp_num_v_heads,
            backend.head_v_dim,
        )
        if is_npu:
            from lightllm.common.basemodel.triton_kernel.linear_att.gdn_decode_npu import (
                fused_recurrent_decode_npu,
            )

            core_attn_out = fused_recurrent_decode_npu(
                q=query,
                k=key,
                v=value,
                initial_state=ssm_states,
                ssm_state_indices=self.b_ssm_buffer_idx,
                A_log=layer_weight.linear_A_log.weight,
                dt_bias=layer_weight.linear_dt_bias.weight,
                a_raw=a,
                b_raw=b,
                persist=True,
            )
        else:
            core_attn_out, _ = fused_recurrent_gated_delta_rule(
                q=query,
                k=key,
                v=value,
                initial_state=ssm_states,
                inplace_final_state=True,
                ssm_state_indices=self.b_ssm_buffer_idx,
                use_qk_l2norm_in_kernel=True,
                A_log=layer_weight.linear_A_log.weight,
                dt_bias=layer_weight.linear_dt_bias.weight,
                a_raw=a,
                b_raw=b,
            )
        return core_attn_out, z

    def _gdn_mtp_kernel(
        self,
        mixed_qkv: torch.Tensor,
        conv_states: torch.Tensor,
        ssm_states: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        deltas: Optional[torch.Tensor],
        layer_weight: "Qwen3NextTransformerLayerWeight",
    ):
        from lightllm.common.basemodel.triton_kernel.linear_att.causal_conv1d_mtp import (
            causal_conv1d_update as causal_conv1d_update_mtp,
        )

        backend: LinearAttBackend = self.backend

        cu_seqlens_q = self.b1_mtp_cu_q_seq_len
        mixed_qkv = causal_conv1d_update_mtp(
            mixed_qkv,
            conv_states,
            layer_weight.linear_conv1d.mm_param.weight,
            mtp_step=backend.mtp_step,
            bias=layer_weight.linear_conv1d.bias,
            activation=backend.activation,
            conv_state_indices=self.b_conv_buffer_idx,
            num_accepted_tokens=self.b_num_accepted_tokens,
            fixed_maca=backend.compact_mtp_state,
            query_start_loc=cu_seqlens_q,
        )

        query, key, value = backend._rearrange_mixed_qkv(mixed_qkv)
        indices = self.b_conv_buffer_idx if self.b_ssm_buffer_idx is None else self.b_ssm_buffer_idx
        core_attn_out, _ = mtp_fused_recurrent_gated_delta_rule(
            q=query,
            k=key,
            v=value,
            initial_state=ssm_states,
            final_state=ssm_states,
            cu_seqlens=cu_seqlens_q,
            ssm_state_indices=indices,
            ssm_state_write_indices=indices,
            compact_state=backend.compact_mtp_state,
            contiguous_slots=True,
            fixed_mtp_size=self.fixed_mtp_size,
            num_accepted_tokens=self.b_num_accepted_tokens,
            A_log=layer_weight.linear_A_log.weight,
            dt_bias=layer_weight.linear_dt_bias.weight,
            a_raw=a,
            b_raw=b,
            delta_state=deltas,
        )
        return core_attn_out

    def _gdn_mtp_kernel_npu(
        self,
        mixed_qkv: torch.Tensor,
        conv_states: torch.Tensor,
        ssm_states: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        infer_state: "Qwen3NextInferStateInfo",
        layer_weight: "Qwen3NextTransformerLayerWeight",
    ):
        from lightllm.common.basemodel.triton_kernel.linear_att.causal_conv1d_spec_sgl_npu import (
            causal_conv1d_update_sgl_npu,
        )

        backend: LinearAttBackend = self.backend
        draft_step = backend.model.mtp_manager.get_decode_draft_step(backend.model.is_mtp_draft_model)
        conv_weight_t = getattr(layer_weight, "linear_conv1d_mtp_weight_t", None)
        if conv_weight_t is None:
            conv_weight_t = layer_weight.linear_conv1d.mm_param.weight.transpose(0, 1).contiguous()
            layer_weight.linear_conv1d_mtp_weight_t = conv_weight_t
        mixed_qkv = causal_conv1d_update_sgl_npu(
            x=mixed_qkv,
            conv_state=conv_states,
            weight_t=conv_weight_t,
            num_accepted_tokens=self.b_num_accepted_tokens,
            conv_state_indices=self.b_conv_buffer_idx,
            mtp_step=draft_step,
            bias=layer_weight.linear_conv1d.bias,
            activation=backend.activation,
        )

        query, key, value = backend._rearrange_mixed_qkv(mixed_qkv, decode=False)
        core_attn_out, _ = mtp_fused_recurrent_gated_delta_rule(
            q=query,
            k=key,
            v=value,
            initial_state=ssm_states,
            final_state=ssm_states,
            cu_seqlens=self.b1_mtp_cu_q_seq_len,
            ssm_state_indices=self.b_accepted_ssm_state_indices,
            ssm_state_write_indices=self.b_ssm_buffer_idx[:, : draft_step + 1],
            num_accepted_tokens=self.b_num_accepted_tokens,
            A_log=layer_weight.linear_A_log.weight,
            dt_bias=layer_weight.linear_dt_bias.weight,
            a_raw=a,
            b_raw=b,
        )
        return core_attn_out
