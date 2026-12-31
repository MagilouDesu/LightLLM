import torch

import torch.distributed as dist
from lightllm.models.qwen3next.layer_weights.transformer_layer_weight import (
    Qwen3NextTransformerLayerWeight,
)
from lightllm.models.llama.layer_infer.transformer_layer_infer import LlamaTransformerLayerInfer
from lightllm.distributed.npu_mm_all_reduce import (
    can_use_npu_mm_all_reduce,
    can_use_npu_w8a8_mm_all_reduce,
    is_plain_mm_weight,
    is_npu_w8a8_weight,
    npu_mm_all_reduce,
    npu_w8a8_mm_all_reduce,
)
from lightllm.models.qwen3next.infer_struct import Qwen3NextInferStateInfo
from lightllm.utils.log_utils import init_logger
from lightllm.utils.tensor_utils import tensor_to_no_ref_tensor
from lightllm.common.kv_cache_mem_manager import Qwen3NextMemManager
from lightllm.common.basemodel.attention.base_att import AttControl
from lightllm.common.basemodel.triton_kernel.quantization.c500_int8_quant import (
    can_fuse_gated_rmsnorm,
    quantize_decode_rows,
    quantize_gated_rmsnorm,
)
from lightllm.common.basemodel.triton_kernel.norm.rmsnorm import _load_flashinfer_rmsnorm
from lightllm.common.basemodel.triton_kernel.quantization.maca_norm_quant import (
    quantize_rmsnorm,
    supports_rmsnorm_quant_width,
)
from typing import Tuple
from lightllm.models.qwen3next.triton_kernel.shared_expert_gate import sigmoid_mul_
from lightllm.distributed import all_reduce
from lightllm.utils.envs_utils import get_env_start_args
from functools import partial
from lightllm.utils.device_utils import is_corex
from lightllm.common.quantization.w8a8 import w8a8CorexQuantizationMethod, w8a8MacaQuantizationMethod

logger = init_logger(__name__)


class Qwen3NextTransformerLayerInfer(LlamaTransformerLayerInfer):
    _enable_maca_norm_fusion = False
    _enable_maca_gated_norm_fusion = False

    def __init__(self, layer_num, network_config):
        self.partial_rotary_factor = network_config.get("partial_rotary_factor", 1.0)
        self.n_routed_experts = network_config.get("num_experts", 0)
        self.is_moe = (
            network_config.get("num_experts", 0) > 0
            and layer_num not in network_config.get("mlp_only_layers", [])
            and (layer_num + 1) % network_config.get("decoder_sparse_step", 1) == 0
        )
        self.num_experts_per_tok = network_config.get("num_experts_per_tok", 1)
        self.norm_topk_prob = network_config.get("norm_topk_prob", False)
        self._residual_rms_norm = None

        super().__init__(layer_num, network_config)
        self.head_dim_ = network_config.get(
            "head_dim", network_config["hidden_size"] // network_config["num_attention_heads"]
        )
        num_full_attention_layers = network_config["full_attention_interval"]
        self.is_linear_attention_layer = (layer_num + 1) % num_full_attention_layers != 0
        if is_corex():
            from lightllm.platform.ops.corex import residual_rms_norm

            self._residual_rms_norm = residual_rms_norm
        return

    def _bind_func(self):
        super()._bind_func()
        self._bind_ffn()
        return

    def _bind_ffn(self):
        if self.is_moe:
            enable_ep_moe = get_env_start_args().enable_ep_moe
            if enable_ep_moe:
                self._ffn = self._ffn_ep_impl
            else:
                self._ffn = self._ffn_tp_impl
        else:
            self._ffn = partial(LlamaTransformerLayerInfer._ffn, self)
        return

    def _add_and_ffn_norm(self, hidden, delta, infer_state, layer_weight):
        hidden_2d = hidden.view(-1, self.embed_dim_)
        delta_2d = delta.view(-1, self.embed_dim_)
        if self._residual_rms_norm is None or hidden_2d.dtype not in (torch.float16, torch.bfloat16):
            return super()._add_and_ffn_norm(hidden, delta, infer_state, layer_weight)
        if not delta_2d.is_contiguous():
            delta_2d = delta_2d.contiguous()
        out = self.alloc_tensor(hidden_2d.shape, dtype=hidden_2d.dtype, device=hidden_2d.device)
        return self._residual_rms_norm(
            input=delta_2d,
            weight=layer_weight.ffn_norm_weight_.weight,
            eps=self.eps_,
            residual=hidden_2d,
            out=out,
            residual_out=hidden_2d,
        )

    def _ffn_tp_impl(
        self, input: torch.Tensor, infer_state: Qwen3NextInferStateInfo, layer_weight: Qwen3NextTransformerLayerWeight
    ) -> torch.Tensor:
        input = input.view(-1, self.embed_dim_)
        input = self._tpsp_allgather(input=input, infer_state=infer_state)
        ffn2_out = self._moe_ffn_tp(input=input, infer_state=infer_state, layer_weight=layer_weight)
        return self._tpsp_reduce(input=ffn2_out, infer_state=infer_state)

    def _ffn_ep_impl(
        self, input: torch.Tensor, infer_state: Qwen3NextInferStateInfo, layer_weight: Qwen3NextTransformerLayerWeight
    ) -> torch.Tensor:
        # ep 本身就是一种 sp 兼容，所以不需要再进行 allgather 和 reduce
        input = input.view(-1, self.embed_dim_)
        return self._moe_ffn_edp(input=input, infer_state=infer_state, layer_weight=layer_weight)

    def _compute_shared_expert(
        self, input: torch.Tensor, infer_state: Qwen3NextInferStateInfo, layer_weight: Qwen3NextTransformerLayerWeight
    ):
        input = input.view(-1, self.embed_dim_)
        shared_expert_out = LlamaTransformerLayerInfer._ffn_tp(self, input, infer_state, layer_weight)
        gate = layer_weight.shared_expert_gate.mm(input)
        sigmoid_mul_(shared_expert_out, gate)
        return shared_expert_out

    def _moe_ffn_tp(
        self, input: torch.Tensor, infer_state: Qwen3NextInferStateInfo, layer_weight: Qwen3NextTransformerLayerWeight
    ):
        hidden_states = input.view(-1, self.embed_dim_)
        num_tokens, hidden_dim = hidden_states.shape
        router_logits = layer_weight.moe_gate.mm(hidden_states)
        shared_expert_gate = layer_weight.shared_expert_gate.mm(hidden_states)
        layer_weight.experts.experts(
            hidden_states,
            router_logits=router_logits,
            top_k=self.num_experts_per_tok,
            renormalize=self.norm_topk_prob,
            use_grouped_topk=False,
            topk_group=None,
            num_expert_group=None,
            infer_state=infer_state,
            shared_expert_gate=shared_expert_gate,
        )
        hidden_states = hidden_states.view(num_tokens, hidden_dim)
        return hidden_states

    def _moe_ffn_edp(
        self, input: torch.Tensor, infer_state: Qwen3NextInferStateInfo, layer_weight: Qwen3NextTransformerLayerWeight
    ):
        shared_expert_out = self._compute_shared_expert(input, infer_state, layer_weight)
        hidden_states = input
        token_num, hidden_dim = hidden_states.shape
        router_logits = layer_weight.moe_gate.mm(hidden_states)
        ep_output = layer_weight.experts.experts(
            hidden_states,
            router_logits=router_logits,
            top_k=self.num_experts_per_tok,
            renormalize=self.norm_topk_prob,
            use_grouped_topk=False,
            topk_group=None,
            num_expert_group=None,
            is_prefill=infer_state.is_prefill,
            infer_state=infer_state,
        )
        ep_output = ep_output.view(token_num, hidden_dim)
        ep_output.add_(shared_expert_out)
        return ep_output

    def _get_qkv(
        self,
        input: torch.Tensor,
        infer_state: Qwen3NextInferStateInfo,
        layer_weight: Qwen3NextTransformerLayerWeight,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        input = input.view(-1, self.embed_dim_)
        input = self._tpsp_allgather(input=input, infer_state=infer_state)
        qkv_gate_out = layer_weight.qkvo_gate_proj.mm(input)
        q_size = self.tp_q_head_num_ * self.head_dim_
        kv_size = (self.tp_k_head_num_ + self.tp_v_head_num_) * self.head_dim_
        q, cache_kv, o_gate = qkv_gate_out.split([q_size, kv_size, q_size], dim=-1)
        infer_state.gate_logics_value = o_gate
        layer_weight.qk_norm_weight_(
            q,
            cache_kv[:, : self.tp_k_head_num_ * self.head_dim_],
            eps=self.eps_,
        )
        cache_kv = cache_kv.view(q.shape[0], self.tp_k_head_num_ + self.tp_v_head_num_, self.head_dim_)
        self.platform_backend.ops.rotary_emb(
            is_prefill=infer_state.is_prefill,
            batch_size=infer_state.batch_size,
            q=q.view(q.shape[0], self.tp_q_head_num_, self.head_dim_),
            k=cache_kv[:, : self.tp_k_head_num_, :],
            cos=infer_state.position_cos,
            sin=infer_state.position_sin,
            partial_rotary_factor=self.partial_rotary_factor,
        )
        if infer_state.need_dp_prefill_balance:
            q = infer_state._all_to_all_unbalance_get(data=q)
            cache_kv = infer_state._all_to_all_unbalance_get(data=cache_kv)
        return q, cache_kv

    def _get_o(
        self,
        input,
        infer_state: Qwen3NextInferStateInfo,
        layer_weight: Qwen3NextTransformerLayerWeight,
    ) -> torch.Tensor:
        """门控后进行输出投影，MetaX W8A8 可融合门控和量化。"""
        if infer_state.need_dp_prefill_balance:
            input = infer_state._all_to_all_balance_get(data=input)
        input = input.view(-1, self.tp_o_head_num_ * self.head_dim_)
        gate = infer_state.gate_logics_value
        infer_state.gate_logics_value = None
        assert input.shape == gate.shape, f"Attention output {input.shape} and gate {gate.shape} must match"

        projection = layer_weight.o_proj
        if (
            isinstance(projection.quant_method, w8a8MacaQuantizationMethod)
            and input.dtype == gate.dtype
            and input.is_contiguous()
            and gate.stride(1) == 1
        ):
            q, scales = quantize_decode_rows(input, gate)
            output = projection.quant_method.apply_quantized(
                q, scales, projection.mm_param, input.dtype, bias=projection.bias
            )
            return self._tpsp_reduce(input=output, infer_state=infer_state)

        sigmoid_mul_(input, gate)
        del gate

        if input.device.type == "npu" and is_plain_mm_weight(
            layer_weight.o_proj
        ) and can_use_npu_mm_all_reduce(input.shape[0], infer_state):
            return npu_mm_all_reduce(input, layer_weight.o_proj, infer_state)

        if input.device.type == "npu" and is_npu_w8a8_weight(
            layer_weight.o_proj
        ) and can_use_npu_w8a8_mm_all_reduce(input.shape[0], infer_state):
            return npu_w8a8_mm_all_reduce(input, layer_weight.o_proj, infer_state)

        return self._project_and_reduce_o(input, projection, infer_state)

    def _project_and_reduce_o(self, input, projection, infer_state):
        return self._tpsp_reduce(input=projection.mm(input), infer_state=infer_state)

    def _linear_prefill_cuda_graph_wrapper(
        self,
        mixed_qkvzba: torch.Tensor,
        infer_state: Qwen3NextInferStateInfo,
        layer_weight: Qwen3NextTransformerLayerWeight,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        backend = infer_state.prefill_att_state1.backend

        mixed_qkvzba = mixed_qkvzba.contiguous()
        _mixed_qkvzba = tensor_to_no_ref_tensor(mixed_qkvzba)
        pre_capture_graph = infer_state.prefill_cuda_graph_get_current_capture_graph()
        pre_capture_graph.__exit__(None, None, None)

        # _gdn_prefill_kernel returns the pre-projection value stream. Its
        # logical size is num_tokens * local value heads * value head dim.
        # We avoid a dry-run because FlashQLA may do host-side syncs while
        # preparing varlen chunk metadata, which is illegal during capture.
        num_tokens = mixed_qkvzba.shape[0]
        o_shape = (num_tokens, backend.tp_num_v_heads, backend.head_v_dim)
        o_dtype = mixed_qkvzba.dtype
        o_device = mixed_qkvzba.device
        z_shape = o_shape

        infer_state.prefill_cuda_graph_create_graph_obj()
        infer_state.prefill_cuda_graph_get_current_capture_graph().__enter__()
        o = torch.empty(o_shape, dtype=o_dtype, device=o_device)
        _o = tensor_to_no_ref_tensor(o)
        z = torch.empty(z_shape, dtype=o_dtype, device=o_device)
        _z = tensor_to_no_ref_tensor(z)

        def gdn_prefill_func(new_infer_state: "Qwen3NextInferStateInfo"):
            # 与 Llama/FA3 一致：通过 new_infer_state.prefill_att_state1 进入，
            # 使用 runtime 上 init_att_state() 更新过的 buffer idx，而不是
            # capture 时闭包住的 graph prefill_att_state1。
            tmp_o, tmp_z = new_infer_state.prefill_att_state1.prefill_att(
                q=None,
                k=None,
                v=None,
                att_control=AttControl(
                    linear_att_prefill=True,
                    linear_att_prefill_dict={
                        "mixed_qkvzba": _mixed_qkvzba,
                        "layer_weight": layer_weight,
                        "layer_num": self.layer_num_,
                    },
                ),
                alloc_func=self.alloc_tensor,
            )
            tmp_o = tmp_o.view(_o.shape)
            _o.copy_(tmp_o)
            _z.copy_(tmp_z)
            return

        infer_state.prefill_cuda_graph_add_cpu_runnning_func(func=gdn_prefill_func, after_graph=pre_capture_graph)
        return o, z

    def context_attention_forward(
        self,
        input_embdings,
        infer_state: Qwen3NextInferStateInfo,
        layer_weight: Qwen3NextTransformerLayerWeight,
    ):
        # full attention layer
        if not self.is_linear_attention_layer:
            return super().context_attention_forward(input_embdings, infer_state, layer_weight)

        assert isinstance(infer_state.mem_manager, Qwen3NextMemManager)
        mixed_qkvzba = self._linear_in_proj(input_embdings, layer_weight)

        if self.platform_backend.graph.is_capturing():
            core_attn_out, z = self._linear_prefill_cuda_graph_wrapper(mixed_qkvzba, infer_state, layer_weight)
        else:
            core_attn_out, z = infer_state.prefill_att_state1.prefill_att(
                q=None,
                k=None,
                v=None,
                att_control=AttControl(
                    linear_att_prefill=True,
                    linear_att_prefill_dict={
                        "mixed_qkvzba": mixed_qkvzba,
                        "layer_weight": layer_weight,
                        "layer_num": self.layer_num_,
                    },
                ),
                alloc_func=self.alloc_tensor,
            )

        gdn_out = self._linear_post(core_attn_out, z, layer_weight)
        return self._reduce_linear_output(gdn_out, infer_state)

    @staticmethod
    def _norm_int8_projection(hidden, norm, eps, projection, delta=None):
        q, scales = quantize_rmsnorm(hidden, norm.weight, eps, delta)
        return projection.quant_method.apply_quantized(
            q, scales, projection.mm_param, hidden.dtype, bias=projection.bias
        )

    def _supports_maca_norm_fusion(self, layer_weight):
        return (
            not self.is_moe
            and supports_rmsnorm_quant_width(self.embed_dim_)
            and (self.tp_world_size_ == 1 or not get_env_start_args().enable_tpsp_mix_mode)
            and isinstance(layer_weight.gate_up_proj.quant_method, w8a8MacaQuantizationMethod)
        )

    def _supports_maca_gated_norm_fusion(self, layer_weight):
        # 每卡 12 或 24 个 V 头时已验证量化结果一致。
        return (
            self.is_linear_attention_layer
            and isinstance(layer_weight.linear_out_proj.quant_method, w8a8MacaQuantizationMethod)
            and layer_weight.linear_v_head_dim == 128
            and layer_weight.linear_num_v_heads // self.tp_world_size_ in (12, 24)
        )

    @staticmethod
    def _can_fuse_maca_norm_input(x):
        # FlashInfer 运行失败后可能被禁用，不能缓存其可用性。
        return x.dtype == torch.bfloat16 and x.is_contiguous() and _load_flashinfer_rmsnorm() is not None

    def _can_fuse_maca_norm(self, input_embdings):
        return self._enable_maca_norm_fusion and self._can_fuse_maca_norm_input(input_embdings)

    def context_forward(self, input_embdings, infer_state, layer_weight):
        if infer_state.is_cuda_graph or not self._can_fuse_maca_norm(input_embdings):
            return super().context_forward(input_embdings, infer_state, layer_weight)

        # 保留预填充注意力布局，融合残差、FFN 归一化和行量化，省去 BF16 中间读写。
        hidden = input_embdings.view(-1, self.embed_dim_)
        normalized = self._att_norm(hidden, infer_state, layer_weight)
        delta = self.context_attention_forward(normalized, infer_state, layer_weight)
        del normalized
        down = self._maca_ffn_delta(hidden, delta, infer_state, layer_weight)
        input_embdings.add_(down.view_as(input_embdings))
        return input_embdings

    def token_forward(self, input_embdings, infer_state, layer_weight):
        if not self._can_fuse_maca_norm(input_embdings):
            return super().token_forward(input_embdings, infer_state, layer_weight)

        down = self._maca_decode_delta(input_embdings, infer_state, layer_weight, [])
        input_embdings.add_(down.view_as(input_embdings))
        return input_embdings

    def _maca_decode_attention(self, hidden, infer_state, layer_weight, pending):
        if self.is_linear_attention_layer and isinstance(
            layer_weight.linear_in_proj.quant_method, w8a8MacaQuantizationMethod
        ):
            mixed = self._norm_int8_projection(
                hidden,
                layer_weight.att_norm_weight_,
                self.eps_,
                layer_weight.linear_in_proj,
                pending.pop() if pending else None,
            )
            return self._linear_decode(mixed, infer_state, layer_weight)

        if pending:
            hidden.add_(pending.pop().view_as(hidden))
        normalized = self._att_norm(hidden, infer_state, layer_weight)
        return self.token_attention_forward(normalized, infer_state, layer_weight)

    def _maca_decode_delta(self, input_embdings, infer_state, layer_weight, pending):
        hidden = input_embdings.view(-1, self.embed_dim_)
        return self._maca_ffn_delta(
            hidden, self._maca_decode_attention(hidden, infer_state, layer_weight, pending), infer_state, layer_weight
        )

    def _maca_ffn_delta(self, hidden, delta, infer_state, layer_weight):
        from lightllm.platform.ops.cuda_like import ffn_down

        gate_up = self._norm_int8_projection(
            hidden, layer_weight.ffn_norm_weight_, self.eps_, layer_weight.gate_up_proj, delta.contiguous()
        )
        del delta
        down = ffn_down(gate_up, layer_weight, self.alloc_tensor, hidden.dtype)
        return self._tpsp_reduce(input=down, infer_state=infer_state)

    def token_attention_forward(
        self,
        input_embdings,
        infer_state: Qwen3NextInferStateInfo,
        layer_weight: Qwen3NextTransformerLayerWeight,
    ):
        if not self.is_linear_attention_layer:
            return super().token_attention_forward(input_embdings, infer_state, layer_weight)

        assert isinstance(infer_state.mem_manager, Qwen3NextMemManager)
        mixed_qkvzba = self._linear_in_proj(input_embdings, layer_weight)
        return self._linear_decode(mixed_qkvzba, infer_state, layer_weight)

    def _linear_decode(self, mixed_qkvzba, infer_state, layer_weight):
        core_attn_out, z = infer_state.decode_att_state1.decode_att(
            q=None,
            k=None,
            v=None,
            att_control=AttControl(
                linear_att_decode=True,
                linear_att_decode_dict={
                    "mixed_qkvzba": mixed_qkvzba,
                    "layer_weight": layer_weight,
                    "layer_num": self.layer_num_,
                },
            ),
            alloc_func=self.alloc_tensor,
        )
        gdn_out = self._linear_post(core_attn_out, z, layer_weight)
        return self._reduce_linear_output(gdn_out, infer_state)

    def _reduce_linear_output(self, gdn_out, infer_state):
        if self.tp_world_size_ > 1:
            all_reduce(gdn_out, op=dist.ReduceOp.SUM, group=infer_state.dist_group, async_op=False)
        return gdn_out

    def _linear_in_proj(
        self,
        input: torch.Tensor,
        layer_weight: Qwen3NextTransformerLayerWeight,
    ) -> torch.Tensor:
        input = input.view(-1, self.embed_dim_)
        projection = layer_weight.linear_in_proj
        if isinstance(projection.quant_method, w8a8CorexQuantizationMethod):
            return projection.quant_method.apply(
                input, projection.mm_param, bias=projection.bias, allow_strided_output=True
            )
        return projection.mm(input)

    def _linear_post(
        self,
        core_attn_out: torch.Tensor,
        z: torch.Tensor,
        layer_weight: Qwen3NextTransformerLayerWeight,
    ) -> torch.Tensor:
        num_tokens = z.shape[0]
        core_attn_out = core_attn_out.view(-1, core_attn_out.shape[-1])
        projection = layer_weight.linear_out_proj
        norm = layer_weight.linear_norm
        if (
            self._enable_maca_gated_norm_fusion
            and z.dtype == torch.bfloat16
            and can_fuse_gated_rmsnorm(core_attn_out, z, norm.weight)
        ):
            q, scales = quantize_gated_rmsnorm(core_attn_out, z, norm.weight, self.eps_)
            return projection.quant_method.apply_quantized(
                q, scales, projection.mm_param, z.dtype, bias=projection.bias
            )
        z = z.contiguous().view(-1, z.shape[-1])
        norm_out = norm(core_attn_out, z, self.eps_)
        return projection.mm(norm_out.view(num_tokens, -1))
