import torch

from lightllm.common.basemodel.attention.base_att import AttControl
from lightllm.common.basemodel.attention.triton.fp import CoreXTritonPrefillAttState
from lightllm.common.basemodel.moe_route_info_manager import get_moe_capture_callback
from lightllm.common.basemodel.triton_kernel.fused_moe.softmax_topk import softmax_topk
from lightllm.common.basemodel.triton_kernel.norm.rmsnorm import grouped_gemma_rmsnorm
from lightllm.common.quantization.no_quant import CorexGemmNoQuantization
from lightllm.common.quantization.w8a8 import w8a8CorexQuantizationMethod
from lightllm.models.qwen3_5.layer_infer.transformer_layer_infer import Qwen35TransformerLayerInfer
from lightllm.utils.device_utils import is_corex
from ..triton_kernel.gated_norm import quantized_sigmoid_gated_norm, sigmoid_gated_norm
from ..triton_kernel.hyper_connection import inject_and_norm, project_and_mix
from ..triton_kernel.ple import add_ple_convolution_, ple_gate, store_ple_history
from ..triton_kernel.compress import pool_with_ring
from ..triton_kernel.sparse_attention import selected_attention
from .indexer import Qwen4QSAIndexer


class Qwen4MoeTransformerLayerInfer(Qwen35TransformerLayerInfer):
    def __init__(self, layer_num, network_config):
        super().__init__(layer_num, network_config)
        self.hc_count = network_config["hc_count"]
        self.next_attn_norm = None
        self.ple_dilation = network_config.get("ngram_size")
        if not self.is_linear_attention_layer:
            self.indexer = Qwen4QSAIndexer(network_config)
            # 每个分块容纳 16 个查询头并共享一个连续 KV 头。
            self.supports_tiled_qsa = (
                self.indexer.topk is not None
                and self.tp_k_head_num_ == self.tp_v_head_num_ == 1
                and self.tp_q_head_num_ <= 16
                and self.head_dim_ in (64, 128, 256)
                and self.indexer.slot_width <= 4096
            )
            # 有序首块不存储密集前缀的槽位，索引起点必须落在完整的查询块之后。
            self.supports_ordered_qsa = (
                self.supports_tiled_qsa
                and 16 % self.tp_q_head_num_ == 0
                and self.indexer.token_budget % (16 // self.tp_q_head_num_) == 0
            )

    def _tpsp_reduce(self, input, infer_state):
        # HC 注入可以直接读取 MoE 输出的三维 TP4 分片。
        ix = infer_state.dist_group.ixformer_reduce
        if ix is not None and ix.should_use(input):
            if input.ndim == 3:
                return ix.all_reduce_packed(input)
            return ix.reduce_hidden(input, is_prefill=infer_state.is_prefill)
        return super()._tpsp_reduce(input, infer_state)

    _reduce_linear_output = _tpsp_reduce

    def _project_and_reduce_o(self, input, projection, infer_state):
        ix = infer_state.dist_group.ixformer_reduce
        if (
            infer_state.is_prefill
            and isinstance(projection.quant_method, CorexGemmNoQuantization)
            and input.dtype == torch.bfloat16
            and ix is not None
            and ix.feature_shape == (self.embed_dim_,)
            and ix.should_use(input)
        ):
            # 按输出特征分成四组，直接写出归约所需的布局，避免转置后再复制整个投影结果。
            weight = projection.mm_param.weight.view(4, -1, input.shape[1])
            packed = torch.bmm(input.expand(4, -1, -1), weight.transpose(1, 2))
            return ix.all_reduce_packed(packed)
        return super()._project_and_reduce_o(input, projection, infer_state)

    def _moe_ffn_tp(self, input, infer_state, layer_weight):
        if layer_weight.fused_router is None:
            return super()._moe_ffn_tp(input, infer_state, layer_weight)
        hidden = input.view(-1, self.embed_dim_)
        logits = layer_weight.fused_router.mm(hidden)
        weights, ids = softmax_topk(
            logits,
            self.num_experts_per_tok,
            self.norm_topk_prob,
            shared_gate=True,
            routed_scaling_factor=layer_weight.experts.routed_scaling_factor,
        )
        # 使用推理层号，避免草稿模型的第 0 层权重覆盖主模型的路由记录。
        capture = get_moe_capture_callback(infer_state, self.layer_num_)
        if capture is not None:
            capture(ids[:, : self.num_experts_per_tok])
        ix = infer_state.dist_group.ixformer_reduce
        return layer_weight.experts.experts_with_topk(
            hidden,
            weights,
            ids,
            is_prefill=infer_state.is_prefill,
            packed_output=ix is not None
            and ix.should_pack(hidden, is_prefill=infer_state.is_prefill)
            and ix.should_use(hidden),
        )

    def _prepare_qsa(self, hidden, infer_state, layer_weight):
        q, kv = self._get_qkv(hidden, infer_state, layer_weight)
        self._post_cache_kv(kv, infer_state, layer_weight)
        pooled, tail, stride = infer_state.qsa_states[self.layer_num_]
        batch = infer_state.qsa_batch
        # 密集提示和只写 KV 缓存的草稿预填充只需要原始键向量。
        projection = layer_weight.indexer_qk_proj
        snapshot = infer_state.linear_att_snapshot
        if snapshot is None:
            projected = projection.mm(hidden, use_custom_tensor_mananger=False)
        else:
            # 索引投影在不同批次下的 BF16 舍入会影响候选排序，保留原分块的矩阵形状。
            projected = torch.cat([
                projection.mm(rows, use_custom_tensor_mananger=False)
                for rows in hidden.tensor_split((snapshot.offset,))
            ])
        pool_with_ring(
            projected[:, -self.indexer.head_dim :],
            tail,
            batch,
            pooled,
            stride,
            layer_weight.indexer_k_norm.weight,
            self.indexer.compress_ratio,
            self.eps_,
        )
        return q, kv, projected

    def _qsa_attention_forward(self, hidden, infer_state, layer_weight):
        # 短分块也要更新压缩池，后续分块可能会用到这些键向量。
        q, kv, projected = self._prepare_qsa(hidden, infer_state, layer_weight)
        selection = infer_state.qsa_selection
        if selection is None and isinstance(infer_state.prefill_att_state, CoreXTritonPrefillAttState):
            # 同一短提示单独运行或与长提示混排时，保持一致的注意力累加精度。
            # 填充行的可见长度为零，内核直接输出零。
            if not infer_state.use_prefill_graph and infer_state.max_cache_len == 0:
                keys, values = kv.split([self.tp_k_head_num_, self.tp_v_head_num_], dim=1)
                slots = None
            else:
                keys, values = infer_state.mem_manager.get_att_input_params(self.layer_num_)
                slots = infer_state.req_manager.req_to_token_indexs
            output = selected_attention(
                q.view(-1, self.tp_q_head_num_, self.head_dim_),
                keys,
                values,
                slots,
                infer_state.qsa_batch.visible_lengths,
                self.indexer.compress_ratio,
                request_rows=infer_state.qsa_batch.query_rows,
            )
        elif selection is None:
            output = self._context_attention_kernel(q, kv, infer_state, layer_weight)
            if infer_state.use_prefill_graph:
                output.masked_fill_(infer_state.prefill_padding_mask, 0)
        else:
            ordered_kv = selection.ordered_candidate and self.supports_ordered_qsa and q.dtype == torch.bfloat16
            slots = self.indexer.select(
                projected,
                layer_weight.indexer_q_norm.weight,
                infer_state,
                self.layer_num_,
                max_visible_length=selection.max_visible_length,
                ordered_kv=ordered_kv,
            )
            if ordered_kv:
                keys, values = kv[:, :1].contiguous(), kv[:, 1:].contiguous()
            else:
                keys, values = infer_state.mem_manager.get_att_input_params(self.layer_num_)
            output = selected_attention(
                q.view(-1, self.tp_q_head_num_, self.head_dim_),
                keys,
                values,
                slots,
                infer_state.qsa_batch.visible_lengths,
                self.indexer.compress_ratio,
                dense_prefix=selection.dense_prefix,
                full_sparse=selection.full_sparse and self.supports_tiled_qsa,
                tiled_ranges=selection.tiled_ranges if self.supports_tiled_qsa else (),
                ordered_kv=ordered_kv,
                corex_decode=not infer_state.is_prefill and self.indexer.topk is not None,
                split_at=infer_state.linear_att_snapshot.offset if infer_state.linear_att_snapshot is not None else 0,
            )
        return self._get_o(output, infer_state, layer_weight)

    def _linear_prefill_cuda_graph_wrapper(self, mixed_qkvzba, infer_state, layer_weight):
        # 单段 prefill 图保留自己的分块映射和缓存索引。
        output, z = infer_state.prefill_att_state1.prefill_att(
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
        output.view(mixed_qkvzba.shape[0], -1).masked_fill_(infer_state.prefill_padding_mask, 0)
        return output, z

    def _linear_post(self, core_attn_out, z, layer_weight):
        projection = layer_weight.linear_out_proj
        weight = layer_weight.linear_norm.weight
        if (
            isinstance(projection.quant_method, w8a8CorexQuantizationMethod)
            and core_attn_out.dtype == torch.bfloat16
            # 行归约仅验证了头维度为 128、每块最多 2048 个元素的情形。
            # 其他宽度可能改变 BF16 的舍入结果。
            and z.shape[2] == 128
            and z.shape[1] <= 16
        ):
            q, scales = quantized_sigmoid_gated_norm(core_attn_out, z, weight, self.eps_)
            return projection.quant_method.apply_quantized(
                q, scales, projection.mm_param, core_attn_out.dtype, bias=projection.bias
            )
        return projection.mm(sigmoid_gated_norm(core_attn_out, z, weight, self.eps_))

    def _apply_ple(self, residual, infer_state, layer_weight):
        metadata = infer_state.qwen4_moe_metadata
        embeddings, cache = infer_state.ple_inputs[self.layer_num_]
        table = layer_weight.ngram_embedding
        if table.device_lookup:
            embeddings = table.lookup(embeddings, infer_state.dist_group)
        key = layer_weight.ple_key_proj.mm(embeddings, use_custom_tensor_mananger=False)
        key = grouped_gemma_rmsnorm(key, layer_weight.ple_key_norm.weight, self.hc_count, self.eps_)
        query = grouped_gemma_rmsnorm(residual, layer_weight.ple_query_norm.weight, self.hc_count, self.eps_)
        # MR-V100 的 PLE 值投影在 64 行以内会改变累加顺序。只扩展该投影，不改变请求和缓存。
        tokens = embeddings.shape[0]
        if infer_state.is_prefill and tokens <= 64 and is_corex() and embeddings.dtype == torch.bfloat16:
            embeddings = torch.nn.functional.pad(embeddings, (0, 0, 0, 65 - tokens))
        value = layer_weight.ple_value_proj.mm(embeddings, use_custom_tensor_mananger=False)[:tokens]
        gated = ple_gate(key, query, value, self.hc_count, metadata.token_mask)
        del key, query, value
        conv_inputs = grouped_gemma_rmsnorm(gated, layer_weight.ple_conv_norm.weight, self.hc_count, self.eps_)
        add_ple_convolution_(
            conv_inputs,
            layer_weight.ple_conv.weight.squeeze(1),
            metadata,
            cache,
            self.ple_dilation,
            gated,
        )
        # 先读完所有历史数据，再更新环形缓冲区。
        if infer_state.linear_att_snapshot is not None:
            infer_state.linear_att_snapshot.capture_history(cache, conv_inputs)
        store_ple_history(conv_inputs, metadata, cache)
        return gated

    def _hc_attn_in(self, residual, infer_state, layer_weight, *, need_gates=True):
        normalized = infer_state.hc_normalized
        infer_state.hc_normalized = None
        if normalized is None:
            normalized = grouped_gemma_rmsnorm(residual, layer_weight.attn_hc_norm.weight, self.hc_count, self.eps_)
        return project_and_mix(
            normalized,
            layer_weight.attn_hc_down.weight,
            layer_weight.attn_hc_up.weight,
            self.hc_count,
            layer_weight.attn_hc_inject.weight if need_gates else None,
            is_prefill=infer_state.is_prefill,
        )

    def _hc_ffn_in(self, residual, update, gates, infer_state, layer_weight):
        residual, normalized = inject_and_norm(
            residual, update, gates, layer_weight.mlp_hc_norm.weight, self.hc_count, self.eps_
        )
        mixed, gates = project_and_mix(
            normalized,
            layer_weight.mlp_hc_down.weight,
            layer_weight.mlp_hc_up.weight,
            self.hc_count,
            layer_weight.mlp_hc_inject.weight,
            is_prefill=infer_state.is_prefill,
        )
        return residual, mixed, gates

    def _forward(self, residual, infer_state, layer_weight):
        if layer_weight.ngram_embedding is not None:
            residual = residual + self._apply_ple(residual, infer_state, layer_weight)
        mixed, gates = self._hc_attn_in(residual, infer_state, layer_weight)
        if self.layer_num_ in infer_state.qsa_states:
            update = self._qsa_attention_forward(mixed, infer_state, layer_weight)
        elif infer_state.is_prefill:
            update = self.context_attention_forward(mixed, infer_state, layer_weight)
        else:
            update = self.token_attention_forward(mixed, infer_state, layer_weight)
        residual, mixed, gates = self._hc_ffn_in(residual, update, gates, infer_state, layer_weight)
        update = self._ffn(mixed, infer_state, layer_weight)
        residual, infer_state.hc_normalized = inject_and_norm(
            residual, update, gates, self.next_attn_norm, self.hc_count, self.eps_
        )
        return residual

    def context_forward(self, input_embdings, infer_state, layer_weight):
        return self._forward(input_embdings, infer_state, layer_weight)

    def token_forward(self, input_embdings, infer_state, layer_weight):
        return self._forward(input_embdings, infer_state, layer_weight)
