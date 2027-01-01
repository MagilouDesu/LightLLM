import json
import os
from dataclasses import replace

import torch

from lightllm.distributed.communication_op import all_gather_into_tensor, dist_group_manager
from lightllm.models.registry import ModelRegistry
from lightllm.utils.device_utils import is_corex
from lightllm.utils.envs_utils import get_page_size
from lightllm.utils.log_utils import init_logger
from lightllm.models.qwen3_5_moe.model import Qwen3_5MOETpPartModel
from .engram_hasher import Qwen4EngramHasher
from .infer_struct import Qwen4MoeInferStateInfo
from .layer_infer.post_layer_infer import Qwen4MoePostLayerInfer
from .layer_infer.pre_layer_infer import Qwen4MoePreLayerInfer
from .layer_infer.transformer_layer_infer import Qwen4MoeTransformerLayerInfer
from .layer_weights.pre_and_post_layer_weight import Qwen4MoePreAndPostLayerWeight
from .layer_weights.transformer_layer_weight import Qwen4MoeTransformerLayerWeight
from .triton_kernel.input_metadata import PREFILL_GRAPH_REQUESTS, SPARSE_GRAPH_TOKENS
from .triton_kernel.sparse_attention import MIN_SPARSE_ROWS, warmup_split_sparse_prefill

logger = init_logger(__name__)


@ModelRegistry(["qwen4_moe", "qwen4_exp"], is_multimodal=True)
@ModelRegistry(["qwen4_moe_text", "qwen4_exp_text"])
class Qwen4MoeTpPartModel(Qwen3_5MOETpPartModel):
    pre_and_post_weight_class = Qwen4MoePreAndPostLayerWeight
    transformer_weight_class = Qwen4MoeTransformerLayerWeight
    pre_layer_infer_class = Qwen4MoePreLayerInfer
    post_layer_infer_class = Qwen4MoePostLayerInfer
    transformer_layer_infer_class = Qwen4MoeTransformerLayerInfer
    infer_state_class = Qwen4MoeInferStateInfo

    def _init_config(self):
        with open(os.path.join(self.weight_dir_, "config.json")) as stream:
            model_config = json.load(stream)
        if "text_config" in model_config:
            super()._init_config()
        else:
            from lightllm.common.basemodel.basemodel import TpPartBaseModel

            TpPartBaseModel._init_config(self)
            self.config.setdefault("norm_topk_prob", True)
            if "rope_scaling" not in self.config:
                self.config["rope_scaling"] = self.config["rope_parameters"]
            self.config.setdefault("partial_rotary_factor", self.config["rope_scaling"]["partial_rotary_factor"])
            self.config.setdefault("rope_theta", self.config["rope_scaling"]["rope_theta"])
            self.num_kv_heads = max(1, self.config["num_key_value_heads"] // self.tp_world_size_)
        self.config.setdefault("split_ngram_parts", 512)
        self._fixed_corex_eagle = (
            is_corex() and self.args.mtp_mode == "eagle_with_att" and not self.args.mtp_dynamic_verify
        )
        # 此模式下只有主模型的定宽验证会使用投机解码的 SSM 槽位。
        # 预填充和请求重置均从槽位 0 开始。
        self.compact_gdn_states = self._fixed_corex_eagle and self.tp_world_size_ == 4 and self.args.mtp_step == 3
        self.config["ple_layer_ids"] = sorted(set(self.config.get("ple_layer_ids", ())))
        for key in ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id"):
            if key in model_config:
                self.config[key] = model_config[key]

    def _verify_params(self):
        super()._verify_params()
        # 服务启动时，DP 预填充均衡和微批重叠都要求启用 TP-SP。
        if self.args.enable_tpsp_mix_mode:
            raise ValueError("Qwen4 QSA and PLE require the original packed token order")
        if self.args.llm_kv_type not in (None, "None"):
            raise ValueError("Qwen4 sparse attention requires native KV storage")
        if self.args.enable_cpu_cache:
            from lightllm.common.kv_cache_mem_manager.qwen3next_mem_manager import CoreXQwen3NextMemManager

            if self.args.disable_dynamic_prompt_cache or not CoreXQwen3NextMemManager.supported(self.data_type):
                raise ValueError("Qwen4 CPU cache requires CoreX paged KV and dynamic prompt cache")
        if not self.args.disable_dynamic_prompt_cache and self.args.linear_att_hash_page_size % get_page_size():
            raise ValueError("Qwen4 prompt cache requires linear_att_hash_page_size to be a multiple of PAGE_SIZE")
        if self.args.enable_prefill_cudagraph and self.args.hardware_platform != "corex":
            raise ValueError("Qwen4 prefill graph support requires CoreX")

    def _init_infer_layer(self, start_layer_index=0):
        super()._init_infer_layer(start_layer_index=start_layer_index)
        tp = self.tp_world_size_
        hidden_size = self.config["hidden_size"]
        if tp == 4 and hidden_size % 4 == 0:
            for group in dist_group_manager.groups:
                if group.ixformer_reduce is not None:
                    group.ixformer_reduce.feature_shape = (hidden_size,)

        vocab = self.pre_post_weight.lm_head_weight_.vocab_size
        if not self._fixed_corex_eagle or tp == 1 or vocab % tp:
            return
        # 草稿模型只做分布式 argmax。主模型的 DP 后端和 RL 排名需要完整词表。
        if not self.is_mtp_draft_model:
            if self.args.dp != 1 or self.args.enable_rl:
                return
            from lightllm.platform.sampling.corex import min_split_topk_rows

            self._min_split_topk_rows = min_split_topk_rows(self.args.sampling_backend, tp, vocab)
            self.sharded_verify = self._sharded_verify
        self.post_infer.keep_decode_logits_sharded = True

    def _sharded_verify(self, model_input, decode_reqs, run_reqs):
        from lightllm.platform.sampling.corex import MAX_COMPACT_TOP_K, sharded_greedy_sample, sharded_topk_sample

        # 运行计算图前先确定通信方式，所有进程必须执行相同的集合通信。
        ks = [req.unpenalized_top_k for req in decode_reqs]
        if min(ks, default=0) <= 0:
            return None
        k = max(ks)
        rows = len(run_reqs)
        if k > 1 and (k > MAX_COMPACT_TOP_K or rows < self._min_split_topk_rows or rows % self.tp_world_size_):
            return None

        output = super().forward(model_input)
        group = dist_group_manager.get_group(0)
        if k == 1:
            ids, logprobs = sharded_greedy_sample(
                output.logits, self.tp_world_size_, group, return_logprobs=True, reqs=run_reqs
            )
        else:
            ids, logprobs = sharded_topk_sample(output.logits.to(self.data_type), group.device_group, run_reqs, k)
        return output, ids, logprobs

    def forward(self, model_input):
        output = super().forward(model_input)
        if self.is_mtp_draft_model or model_input.is_prefill or not self.post_infer.keep_decode_logits_sharded:
            return output
        # 捕获的主模型图始终返回词表分片。如果调用方需要施加惩罚、
        # 应用掩码或随机采样，则先恢复完整的 logits。
        rows, width = output.logits.shape
        local = output.logits.to(self.data_type)
        gathered = local.new_empty((self.tp_world_size_ * rows, width))
        all_gather_into_tensor(gathered, local, group=dist_group_manager.get_group(0))
        # 每次图回放都返回同一个 ModelOutput 实例。
        # 保持其中的本地张量与图捕获时的输出存储绑定。
        logits = gathered.view(self.tp_world_size_, rows, width).transpose(0, 1)
        return replace(output, logits=logits.reshape(rows, self.tp_world_size_ * width).float())

    def _init_prefill_cuda_graph(self):
        from lightllm.common.basemodel.prefill_cuda_graph import PrefillCudaGraph

        self.prefill_graph = None
        if not self.args.enable_prefill_cudagraph or self.is_mtp_draft_model:
            return
        graph = PrefillCudaGraph(decode_cuda_graph=self.graph, tp_world_size=self.tp_world_size_)
        # 分桶大小必须大于 32，才能让 chunk_fwd_o 在捕获时使用预先计算的
        # 64 个 token 的 GDN 分块映射。同时保留 MoE 在 48 个 token 处的切换点。
        limit = min(graph.max_handle_token_num, self.config["indexer_budget"])
        if limit < 48:
            return
        graph.max_handle_token_num = limit
        buckets = (36, 40, 48, 128, 192, 256, 512, 768, 1024, 1536)
        graph.graph_handle_token_nums = [n for n in buckets if n < limit] + [limit]
        self.prefill_graph = graph
        graph.warmup(self)

    def _create_padded_prefill_model_input(self, model_input, new_handle_token_num):
        # MR-V100 上，HC 降维在 16 行以内会切换归约方式。
        # 复用预填充已有的占位请求和输出裁剪，避免每层分别补齐。
        if is_corex() and not self.is_mtp_draft_model and self.data_type == torch.bfloat16:
            new_handle_token_num = max(new_handle_token_num, 17)
        return super()._create_padded_prefill_model_input(model_input, new_handle_token_num)

    def _can_run_prefill_graph(self, handle_token_num, model_input):
        if model_input.batch_size > PREFILL_GRAPH_REQUESTS or not super()._can_run_prefill_graph(
            handle_token_num, model_input
        ):
            return False
        if not model_input.max_cache_len:
            return True
        # 只有 QSA 图按实际槽位读取历史 KV。大查询分桶只捕获了预算以内的稠密路径。
        return bool(self.qsa_states) and (
            handle_token_num <= SPARSE_GRAPH_TOKENS or model_input.max_kv_seq_len <= self.config["indexer_budget"]
        )

    def _init_quant(self):
        super()._init_quant()
        if self.args.hardware_platform != "corex":
            return

        w8a8 = ("w8a8-vllm", "w8a8")
        # 专家默认使用 BF16，除非通过 --expert_dtype 或分层配置显式指定其他精度。
        if self.quant_type in w8a8:
            for i in range(self.config["n_layer"]):
                self.quant_cfg.quant_cfg[i].setdefault("fused_moe", "none")
            methods = {self.quant_cfg.get_quant_type(i, "fused_moe") for i in range(self.config["n_layer"])}
            logger.info(f"Qwen4 CoreX expert quantization methods: {sorted(methods)}")

        # 主模型在线量化时，QSA 输出投影保留 BF16，减少对后续专家路由的扰动。
        if (
            self.quant_cfg.quant_type in w8a8
            and not self.quant_cfg.quantized_weight
            and not self.is_mtp_draft_model
            and self.data_type == torch.bfloat16
        ):
            interval = self.config["full_attention_interval"]
            for i in range(interval - 1, self.config["n_layer"], interval):
                self.quant_cfg.quant_cfg[i].setdefault("o_proj", "none-gemm")

    def _filter_hf_weight_keys(self, keys):
        return [name for name in keys if not name.startswith(("mtp.", "model.visual."))]

    def load_weights(self, weight_dict):
        super().load_weights(weight_dict)
        # PLE 会在注意力计算前更新残差。若下一层没有 PLE，
        # 就将下一层的 RMSNorm 融入本层的 FFN 注入操作。
        if is_corex():
            for layer, following in zip(self.layers_infer, self.trans_layers_weight[1:]):
                if following.ngram_embedding is None:
                    layer.next_attn_norm = following.attn_hc_norm.weight
        layers = [w for w in self.trans_layers_weight if w.ngram_embedding is not None]
        page_size = get_page_size()
        slots = (self.mem_manager.size // page_size + 1) * page_size
        requests = self.req_manager.req_to_token_indexs.shape[0]
        self.engram_hasher = Qwen4EngramHasher(self.config, layers, slots) if layers else None
        self.ple_histories = {}
        for weight in layers:
            # 为投机解码的后缀预留空间，防止被拒绝的 token 覆盖已接受的前缀。
            depth = (self.config["ple_conv_kernel_size"] - 1) * self.config["ngram_size"]
            self.ple_histories[weight.layer_num_] = torch.zeros(
                (requests, depth + self.args.mtp_step + 1, self.config["hidden_size"] * self.config["hc_count"]),
                device=self.target_device,
                dtype=self.data_type,
            )
        self.qsa_states = {}
        if self.args.max_req_total_len > self.config["indexer_budget"]:
            ratio = self.config["indexer_compress_ratio"]
            stride = ratio if page_size % ratio == 0 else 1
            dim = self.config["indexer_head_dim"]
            rotary = int(self.config["head_dim"] * self.config["rope_scaling"]["partial_rotary_factor"])
            full_layers = [layer for layer in self.layers_infer if not layer.is_linear_attention_layer]
            for layer in full_layers:
                pooled = torch.empty((slots // stride, dim), dtype=self.data_type, device=self.target_device)
                tail = pooled.new_zeros((requests, ratio + self.args.mtp_step + 1, dim + 2 * rotary))
                self.qsa_states[layer.layer_num_] = (pooled, tail, stride)
            if (
                not self.is_mtp_draft_model
                and self.data_type == torch.bfloat16
                and (self.batch_max_tokens or 0) >= MIN_SPARSE_ROWS
                and self.args.max_req_total_len >= self.config["indexer_budget"] + MIN_SPARSE_ROWS
                and any(layer.supports_tiled_qsa for layer in full_layers)
            ):
                warmup_split_sparse_prefill(
                    self.target_device, full_layers[0].tp_q_head_num_, self.config["head_dim"],
                    self.config["indexer_budget"], ratio,
                    page_size=page_size,
                    request_table=None if self.args.enable_prefill_cudagraph else self.req_manager.req_to_token_indexs,
                )

        if not self.args.disable_dynamic_prompt_cache:
            # PLE 按请求保存。Engram 和 QSA 池化结果随 KV 槽位共享，仅在换页时搬移。
            self.req_manager.prefix_histories.extend(self.ple_histories.values())
            if self.engram_hasher is not None:
                self.req_manager.kv_slot_states[1].append(self.engram_hasher.token_ids_by_slot)
            for pooled, tail, stride in self.qsa_states.values():
                self.req_manager.kv_slot_states[stride].append(pooled)
                # 只有缓存边界切开压缩组时，下一组池化才需要前缀的原始 key。
                if self.args.linear_att_hash_page_size % ratio:
                    self.req_manager.prefix_histories.append(tail)
