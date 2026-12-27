from functools import lru_cache
from itertools import islice

import torch

from lightllm.models.qwen3_5_moe.layer_weights.transformer_layer_weight import Qwen35MOETransformerLayerWeight
from lightllm.common.basemodel.layer_weights.meta_weights import (
    ParameterWeight,
    QKGEMMANormWeight,
    ROWMMWeight,
)
from .engram_weight import Qwen4EngramWeight, prime_bucket_counts


class Qwen4MoeTransformerLayerWeight(Qwen35MOETransformerLayerWeight):
    def get_quant_method(self, name):
        from lightllm.common.quantization.w8a8 import w8a8CorexQuantizationMethod

        method = super().get_quant_method(name)
        if isinstance(method, w8a8CorexQuantizationMethod) and self.data_type_ == torch.bfloat16:
            # GEMV 和 GEMM 的反量化顺序不同，固定投影算法，避免解码批次跨过 16 行时改变结果。
            method.force_gemm = True
        return method

    def _init_moe_gates(self, gate_name, shared_gate_name):
        from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.impl.corex_impl import FuseMoeCorex
        from lightllm.common.quantization.no_quant import CorexNoQuantization
        from lightllm.utils.sgl_utils import sgl_ops

        if not isinstance(self.experts.fuse_moe_impl, FuseMoeCorex) or sgl_ops is not None:
            self.fused_router = None
            return super()._init_moe_gates(gate_name, shared_gate_name)

        # CoreX 的 TP 路由将共享门控放在最后一列，只有前面的路由专家参与 softmax。
        self.fused_router = ROWMMWeight(
            self.network_config_["hidden_size"],
            [self.n_routed_experts, 1],
            [gate_name, shared_gate_name],
            self.data_type_,
            # 使用 CoreX 的 BF16 投影，避免批次大小改变路由分数的累加顺序。
            quant_method=CorexNoQuantization(),
            tp_rank=0,
            tp_world_size=1,
        )

    def _init_weight(self):
        super()._init_weight()
        self._init_hyper_connection()
        if not self.is_linear_attention_layer:
            self._init_qsa_indexer()
        self.ngram_embedding = None
        if self.layer_num_ + 1 in self.network_config_.get("ple_layer_ids", ()):
            self._init_ple()

    def _init_hyper_connection(self):
        config, dtype = self.network_config_, self.data_type_
        branches, rank = config["hc_count"], config["hc_lowrank"]
        width = branches * config["hidden_size"]
        prefix = f"model.layers.{self.layer_num_}"
        attn = f"{prefix}.attn_hyper_connection"
        self.attn_hc_norm = ParameterWeight(f"{attn}.hc_norm.weight", dtype, (width,))
        self.attn_hc_down = ParameterWeight(f"{attn}.input_mix_weight_down.weight", dtype, (rank, width))
        self.attn_hc_up = ParameterWeight(f"{attn}.input_mix_weight_up.weight", dtype, (width, rank))
        self.attn_hc_inject = ParameterWeight(f"{attn}.block_inject_weight.weight", dtype, (branches, width))
        mlp = f"{prefix}.mlp_hyper_connection"
        self.mlp_hc_norm = ParameterWeight(f"{mlp}.hc_norm.weight", dtype, (width,))
        self.mlp_hc_down = ParameterWeight(f"{mlp}.input_mix_weight_down.weight", dtype, (rank, width))
        self.mlp_hc_up = ParameterWeight(f"{mlp}.input_mix_weight_up.weight", dtype, (width, rank))
        self.mlp_hc_inject = ParameterWeight(f"{mlp}.block_inject_weight.weight", dtype, (branches, width))

    def _init_qsa_indexer(self):
        config, dtype = self.network_config_, self.data_type_
        prefix = f"model.layers.{self.layer_num_}.self_attn.indexer"
        head_dim = config["indexer_head_dim"]
        # 各 TP 进程先对收集到的相同隐藏状态行做投影，再按分片选择。
        self.indexer_qk_proj = ROWMMWeight(
            config["hidden_size"],
            [(config["indexer_n_heads"] + 1) * head_dim],
            f"{prefix}.index_qk_proj.weight",
            dtype,
            tp_rank=0,
            tp_world_size=1,
        )
        self.indexer_q_norm = ParameterWeight(f"{prefix}.q_layernorm.weight", dtype, (head_dim,))
        self.indexer_k_norm = ParameterWeight(f"{prefix}.k_layernorm.weight", dtype, (head_dim,))

    def _init_ple(self):
        config, dtype = self.network_config_, self.data_type_
        prefix = f"model.layers.{self.layer_num_}.ple"
        hidden = config["hidden_size"]
        width = hidden * config["hc_count"]
        embed_dim = config.get("ple_embed_dim", hidden)
        # 各 TP 进程的嵌入结果已经合并。
        self.ple_key_proj = ROWMMWeight(
            embed_dim, [width], f"{prefix}.key_proj.weight", dtype, tp_rank=0, tp_world_size=1
        )
        self.ple_value_proj = ROWMMWeight(
            embed_dim, [hidden], f"{prefix}.value_proj.weight", dtype, tp_rank=0, tp_world_size=1
        )
        self.ple_key_norm = ParameterWeight(f"{prefix}.norm_key.weight", dtype, (width,))
        self.ple_query_norm = ParameterWeight(f"{prefix}.norm_query.weight", dtype, (width,))
        self.ple_conv_norm = ParameterWeight(f"{prefix}.norm_conv.weight", dtype, (width,))
        self.ple_conv = ParameterWeight(f"{prefix}.conv1d.weight", dtype, (width, 1, config["ple_conv_kernel_size"]))

        ngram_prefix = f"{prefix}.ple_embedding"
        ngram_size = config["ngram_size"]
        heads = (ngram_size - 1) * config["heads_per_ngram"]
        self.ngram_multipliers = ParameterWeight(f"{ngram_prefix}.layer_multipliers", torch.int64, (ngram_size,))
        self.ngram_vocab_sizes = ParameterWeight(f"{ngram_prefix}.ngram_heads_vocab_sizes", torch.int64, (heads,))
        self.ngram_offsets = ParameterWeight(f"{ngram_prefix}.ngram_heads_offsets", torch.int64, (heads,))
        table_rows, dim = ngram_table_shape(
            config["ngram_vocab_size_base"],
            heads,
            config["ple_layer_ids"].index(self.layer_num_ + 1),
            embed_dim,
            config["make_ngram_vocab_size_divisible_by"],
        )
        embedding_prefix = f"{ngram_prefix}.ngram_embedding"
        shard_names = [f"{embedding_prefix}.shard_{index}.weight" for index in range(config["split_ngram_parts"])]
        self.ngram_embedding = Qwen4EngramWeight(
            weight_names=shard_names or [f"{embedding_prefix}.weight"],
            table_rows=table_rows,
            dim=dim,
            output_dtype=self.data_type_,
        )

    def _init_norm(self):
        if not self.is_linear_attention_layer:
            self.qk_norm_weight_ = QKGEMMANormWeight(
                self.head_dim,
                self._q_norm_name,
                self._k_norm_name,
                torch.float32,
            )


@lru_cache(maxsize=None)
def ngram_table_shape(base: int, heads: int, ple_index: int, embedding_dim: int, padding: int):
    first_head = ple_index * heads
    bucket_counts = islice(prime_bucket_counts(base), first_head, first_head + heads)
    total = sum(bucket_counts)
    return ((total + padding - 1) // padding) * padding, embedding_dim // heads
