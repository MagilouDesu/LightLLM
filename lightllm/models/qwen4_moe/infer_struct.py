from copy import copy
from dataclasses import dataclass
from types import SimpleNamespace

import torch

from lightllm.common.basemodel.attention.triton.fp import CoreXTritonDecodeAttState, CoreXTritonPrefillAttState
from lightllm.models.qwen3_5.infer_struct import Qwen35InferStateInfo
from .triton_kernel.sparse_attention import MIN_SPARSE_ROWS
from .triton_kernel.input_metadata import (
    PREFILL_GRAPH_REQUESTS,
    SPARSE_GRAPH_TOKENS,
    build_qwen4_decode_metadata,
    build_qwen4_prefill_metadata,
    combine_mrope,
    update_prefill_graph,
)


@dataclass(frozen=True)
class PackedBatchMetadata:
    # 每对相邻偏移界定打包查询中的一个 token 段。
    b1_cu_q_seq_len: torch.Tensor
    active_rows: torch.Tensor
    key_lengths: torch.Tensor
    query_rows: torch.Tensor
    visible_lengths: torch.Tensor
    token_mask: torch.Tensor
    # 解码时，b1_cu_q_seq_len 已记录每一行所属段的起点。
    query_starts: torch.Tensor | None = None

    @classmethod
    @torch.no_grad()
    def prepare(cls, state, **pool_args):
        hold = state.req_manager.HOLD_REQUEST_ID
        if not state.is_prefill:
            return cls(*build_qwen4_decode_metadata(state.b_req_idx, state.b_seq_len, hold, **pool_args))
        return cls(
            *build_qwen4_prefill_metadata(
                state.b_req_idx,
                state.b_seq_len,
                state.b1_cu_q_seq_len,
                state.input_ids.numel(),
                hold,
                use_graph=state.use_prefill_graph,
                **pool_args,
            )
        )

    def copy_from(self, other: "PackedBatchMetadata", *, is_prefill: bool):
        self.b1_cu_q_seq_len.copy_(other.b1_cu_q_seq_len, non_blocking=True)
        self.active_rows.copy_(other.active_rows, non_blocking=True)
        self.key_lengths.copy_(other.key_lengths, non_blocking=True)
        # 解码时 query_rows 与 b_req_idx 共享存储，基类回放前已拷贝该张量。
        if is_prefill:
            self.query_rows.copy_(other.query_rows, non_blocking=True)
            self.query_starts.copy_(other.query_starts, non_blocking=True)
        self.visible_lengths.copy_(other.visible_lengths, non_blocking=True)
        self.token_mask.copy_(other.token_mask, non_blocking=True)


@dataclass(frozen=True)
class QSASelection:
    max_visible_length: int | None = None
    dense_prefix: int = 0
    full_sparse: bool = False
    ordered_candidate: bool = False
    tiled_ranges: tuple[tuple[int, int], ...] = ()

    @staticmethod
    def _tiled_ranges(lengths, cached_lengths, budget):
        # 按单请求的分界选择分块归约，避免拼批改变 softmax 的累加顺序。
        # 相邻的稀疏段可共用一次启动，短段和密集前缀仍使用在线归约。
        if lengths is None or cached_lengths is None:
            return ()
        ranges = []
        offset = 0
        for length, cached in zip(lengths, cached_lengths):
            end = offset + length
            start = offset + (0 if cached else budget)
            if (not cached or cached >= budget) and end - start >= MIN_SPARSE_ROWS:
                if ranges and ranges[-1][1] == start:
                    start = ranges.pop()[0]
                ranges.append((start, end))
            offset = end
        return tuple(ranges)

    @classmethod
    def prepare(cls, state, budget, *, kv_only=False):
        if kv_only or (state.is_prefill and state.max_kv_seq_len <= budget):
            return None
        # 同一张解码图需要支持不同的上下文长度。
        if not state.is_prefill:
            return cls()
        bound = state.max_kv_seq_len
        if state.batch_size != 1:
            return cls(
                max_visible_length=bound,
                tiled_ranges=cls._tiled_ranges(state.prefill_q_lengths, state.b_ready_cache_len_cpu, budget),
            )
        cached = bound - state.input_ids.numel()
        if cached:
            return cls(max_visible_length=bound, full_sparse=cached >= budget)
        return cls(
            max_visible_length=bound,
            dense_prefix=budget,
            full_sparse=True,
            ordered_candidate=budget + MIN_SPARSE_ROWS <= bound <= 16384,
        )


class Qwen4MoeInferStateInfo(Qwen35InferStateInfo):
    linear_att_snapshot = None

    # 同一张解码图的行数固定，每行只有一个查询，因此查询长度和累计偏移无需重复拷贝。
    # QSA 的请求分组边界可能变化，由 PackedBatchMetadata 单独更新。
    _decode_graph_skip = Qwen35InferStateInfo._decode_graph_skip | {
        "b_q_seq_len",
        "b1_cu_q_seq_len",
        # 图外已根据位置和偏移查表，图内只读更新后的旋转编码。
        "position_ids",
        "b_position_delta",
        # Qwen4 使用原生 KV，图内不读取 Int8KV 的共享前缀信息。
        "b_shared_seq_len",
        "b_shared_radix_node_id",
    }

    def _init_graph_attention(self):
        # 推理进程完成启动参数初始化后才能加载 FLA 算子。
        from lightllm.common.basemodel.triton_kernel.linear_att.fla.ops.index import (
            prepare_chunk_indices,
            prepare_chunk_offsets,
        )

        # 图内固定请求容量，图外取最后一个 token 时仍用原始偏移。
        att = copy(self)
        att.batch_size = min(PREFILL_GRAPH_REQUESTS, self.req_manager.max_request_num)
        att.max_q_seq_len = att.max_kv_seq_len = self.input_ids.numel()
        att.b_req_idx = self.b_req_idx.new_empty(att.batch_size)
        att.b_seq_len = self.qwen4_moe_metadata.key_lengths[: att.batch_size]
        att.b_ready_cache_len = torch.zeros_like(att.b_req_idx)
        # 前几段各占一个 token，剩余 token 全归末段，此时分块数达到上界。
        # 在捕获前按这个上界建立 FLA 缓存，回放只更新内容。
        cu = torch.arange(att.batch_size + 1, dtype=torch.int32, device=self.input_ids.device)
        cu[-1] = att.max_q_seq_len
        att.b1_cu_q_seq_len = cu
        att.b1_cu_kv_seq_len = torch.zeros_like(cu)
        att.b_q_start_loc = cu[:-1]
        lengths = [1] * (att.batch_size - 1) + [att.max_q_seq_len - att.batch_size + 1]
        self._graph_chunk_maps = prepare_chunk_indices(cu, 64, lengths_cpu=lengths), prepare_chunk_offsets(cu, 64)
        self.prefill_att_state.infer_state = self.prefill_att_state1.infer_state = att
        self.prefill_att_state1.b_conv_buffer_idx = att.b_req_idx
        self.prefill_att_state1.b_ssm_buffer_idx = torch.empty_like(att.b_req_idx)
        self.prefill_att_state1.chunk_indices = self._graph_chunk_maps[0]
        self.prefill_att_state1.has_initial_state = torch.empty_like(att.b_req_idx, dtype=torch.bool)
        self._update_graph_attention()

    def _update_graph_attention(self):
        linear = self.prefill_att_state1
        update_prefill_graph(
            self.qwen4_moe_metadata,
            linear.b_conv_buffer_idx,
            linear.infer_state.b_ready_cache_len,
            linear.has_initial_state,
            linear.infer_state.b1_cu_q_seq_len,
            linear.infer_state.b1_cu_kv_seq_len,
            linear.b_ssm_buffer_idx,
            *self._graph_chunk_maps,
            self.req_manager.HOLD_REQUEST_ID,
            self.req_manager.ssm_slots_per_req,
        )
        self._init_full_attention(self.prefill_att_state)

    def _init_full_attention(self, state):
        # CoreX 的 QSA 直接读取本批 KV 或请求槽位，不使用普通注意力的页表。
        if not self.qsa_states or not isinstance(state, (CoreXTritonPrefillAttState, CoreXTritonDecodeAttState)):
            state.init_state()

    def init_att_state(self):
        if self.use_prefill_graph:
            if self.capture_prefill_graph:
                self._init_graph_attention()
            return
        if self.is_prefill:
            full, linear = self.prefill_att_state, self.prefill_att_state1
        else:
            full, linear = self.decode_att_state, self.decode_att_state1
        self._init_full_attention(full)
        # 草稿模型没有线性注意力层。
        if linear is None:
            return
        linear.init_state()
        # 只有预填充提供 CPU 端查询长度，卷积和 GDN 共用一份分块索引。
        if self.prefill_q_lengths is not None and self.platform_backend.name == "corex":
            from lightllm.common.basemodel.triton_kernel.linear_att.fla.ops.index import prepare_chunk_indices

            linear.snapshot = self.linear_att_snapshot
            linear.chunk_indices = prepare_chunk_indices(self.b1_cu_q_seq_len, 64, lengths_cpu=self.prefill_q_lengths)

    def init_some_extra_state(self, model, *, kv_only=False):
        super().init_some_extra_state(model)
        self.hc_normalized = None
        self.qsa_states = model.qsa_states
        self.qsa_selection = None
        if self.qsa_states:
            pool_args = {}
            budget = model.config["indexer_budget"]
            # 图捕获时只有占位请求，按查询分桶固定索引器路径，回放时按实际可见长度选取 KV。
            if self.use_prefill_graph and self.input_ids.numel() <= SPARSE_GRAPH_TOKENS:
                self.qsa_selection = QSASelection()
            else:
                self.qsa_selection = QSASelection.prepare(self, budget, kv_only=kv_only)
            if self.qsa_selection is not None:
                rows = self.input_ids.numel() if self.is_prefill else self.b_req_idx.numel()
                self.qsa_pool_lengths = self.b_req_idx.new_empty((rows,), dtype=torch.int32)
                pool_args = dict(
                    pool_lengths=self.qsa_pool_lengths, ratio=model.config["indexer_compress_ratio"], budget=budget
                )
            meta = PackedBatchMetadata.prepare(self, **pool_args)
            self.qsa_cos, self.qsa_sin = combine_mrope(
                self.position_cos, self.position_sin, model.config["rope_scaling"]["mrope_section"]
            )
            self.qsa_batch = SimpleNamespace(
                cos=self.qsa_cos, sin=self.qsa_sin, mem_indices=self.mem_index, **vars(meta)
            )
        else:
            meta = PackedBatchMetadata.prepare(self)
        self.qwen4_moe_metadata = meta
        if self.use_prefill_graph:
            # 所有层共用相同的填充行。将掩码直接保存为张量字段，
            # 基类就会在每次 prefill 图回放前更新它。
            self.prefill_padding_mask = ~meta.token_mask[:, None]
        self.ple_inputs = {}
        if model.engram_hasher is None:
            return
        slots = self.req_manager.req_to_token_indexs
        rows = model.engram_hasher.compute_embedding_row_ids(
            self.input_ids,
            self.mem_index,
            meta.visible_lengths,
            meta.query_rows,
            slots,
        )
        for layer, idx in model.engram_hasher.layer_indices.items():
            table = model.trans_layers_weight[layer].ngram_embedding
            # 主机端查表在图捕获外完成。若表位于设备端，回放前只需拷贝行 ID，
            # 归约可在图内完成。
            ids = rows[:, idx]
            inputs = ids if table.device_lookup else table.lookup(ids, self.dist_group)
            self.ple_inputs[layer] = (inputs, model.ple_histories[layer])

    def copy_for_cuda_graph(self, new_infer_state):
        super().copy_for_cuda_graph(new_infer_state)
        self._copy_qwen4_inputs(new_infer_state)

    def copy_for_prefill_cuda_graph(self, new_infer_state):
        if self is new_infer_state:
            return
        super().copy_for_prefill_cuda_graph(new_infer_state)
        self._copy_qwen4_inputs(new_infer_state)
        self._update_graph_attention()

    def _copy_qwen4_inputs(self, new_infer_state):
        self.qwen4_moe_metadata.copy_from(new_infer_state.qwen4_moe_metadata, is_prefill=self.is_prefill)
        for layer, (inputs, _) in self.ple_inputs.items():
            inputs.copy_(new_infer_state.ple_inputs[layer][0])
