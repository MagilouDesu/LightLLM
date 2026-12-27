from typing import Optional

import torch
import triton

from lightllm.utils.device_utils import is_corex
from ..triton_kernel.indexer import QSA_POOL_TILE, qsa_compute_scores, qsa_expand_indices, qsa_normalize_rotate_query


class Qwen4QSAIndexer:
    def __init__(self, config):
        self.head_dim = config["indexer_head_dim"]
        self.token_budget = config["indexer_budget"]
        self.compress_ratio = config["indexer_compress_ratio"]
        self.block_budget = self.token_budget // self.compress_ratio
        self.slot_width = self.token_budget + self.compress_ratio - 1
        self.eps = config["rms_norm_eps"]
        self.topk = None
        if is_corex():
            try:
                from ixformer.inference.functions import dsa_update_topk_indices
            except ImportError:
                pass
            else:
                self.topk = dsa_update_topk_indices

    @torch.no_grad()
    def select(
        self,
        projected: torch.Tensor,
        norm_weight: torch.Tensor,
        infer_state,
        layer_num: int,
        query_chunk_size: int = 256,
        *,
        max_visible_length: Optional[int] = None,
        ordered_kv: bool = False,
    ) -> torch.Tensor:
        # 有序前缀无需显式存储。下方所有张量的行索引都相对于后缀起点。
        batch = infer_state.qsa_batch
        cache, _, physical_stride = infer_state.qsa_states[layer_num]
        indices = infer_state.req_manager.req_to_token_indexs
        start, slot_map = (self.token_budget, None) if ordered_kv else (0, indices)
        requests = batch.query_rows[start:]
        visible_lengths = batch.visible_lengths[start:]
        query = qsa_normalize_rotate_query(projected[start:], norm_weight, batch.cos[start:], batch.sin[start:], self.eps)
        tokens = query.shape[0]
        output = torch.empty((tokens, self.slot_width), dtype=torch.int32, device=query.device)
        blocks = min(indices.shape[1], cache.shape[0] * physical_stride) // self.compress_ratio
        if max_visible_length is not None:
            visible_blocks = max_visible_length // self.compress_ratio
            # 分数缓冲区只需按池分块大小对齐，无需向上取整到 2 的幂。
            blocks = min(blocks, triton.cdiv(visible_blocks, QSA_POOL_TILE) * QSA_POOL_TILE)
        # CoreX 额外取一个候选，展开槽位时据此判断预算边界是否同分。
        topk = min(blocks, self.block_budget + (self.topk is not None))
        max_score_elements = 16 * 1024 * 1024
        query_chunk_size = min(query_chunk_size, max(1, max_score_elements // max(blocks, 1)))
        rows = min(tokens, query_chunk_size)
        score_buffer = query.new_empty((rows, blocks), dtype=torch.float32)
        min_visible_pools = 0
        if self.topk is not None:
            min_visible_pools = self.block_budget + 1
            pool_lengths = infer_state.qsa_pool_lengths[start:]
            selected_buffer = output.new_empty((rows, topk))
            starts = output.new_zeros(rows)
        for first in range(0, tokens, query_chunk_size):
            count = min(query_chunk_size, tokens - first)
            scores = score_buffer[:count]
            qsa_compute_scores(
                query,
                cache,
                requests,
                visible_lengths,
                indices,
                scores,
                first,
                self.compress_ratio,
                physical_stride,
                min_visible_pools=min_visible_pools,
                # 解码和短查询图共用固定行宽，按实际可见池数控制循环。
                is_decode=max_visible_length is None,
            )
            if self.topk is not None:
                # CoreX 按每行的实际长度选择 top-k，跳过计算图的填充位置。
                selected = selected_buffer[:count]
                self.topk(scores, starts[:count], pool_lengths[first : first + count], topk, selected)
            else:
                selected = torch.topk(scores, topk, dim=-1, sorted=False).indices
            qsa_expand_indices(
                selected, requests, visible_lengths, slot_map, output, first, self.block_budget, self.compress_ratio,
                scores=scores,
            )
        return output
