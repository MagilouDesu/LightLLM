import uuid
from collections import OrderedDict
from lightllm.utils.envs_utils import can_reuse_local_small_pages, get_page_size
import numpy as np
from ...batch import Batch, Req
from lightllm.server.router.req_queue.base_queue import BaseQueue


class ChunkedPrefillQueue(BaseQueue):
    def __init__(self, args, router, dp_index, dp_size_in_node) -> None:
        super().__init__(args, router, dp_index, dp_size_in_node)
        self.batch_max_tokens = self.batch_max_tokens * 2

        # 仅用本地缓存历史估算首块开销。
        self._recent_prefixes = None
        if (
            args.hardware_platform == "maca"
            and not args.disable_chunked_prefill
            and not args.disable_dynamic_prompt_cache
            and (args.linear_att_cache_size or 0) > 0
            and can_reuse_local_small_pages(args)
        ):
            self._recent_prefixes = OrderedDict()

    @staticmethod
    def _prefix_key(req: Req):
        pages = req.linear_att_token_hash_list
        n = pages.size
        if not n or req.sample_params.disable_prompt_cache:
            return None
        # 每个 128 位累积哈希占两个连续的 uint64 槽位。
        return pages.items[2 * n - 2], pages.items[2 * n - 1], n

    def _first_chunk_estimate(self, req: Req):
        full = req.get_first_router_need_tokens()
        if self._recent_prefixes is None:
            return full
        key = self._prefix_key(req)
        if key not in self._recent_prefixes:
            return full
        # 整页未命中时仍需关注完整前缀。排队至少四条才放宽双请求预算。
        # 后端再校验实际命中、显存和计算预算。
        page = self.args.linear_att_hash_page_size
        suffix = req.input_len - key[2] * page
        if suffix >= page:
            if len(self.waiting_req_list) < 4:
                return full
            return min(full, max(suffix, self.batch_max_tokens // 3 + 1))
        return min(full, max(suffix, (self.batch_max_tokens + 15) // 16))

    def _defer_long_prefill(self, req: Req, current_batch: Batch) -> bool:
        if self._recent_prefixes is None or current_batch is None:
            return False
        # 优先完成当前大页的短尾，避免长请求拖慢首字。忽略暂停和其他 DP 的请求。
        big_page = self.args.linear_att_hash_page_size * self.args.linear_att_page_block_num
        if not req.linear_att_token_hash_list.size or req.get_first_router_need_tokens() <= big_page:
            return False
        if self._prefix_key(req) in self._recent_prefixes:
            return False
        return any(
            active.sample_params.suggested_dp_index == self.dp_index
            and not active.is_paused
            and not active.is_infer_decode()
            for active in current_batch.reqs
        )

    def _init_cache_list(self, current_batch: Batch, is_busy):
        if current_batch is not None:
            self.cache_len_list = [
                req.get_tuple_tokens(is_busy, self.router.router_statics.ema_req_out_len)
                for req in current_batch.reqs
                if req.sample_params.suggested_dp_index == self.dp_index
            ]
        else:
            self.cache_len_list = []
        return

    # @calculate_time(show=True, min_cost_ms=0.1)
    def _can_add_new_req(self, req: Req, is_busy, new_batch_first_router_need_tokens):
        self.cache_len_list.append(
            req.get_tuple_tokens(is_busy, self.router.router_statics.ema_req_out_len)
        )  # hard to analysis
        self.cache_len_list.sort(key=lambda x: -x[1])

        left_out_len_array = np.array([e[1] for e in self.cache_len_list])
        has_run_len_array = np.array([e[0] for e in self.cache_len_list])
        cum_run_len_array = np.cumsum(has_run_len_array)
        size_array = np.arange(1, len(self.cache_len_list) + 1, 1)

        need_max_token_num = (left_out_len_array * size_array + cum_run_len_array).max()
        page_size = get_page_size()
        page_remaining = len(self.cache_len_list) * (page_size - 1) if page_size > 1 else 0
        ok_token_num = need_max_token_num < self.max_total_tokens - page_remaining

        ok_req_num = len(self.cache_len_list) <= self.running_max_req_size

        new_batch_first_router_need_tokens += self._first_chunk_estimate(req)
        ok_prefill = new_batch_first_router_need_tokens <= self.batch_max_tokens

        if ok_token_num and ok_req_num and ok_prefill:
            self.router.shared_token_load.set_estimated_peak_token_count(need_max_token_num, self.dp_index)
            self.router.shared_token_load.set_dynamic_max_load(
                need_max_token_num / self.max_total_tokens,
                self.dp_index,
            )
            return True, new_batch_first_router_need_tokens
        else:
            return False, new_batch_first_router_need_tokens

    # @calculate_time(show=True, min_cost_ms=10)
    def generate_new_batch(self, current_batch: Batch):
        if len(self.waiting_req_list) == 0:
            return None

        # 如果当前已经被调度的请求数量超过了上限，直接不调度新的请求了。
        exist_req_num = self.get_batch_dp_req_size(current_batch)
        req_is_full = exist_req_num >= self.running_max_req_size
        if req_is_full:
            return None

        self.filter_aborted_reqs()
        if len(self.waiting_req_list) == 0:
            return None

        is_busy = self.is_busy()

        new_batch_first_router_need_tokens = (
            0 if current_batch is None else current_batch.get_batch_decode_need_tokens()[self.dp_index]
        )

        self._init_cache_list(current_batch, is_busy)
        can_run_list = []
        consumed_req_count = 0

        waiting_queue = self.waiting_req_list

        for req in waiting_queue:
            if self._defer_long_prefill(req, current_batch):
                break
            ok_insert, new_batch_first_router_need_tokens = self._can_add_new_req(
                req, is_busy, new_batch_first_router_need_tokens
            )
            if ok_insert:
                consumed_req_count += 1
                can_run_list.append(req)
            else:
                break
        new_batch = None
        if len(can_run_list) != 0:
            new_batch = Batch(uuid.uuid4().int, can_run_list, dp_size_in_node=self.dp_size_in_node)
        if self._recent_prefixes is not None:
            for req in can_run_list:
                key = self._prefix_key(req)
                if key is not None:
                    self._recent_prefixes[key] = None
                    self._recent_prefixes.move_to_end(key)
                    if len(self._recent_prefixes) > self.args.linear_att_cache_size:
                        self._recent_prefixes.popitem(last=False)
        self.waiting_req_list = self.waiting_req_list[consumed_req_count:]
        return new_batch

    def _calcu_batch_token_load_batch_not_none(self, current_batch: Batch):
        is_busy = self.is_busy()
        self._init_cache_list(current_batch, is_busy)
        if len(self.cache_len_list) != 0:
            self.cache_len_list.sort(key=lambda x: -x[1])
            left_out_len_array = np.array([e[1] for e in self.cache_len_list])
            has_run_len_array = np.array([e[0] for e in self.cache_len_list])
            cum_run_len_array = np.cumsum(has_run_len_array)
            size_array = np.arange(1, len(self.cache_len_list) + 1, 1)
            need_max_token_num = (left_out_len_array * size_array + cum_run_len_array).max()
        else:
            need_max_token_num = 0

        return (
            need_max_token_num,
            need_max_token_num / self.max_total_tokens,
        )
