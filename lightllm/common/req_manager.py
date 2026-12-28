import torch
import triton
import collections

from triton.backends import Backend
from lightllm.common.linear_att_cache_manager.config_objs import LinearAttCacheConfig

from lightllm.platform import get_backend
from lightllm.utils.log_utils import init_logger
from .kv_cache_mem_manager import MemoryManager
from typing import List, Optional, TYPE_CHECKING, Union
from lightllm.common.basemodel.triton_kernel.mtp_utils import gen_b_req_mtp_start_loc
from lightllm.utils.envs_utils import get_env_start_args, get_page_size
from lightllm.utils.config_utils import get_vocab_size
from lightllm.server.router.model_infer.pin_mem_manager import g_pin_mem_manager
from lightllm.common.linear_att_cache_manager.layer_cache import LayerCache
from lightllm.common.linear_att_cache_manager.linear_att_buffer_manager import LinearAttCacheManager

if TYPE_CHECKING:
    from lightllm.server.core.objs.start_args_type import StartArgs
    from lightllm.server.router.model_infer.infer_batch import InferReq

logger = init_logger(__name__)


class _ReqNode:
    def __init__(self, index):
        self.index = index
        self.next: "_ReqNode" = None


class _ReqLinkedList:
    def __init__(self, max_request_num):
        self.nodes = [_ReqNode(i) for i in range(max_request_num)]
        self.marks = [0 for _ in range(max_request_num)]
        self.root_node = _ReqNode(-1)
        for i in range(0, max_request_num - 1):
            self.nodes[i].next = self.nodes[i + 1]
        self.root_node.next = self.nodes[0]
        self.can_alloc_size = max_request_num
        return

    def alloc(self):
        if self.root_node.next is None:
            logger.warning("alloc req index fail")
            return None
        get_node = self.root_node.next
        self.root_node.next = self.root_node.next.next
        assert self.marks[get_node.index] == 0
        self.marks[get_node.index] = 1
        self.can_alloc_size -= 1
        return get_node.index

    def free(self, index):
        assert self.marks[index] == 1
        node = self.nodes[index]
        node.next = self.root_node.next
        self.root_node.next = node
        self.marks[index] = 0
        self.can_alloc_size += 1
        return

    def is_all_free(self):
        return self.can_alloc_size == len(self.marks)


class ReqManager:
    def __init__(self, max_request_num, max_sequence_length, mem_manager: MemoryManager):
        platform_backend = get_backend()
        self.target_device = platform_backend.runtime.target_device()
        # 这里对最大请求数量的管理在默认上多申请了一个，主要是 index 为 max_request_num 代表
        # 的这个请求管理 id， 主要是为了兼容 DP 运行模式下，让各个 DP 能 padding 到 DP 中最大
        # 的那个batch size 进行运行，所有 padding 的请求都会使用预留的这个请求管理 id 进行处理
        # 这样让 DP 的实现更为简化一些。
        self.req_list = _ReqLinkedList(max_request_num)
        self.req_to_token_indexs = torch.zeros(
            (max_request_num + 1, max_sequence_length), dtype=torch.int32, device=self.target_device
        )
        self.mem_manager = mem_manager
        self.req_sampling_params_manager = ReqSamplingParamsManager(
            max_request_num, device=self.target_device, platform_backend=platform_backend
        )
        self.max_request_num = max_request_num
        self.HOLD_REQUEST_ID = max_request_num

    def alloc(self):
        return self.req_list.alloc()

    def calc_real_need_token_num(self, need_token_num, b_seq_len, b_ready_cache_len=None):
        page_size = get_page_size()
        if page_size == 1:
            return need_token_num
        if b_ready_cache_len is not None:
            # 已分配的尾页仍可写入，不应为这些槽位淘汰前缀缓存。
            pages = triton.cdiv(b_seq_len, page_size) - triton.cdiv(b_ready_cache_len, page_size)
            return pages.sum() * page_size
        # 解码只在页首分配新页，尾页内的验证和草稿 token 不占用额外容量。
        return ((b_seq_len - 1) % page_size == 0).sum() * page_size

    def calc_last_mem_index_in_prefill(self, mem_indices, b_seq_len, b_ready_cache_len=None):
        b_token_len = b_seq_len
        if b_ready_cache_len is not None:
            b_token_len = b_seq_len - b_ready_cache_len
        b_token_len_cumsum = torch.cumsum(b_token_len, dim=0)
        b_last_mem_index = mem_indices[b_token_len_cumsum - 1]
        return b_last_mem_index

    def alloc_mem_indices(
        self,
        need_size,
        b_seq_len=None,
        b_ready_cache_len=None,
        b_last_mem_index=None,
        b_req_idx=None
    ) -> torch.Tensor:
        page_size = get_page_size()
        if page_size > 1 and b_seq_len is not None:
            return self._alloc_paged_mem_indices(
                page_size, b_seq_len, b_ready_cache_len, b_last_mem_index, b_req_idx
            )
        return self.mem_manager.alloc(need_size)

    def get_page_aligned_mem_size(self, need_size: int) -> int:
        page_size = get_page_size()
        return ((need_size + page_size - 1) // page_size) * page_size

    def alloc_page_aligned_mem_indices(self, need_size: int) -> torch.Tensor:
        return self.mem_manager.alloc(self.get_page_aligned_mem_size(need_size))

    def free(self, free_req_indexes: List[int], free_token_index):
        for req_index in free_req_indexes:
            self.req_list.free(req_index)

        if self.req_list.is_all_free():
            logger.debug(f"freed all request size {self.req_list.can_alloc_size}")
        self.mem_manager.free(self._expand_to_page_mem_indices(free_token_index))

    def free_req(self, free_req_index: int):
        self.req_list.free(free_req_index)
        if self.req_list.is_all_free():
            logger.debug(f"freed all request size {self.req_list.can_alloc_size}")
        return

    def free_token(self, free_token_index):
        self.mem_manager.free(self._expand_to_page_mem_indices(free_token_index))
        return

    def get_mtp_rejected_mem_indices_to_free(self, rejected_token_indices: torch.Tensor) -> torch.Tensor:
        page_size = get_page_size()
        if page_size > 1:
            rejected_token_indices = torch.unique(
                rejected_token_indices[rejected_token_indices % page_size == 0]
            )
        return self._expand_to_page_mem_indices(rejected_token_indices)

    def free_all(self):
        self.req_list = _ReqLinkedList(self.max_request_num)
        return

    def _expand_to_page_mem_indices(self, free_token_index):
        page_size = get_page_size()
        if page_size > 1:
            if isinstance(free_token_index, list):
                free_token_index = torch.tensor(free_token_index, dtype=torch.int32)
            base_indices = free_token_index[free_token_index % page_size == 0]
            if len(base_indices) == 0:
                return free_token_index
            page_offsets = torch.arange(page_size, dtype=base_indices.dtype, device=base_indices.device)
            return (base_indices[:, None] + page_offsets[None, :]).reshape(-1)

        return free_token_index

    def _alloc_prefill_pages(self, page_size, lengths, cached, last_slots):
        # 单请求从页首开始写时，只有最后一页可能有空槽，直接截取分配结果。
        if lengths.numel() == 1:
            start = cached.item()
            if start % page_size == 0:
                size = lengths.item() - start
                return self.mem_manager.alloc(triton.cdiv(size, page_size) * page_size)[:size]

        # 每个请求占用的页区间包含尚未写满的旧尾页。首尾可以是同一页。
        offsets = cached % page_size
        page_counts = triton.cdiv(lengths, page_size) - cached // page_size
        total = page_counts.sum().item()
        ends = page_counts.cumsum(0)
        limits = lengths.new_full((total,), page_size)
        limits[ends - 1] = (lengths - 1) % page_size + 1
        columns = torch.arange(page_size, dtype=lengths.dtype, device=lengths.device)
        mask = columns < limits[:, None]
        if not offsets.any():
            return self.mem_manager.alloc(total * page_size).view(-1, page_size)[mask]

        # 旧尾页只写剩余槽位，其余页按请求顺序一次分配。
        starts = lengths.new_zeros(total)
        starts[ends - page_counts] = offsets
        reuse = starts != 0
        bases = lengths.new_empty(total)
        bases[reuse] = last_slots.cpu()[offsets != 0] + 1 - starts[reuse]
        new_pages = total - reuse.sum().item()
        bases[~reuse] = self.mem_manager.alloc(new_pages * page_size)[::page_size]
        return (bases[:, None] + columns)[mask & (columns >= starts[:, None])]

    def _alloc_paged_mem_indices(self, page_size, b_seq_len, b_ready_cache_len, b_last_mem_index, b_req_idx):
        b_seq_len = b_seq_len.cpu()
        if b_ready_cache_len is not None:
            return self._alloc_prefill_pages(page_size, b_seq_len, b_ready_cache_len.cpu(), b_last_mem_index)

        assert b_last_mem_index is not None
        b_last_mem_index = b_last_mem_index.cpu()
        need_new_page_mask = (b_seq_len - 1) % page_size == 0
        new_pages_num = int(need_new_page_mask.sum().item())
        # 默认接在请求已有的最后一个槽位之后，遇到新页时改用分配到的页首。
        token_idxs = (b_last_mem_index + 1).to(b_seq_len.dtype)
        if new_pages_num > 0:
            new_pages_tokens = self.mem_manager.alloc(new_pages_num * page_size)
            token_idxs[need_new_page_mask] = new_pages_tokens[::page_size]

        if b_req_idx is None:
            return token_idxs

        # 同一请求的连续草稿 token 共用传入的末尾槽位，用 Python 整数逐行递推。
        # 跨页时保留上面分配的页首，下一行从新页继续。
        req_ids = b_req_idx.tolist()
        lengths = b_seq_len.tolist()
        starts_page = need_new_page_mask.tolist()
        slots = token_idxs.tolist()
        for index in range(1, len(slots)):
            if (
                not starts_page[index]
                and req_ids[index] == req_ids[index - 1]
                and lengths[index] == lengths[index - 1] + 1
            ):
                slots[index] = slots[index - 1] + 1
        return b_seq_len.new_tensor(slots)


class ReqSamplingParamsManager:
    """
    ReqSamplingParamsManager 将输出采样参数中，确定比较固定的部分，纳入到 gpu buffer中进行管理，这样可以更快捷的
    利用 triton kernel 进行处理，对于那些比较动态(部分处理模式下会动态的修改某些后处理参数)，或者存在特殊处理的后处理参数，
    则保留从 InferSamplingParams 中进行动态读取和动态组batch， 具体使用可以参考
    lightllm/server/router/model_infer/mode_backend/generic_post_process.py 文件中的使用方式。
    """

    def __init__(self, max_request_num, device: torch.device, platform_backend: Backend):
        self.target_device = device
        self.platform_backend = platform_backend
        # mode ["cpu_counter", "pin_mem_counter", "gpu_counter"]
        self.penalty_counter_mode = get_env_start_args().penalty_counter_mode
        model_dir = get_env_start_args().model_dir
        self.vocab_size = get_vocab_size(model_dir)
        if self.vocab_size <= 0:
            raise RuntimeError(
                f"invalid vocab_size={self.vocab_size} from model_dir={model_dir}; "
                "cannot allocate penalty token counter (check config.json, AutoConfig, or tokenizer)"
            )
        self.req_to_presence_penalty = torch.zeros(max_request_num + 1, dtype=torch.float32, device=self.target_device)
        self.req_to_frequency_penalty = torch.zeros(max_request_num + 1, dtype=torch.float32, device=self.target_device)
        self.req_to_repetition_penalty = torch.zeros(max_request_num + 1, dtype=torch.float32, device=self.target_device)
        self.mtp_verify_width = get_env_start_args().mtp_step + 1
        if self.mtp_verify_width > 1:
            self._full_mtp_starts = torch.arange(
                0, (max_request_num + 1) * self.mtp_verify_width, self.mtp_verify_width,
                dtype=torch.int32, device=self.target_device,
            )
        self.req_to_next_token_ids = torch.zeros(
            (max_request_num + 1, self.mtp_verify_width),
            dtype=torch.int64,
            device=self.target_device,
        )
        self.req_to_next_token_ids_cpu = (
            torch.zeros(
                (max_request_num + 1, self.mtp_verify_width),
                dtype=torch.int64,
                device="cpu",
                pin_memory=True,
            )
            if get_env_start_args().output_constraint_mode == "xgrammar"
            else None
        )
        self._staged_next_token_ids = None
        self._staged_next_token_index = None
        self._staged_next_token_count = 0
        self.req_to_next_token_scores = (
            torch.zeros_like(self.req_to_next_token_ids, dtype=torch.float32)
            if get_env_start_args().mtp_dynamic_verify
            else None
        )

        self.req_to_exponential_decay_length_penalty = torch.zeros(
            max_request_num + 1, dtype=torch.float32, device=self.target_device
        )

        if self.penalty_counter_mode == "gpu_counter":
            self.req_to_out_token_id_counter = torch.zeros(
                (max_request_num + 1, self.vocab_size), dtype=torch.int32, device=self.target_device
            )
        elif self.penalty_counter_mode == "pin_mem_counter":
            self.req_to_out_token_id_counter = torch.zeros(
                (max_request_num + 1, self.vocab_size), dtype=torch.int32, device="cpu", pin_memory=True
            )

    def get_mtp_start_loc(self, b_mtp_index: torch.Tensor, num_reqs: int) -> torch.Tensor:
        """仅供 MTP 解码调用，返回各请求在验证批次中的只读起始行偏移。"""
        # 每个请求最多占用 mtp_verify_width 行。总行数达到上限时，说明所有请求都占满了验证宽度，
        # 即使启用了动态验证，也可以复用预先计算的起始偏移。
        if b_mtp_index.numel() == num_reqs * self.mtp_verify_width:
            return self._full_mtp_starts[:num_reqs]
        return gen_b_req_mtp_start_loc(b_mtp_index, num_reqs)

    def stage_next_token_ids_cpu(self, b_req_idx: torch.Tensor, reqs: Optional[List] = None) -> None:
        if self.req_to_next_token_ids_cpu is None:
            return
        if reqs is not None:
            constrained_req_ids = [
                req.req_idx
                for req in reqs
                if (
                    req.sampling_param.regular_constraint is not None
                    or req.sampling_param.guided_grammar is not None
                    or req.sampling_param.guided_json is not None
                )
            ]
        elif b_req_idx.numel() == 0:
            constrained_req_ids = []
        else:
            constrained_req_ids = torch.unique(b_req_idx.cpu()).tolist()
        if not constrained_req_ids:
            self._staged_next_token_count = 0
            return

        row_count = len(constrained_req_ids)
        if self._staged_next_token_ids is None or self._staged_next_token_ids.shape[0] < row_count:
            capacity = max(row_count, 8)
            self._staged_next_token_ids = torch.empty(
                (capacity, self.mtp_verify_width), dtype=torch.int64, pin_memory=True
            )
            self._staged_next_token_index = torch.empty((capacity,), dtype=torch.long, pin_memory=True)
        # The CPU copy of the ids is kept for flush; the GPU copy only drives index_select.
        staged_index = self._staged_next_token_index[:row_count]
        staged_index.numpy()[:] = constrained_req_ids
        req_ids_gpu = staged_index.to(device=self.req_to_next_token_ids.device, non_blocking=True)
        rows = self.req_to_next_token_ids.index_select(0, req_ids_gpu)
        self._staged_next_token_ids[:row_count].copy_(rows, non_blocking=True)
        self._staged_next_token_count = row_count

    def flush_staged_next_token_ids_cpu(self) -> None:
        row_count = self._staged_next_token_count
        if row_count <= 0 or self.req_to_next_token_ids_cpu is None:
            return
        self.req_to_next_token_ids_cpu.index_copy_(
            0,
            self._staged_next_token_index[:row_count],
            self._staged_next_token_ids[:row_count],
        )
        self._staged_next_token_count = 0

    def init_req_sampling_params(self, req: "InferReq"):
        shm_param = req.sampling_param.shm_param
        last_token = req.get_last_gen_token()
        row = self.req_to_next_token_ids[req.req_idx]
        row[:1].fill_(last_token)
        # 首轮尚无草稿，-1 不会与合法 token 匹配。
        row[1:].fill_(-1)
        if self.req_to_next_token_ids_cpu is not None:
            cpu_row = self.req_to_next_token_ids_cpu[req.req_idx]
            cpu_row[0] = last_token
            cpu_row[1:].fill_(-1)
        if self.req_to_next_token_scores is not None:
            self.req_to_next_token_scores[req.req_idx].fill_(0.0)
            self.req_to_next_token_scores[req.req_idx][0:1].fill_(1.0)
        self.req_to_presence_penalty[req.req_idx].fill_(shm_param.presence_penalty)
        self.req_to_frequency_penalty[req.req_idx].fill_(shm_param.frequency_penalty)
        self.req_to_repetition_penalty[req.req_idx].fill_(shm_param.repetition_penalty)
        exponential_decay_length_penalty = shm_param.exponential_decay_length_penalty.to_tuple()
        self.req_to_exponential_decay_length_penalty[req.req_idx].fill_(exponential_decay_length_penalty[1])
        # 提前标记当前请求是否需要统计输出token的计数，因为这个统计可能会导致一些特定场景下后处理效率的下降
        # 所以提前标记不需要进行后处理统计的场景。
        req.need_out_token_id_statistics = not (
            shm_param.presence_penalty == 0.0
            and shm_param.frequency_penalty == 0.0
            and shm_param.repetition_penalty == 1.0
        )

        if self.penalty_counter_mode == "cpu_counter":
            if req.sampling_param.shm_param.input_penalty and req.need_out_token_id_statistics:
                req.out_token_id_count = collections.Counter(req.shm_req.get_prompt_ids())
            else:
                req.out_token_id_count = collections.defaultdict(int)
        else:
            self.req_to_out_token_id_counter[req.req_idx].fill_(0)
            if req.sampling_param.shm_param.input_penalty and req.need_out_token_id_statistics:
                from lightllm.common.basemodel.triton_kernel.gen_sampling_params import token_id_counter

                prompt_ids = g_pin_mem_manager.gen_from_list(
                    key="prompt_ids_for_penalty",
                    data=req.shm_req.get_prompt_ids_numpy(),
                    dtype=torch.int32,
                ).to(device=self.target_device, non_blocking=True)
                token_id_counter(
                    prompt_ids=prompt_ids, out_token_id_counter=self.req_to_out_token_id_counter[req.req_idx]
                )
                self.platform_backend.runtime.current_stream().synchronize()

        return

    def update_reqs_out_token_counter_gpu(
        self, b_req_idx: torch.Tensor, next_token_ids: torch.Tensor, mask: torch.Tensor = None
    ):
        if self.penalty_counter_mode not in ["gpu_counter", "pin_mem_counter"]:
            return

        from lightllm.common.basemodel.triton_kernel.gen_sampling_params import update_req_to_token_id_counter

        assert b_req_idx.device == next_token_ids.device, \
            f"b_req_idx.device ({b_req_idx.device}) != next_token_ids.device ({next_token_ids.device})"
        assert b_req_idx.shape[0] == next_token_ids.shape[0], \
            f"b_req_idx.shape[0] ({b_req_idx.shape[0]}) != next_token_ids.shape[0] ({next_token_ids.shape[0]})"

        update_req_to_token_id_counter(
            b_req_idx=b_req_idx,
            next_token_ids=next_token_ids,
            req_to_out_token_id_counter=self.req_to_out_token_id_counter,
            mask=mask,
        )
        return

    def update_reqs_token_counter(
        self, req_objs: List["InferReq"], next_token_ids: List[int], accept_mark: Optional[List[List[bool]]] = None
    ):
        if self.penalty_counter_mode != "cpu_counter":
            return

        for req_obj, next_token_id in zip(req_objs, next_token_ids):
            if req_obj.need_out_token_id_statistics and req_obj.cur_output_len > 0:
                req_obj.out_token_id_count[next_token_id] += 1
        return

    def gen_cpu_out_token_counter_sampling_params(self, req_objs: List["InferReq"]):
        assert self.penalty_counter_mode == "cpu_counter"

        p_token_ids: List[int] = []
        p_token_counts: List[int] = []
        p_cumsum_seq_len: List[int] = [
            0,
        ]
        cum_sum_len = 0
        for i, req_obj in enumerate(req_objs):
            id_to_count = req_obj.out_token_id_count
            p_token_ids.extend(list(id_to_count.keys()))
            p_token_counts.extend(list(id_to_count.values()))
            cum_sum_len += len(id_to_count)
            p_cumsum_seq_len.append(cum_sum_len)

        p_token_ids_tensor = g_pin_mem_manager.gen_from_list(key="p_token_ids", data=p_token_ids, dtype=torch.int32)
        p_token_counts_tensor = g_pin_mem_manager.gen_from_list(
            key="p_token_counts", data=p_token_counts, dtype=torch.int32
        )
        p_cumsum_seq_len_tensor = g_pin_mem_manager.gen_from_list(
            key="p_cumsum_seq_len", data=p_cumsum_seq_len, dtype=torch.int32
        )

        return (
            p_token_ids_tensor.to(device=self.target_device, non_blocking=True),
            p_token_counts_tensor.to(device=self.target_device, non_blocking=True),
            p_cumsum_seq_len_tensor.to(device=self.target_device, non_blocking=True),
        )


def _get_ssm_delta_shape(
    args: "StartArgs", cfg: LinearAttCacheConfig, corex_compact_gdn: bool
) -> Optional[tuple[int, ...]]:
    # 只有普通服务的固定步数 EAGLE 验证使用独立增量。
    if args.run_mode != "normal" or args.mtp_mode != "eagle_with_att" or args.mtp_dynamic_verify:
        return None
    if corex_compact_gdn:
        from lightllm.common.basemodel.triton_kernel.linear_att.mtp_fused_recurrent import corex_ssm_delta_shape

        return corex_ssm_delta_shape(args.mtp_step, cfg.conv_state_dtype, cfg.ssm_state_dtype, cfg.get_ssm_state_shape())
    if args.hardware_platform == "maca":
        from lightllm.common.basemodel.triton_kernel.linear_att.mtp_fused_recurrent import packed_ssm_delta_shape

        return packed_ssm_delta_shape(
            args.mtp_step + 1, cfg.ssm_state_dtype, cfg.num_linear_k_heads, cfg.get_ssm_state_shape()
        )
    return None


class ReqManagerForMamba(ReqManager):
    ssm_deltas = None

    @property
    def ssm_slots_per_req(self):
        return 1 if self.ssm_deltas is not None else self.mtp_step + 1

    def get_ssm_state_index(self, req_idx: Union[int, torch.Tensor]):
        """返回每个请求的首个完整状态槽位。"""
        return req_idx * self.ssm_slots_per_req

    @property
    def ssm_checkpoints(self) -> torch.Tensor:
        """按请求查看各层首槽，供前缀缓存和跨进程传输使用，共享原存储。"""
        return self.req_to_ssm_state.buffer[:, :: self.ssm_slots_per_req]

    def __init__(
        self,
        max_request_num,
        max_sequence_length,
        mem_manager,
        linear_config: LinearAttCacheConfig,
        *,
        corex_compact_gdn: bool = False,
    ):
        super().__init__(max_request_num, max_sequence_length, mem_manager)
        args = get_env_start_args()
        self.mtp_step = args.mtp_step
        # 因为在mtp的推理中，需要标记每个请求对应的mtp index状态(conv state 和 ssm state)，在mtp对应序列中
        # 的真实位置，所以需要需要一个标记来记录，不然算子无法找到真实的处理起点。
        self.req_to_mtp_state_index = (
            torch.zeros((max_request_num + 1,), dtype=torch.int32, device=self.target_device)
            if self.mtp_step > 0
            else None
        )
        # 突然想到， 在linear att 开启mtp的模式中，现在的prefill linear att 算子默认是从0的位置读取信息进行操作
        # 所以不能支持 prefill decode mixed 操作了，因为一个decode过的请求，重新用prefill 算子跑，会出现读错linear
        # 状态位置的问题。导致bug, 在这里加个断言，以后可以支持上 TODO
        if self.mtp_step > 0:
            assert args.enable_prefill_decode_mixed is False

        self.big_page_token_num = args.linear_att_page_block_num * args.linear_att_hash_page_size
        self.linear_config = linear_config
        self.prefix_histories = []
        self.kv_slot_states = collections.defaultdict(list)

        self.req_to_conv_state = LayerCache(
            size=(max_request_num + 1),
            dtype=self.linear_config.conv_state_dtype,
            shape=self.linear_config.get_mtp_conv_state_shape(mtp_step=self.mtp_step),
            layer_num=self.linear_config.linear_layer_num,
            device=self.target_device,
        )
        delta_shape = _get_ssm_delta_shape(args, linear_config, corex_compact_gdn)
        if delta_shape is not None:
            # CoreX 每行保存一个请求的全部候选，MetaX 每行保存一个候选。
            self._delta_slots_per_req = 1 if corex_compact_gdn else self.mtp_step
            self.ssm_deltas = LayerCache(
                size=(max_request_num + 1) * self._delta_slots_per_req,
                dtype=linear_config.ssm_state_dtype,
                shape=delta_shape,
                layer_num=linear_config.linear_layer_num,
                device=self.target_device,
            )
        self.req_to_ssm_state = LayerCache(
            size=(max_request_num + 1) * self.ssm_slots_per_req,
            dtype=self.linear_config.ssm_state_dtype,
            shape=self.linear_config.get_ssm_state_shape(),
            layer_num=self.linear_config.linear_layer_num,
            device=self.target_device,
        )
        return

    def init_linear_att_state(self, req: "InferReq"):
        conv_index = req.req_idx
        ssm_start = self.get_ssm_state_index(req.req_idx)
        self.req_to_conv_state.buffer[:, conv_index, ...].fill_(0)
        # 新请求清空所有物理槽位，包括分离存放的 MTP 更新量。
        self.req_to_ssm_state.buffer[:, ssm_start : ssm_start + self.ssm_slots_per_req, ...].fill_(0)
        if self.ssm_deltas is not None:
            start = req.req_idx * self._delta_slots_per_req
            self.ssm_deltas.buffer[:, start : start + self._delta_slots_per_req].zero_()
        if self.req_to_mtp_state_index is not None:
            self.req_to_mtp_state_index[req.req_idx] = 0
        return

    def get_mamba_cache(self, layer_idx_in_all: int):
        assert (
            0 <= layer_idx_in_all < self.linear_config.all_layer_num
        ), f"invalid transformer layer index {layer_idx_in_all}"
        layer_idx_in_linear = self.linear_config.get_linear_state_layer_index(layer_idx_in_all)
        conv_states = self.req_to_conv_state.buffer[layer_idx_in_linear]
        ssm_states = self.req_to_ssm_state.buffer[layer_idx_in_linear]
        deltas = self.ssm_deltas.buffer[layer_idx_in_linear] if self.ssm_deltas is not None else None
        return conv_states, ssm_states, deltas

    def copy_kv_slot_states(self, src: torch.Tensor, dst: torch.Tensor):
        for stride, states in self.kv_slot_states.items():
            src_rows = (src[::stride] // stride).to(self.target_device, dtype=torch.long, non_blocking=True)
            dst_rows = (dst[::stride] // stride).to(self.target_device, dtype=torch.long, non_blocking=True)
            for state in states:
                state.index_copy_(0, dst_rows, state.index_select(0, src_rows))

    def restore_linear_att_state(
        self, req: "InferReq", buffers: LinearAttCacheManager, buffer_idx: int, non_blocking: bool = False
    ):
        buffers.restore_histories(req.req_idx, buffer_idx)
        conv_state, ssm_state = buffers.get_state_cache(buffer_idx=buffer_idx)
        conv_dest = self.req_to_conv_state.buffer[:, req.req_idx]
        # 只覆盖已提交的卷积历史，保留 MTP 预留区域。
        _, rows, cols = conv_state.shape
        conv_dest[:, :rows, :cols].copy_(conv_state, non_blocking=non_blocking)
        self.ssm_checkpoints[:, req.req_idx].copy_(ssm_state, non_blocking=non_blocking)
        if self.req_to_mtp_state_index is not None:
            self.req_to_mtp_state_index[req.req_idx] = 0
