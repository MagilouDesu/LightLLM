import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from lightllm.utils.device_utils import is_corex
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

try:
    import ixformer.distributed as ixfd

    _IXF_OK = True
except ImportError:
    ixfd = None
    _IXF_OK = False

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# MR-V100 上超过 256 KiB 后，环形归约的四个分区可能采用不同的 BF16 求和顺序。
_BF16_BLOCK_ELEMENTS = (256 * 1024) // 2


class IxformerAllReduce:
    # 仅为模型指定的二维隐藏状态打包，避免影响同一通信组内的其他张量。
    feature_shape = None

    def __init__(self, group: ProcessGroup, device) -> None:
        self.disabled = True
        if not _IXF_OK or not is_corex():
            return
        self.group = group
        self.device = device if isinstance(device, torch.device) else torch.device("cuda", device)
        self.world_size = dist.get_world_size(group=group)
        if self.world_size == 1:
            return
        try:
            # Fail fast at startup instead of on the first all_reduce. The
            # communicator is cached per group, so later calls reuse it.
            ixfd.init_comm_with_store(group)
        except Exception as e:
            logger.warning("IxformerAllReduce init failed: %s. Falling back to PyNccl.", e)
            return
        self.disabled = False
        logger.info("IxformerAllReduce enabled: world_size=%d, device=%s", self.world_size, self.device)

    def should_use(self, inp: torch.Tensor) -> bool:
        if self.disabled or not inp.is_cuda or not inp.is_contiguous():
            return False
        if inp.dtype not in _SUPPORTED_DTYPES:
            return False
        return inp.device == self.device

    def should_pack(self, inp: torch.Tensor, *, is_prefill: bool = False) -> bool:
        return (
            inp.shape[1:] == self.feature_shape
            and inp.dtype == torch.bfloat16
            and inp.numel() > (0 if is_prefill else _BF16_BLOCK_ELEMENTS)
        )

    def all_reduce_packed(self, packed: torch.Tensor) -> torch.Tensor:
        """归约并保留 [4, token 数, 隐藏维度 / 4] 布局，使相同特征始终落在同一分区。"""
        if packed.numel() <= _BF16_BLOCK_ELEMENTS:
            # 小批预填充也使用按特征分区的环形归约，避免跨过 256 KiB 后改变 BF16 求和顺序。
            ixfd.all_reduce(packed, group=self.group, async_op=True, algo=ixfd.AllReduceAlgo.Ring)
        else:
            ixfd.all_reduce(packed, group=self.group, async_op=True)
        return packed

    def reduce_hidden(self, inp: torch.Tensor, *, is_prefill: bool = False) -> torch.Tensor:
        if self.should_pack(inp, is_prefill=is_prefill):
            rows = inp.view(inp.shape[0], 4, -1)
            return self.all_reduce_packed(rows.transpose(0, 1).contiguous())
        ixfd.all_reduce(inp, group=self.group, async_op=True)
        return inp

    def all_reduce(self, inp: torch.Tensor) -> None:
        result = self.reduce_hidden(inp)
        if result is not inp:
            inp.view(inp.shape[0], 4, -1).copy_(result.transpose(0, 1))
