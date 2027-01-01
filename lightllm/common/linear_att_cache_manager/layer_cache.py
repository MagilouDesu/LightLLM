from typing import Tuple
import torch
import numpy as np
from lightllm.utils.log_utils import init_logger
from lightllm.utils.device_utils import is_corex
from lightllm.utils.cuda_host_memory import register_cpu_tensor_storage

logger = init_logger(__name__)


class LayerCache:
    def __init__(
        self,
        size: int,
        dtype: torch.dtype,
        shape: Tuple[int, ...],
        layer_num: int,
        device: torch.device,
        size_first: bool = False,
    ):
        self.size_first = size_first
        self.size = size
        self.dtype = dtype
        self.shape = shape
        self.layer_num = layer_num
        self.device = device

        buffer_shape = (size, layer_num, *shape) if size_first else (layer_num, size, *shape)
        is_cpu = torch.device(device).type == "cpu"
        if is_cpu and is_corex():
            # 先按实际大小分配再原地锁页，避免 CoreX 锁页分配器向上取整到 2 的幂。
            self.buffer = torch.zeros(buffer_shape, dtype=dtype, device=device, pin_memory=False)
            register_cpu_tensor_storage(self.buffer)
        else:
            self.buffer = torch.zeros(buffer_shape, dtype=dtype, device=device, pin_memory=is_cpu)

    def get_cell_size(self):
        return np.prod(self.shape) * self.layer_num * torch._utils._element_size(self.dtype)
