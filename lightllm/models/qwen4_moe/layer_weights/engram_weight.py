from itertools import count
from math import isqrt

import torch

from lightllm.common.basemodel.layer_weights.meta_weights.base_weight import BaseWeightTpl
from lightllm.distributed import all_reduce
from lightllm.utils.device_utils import is_corex
from lightllm.utils.envs_utils import enable_env_vars
from ..triton_kernel.ple import lookup_ple_rows


def prime_bucket_counts(minimum: int):
    for size in count(max(minimum, 2)):
        if all(size % divisor for divisor in range(2, isqrt(size) + 1)):
            yield size


class Qwen4EngramWeight(BaseWeightTpl):
    """按 TP 进程切分 n-gram 表，默认存放在主机内存中。"""

    def __init__(self, weight_names, table_rows, dim, output_dtype):
        super().__init__(data_type=output_dtype)
        self.start = table_rows * self.tp_rank_ // self.tp_world_size_
        self.end = table_rows * (self.tp_rank_ + 1) // self.tp_world_size_
        self.dim = dim
        self._create_weight()
        self.device_lookup = self.weight.is_cuda and is_corex()
        assert table_rows % len(weight_names) == 0
        part = table_rows // len(weight_names)
        self.parts = {
            name: i * part for i, name in enumerate(weight_names) if i * part < self.end and (i + 1) * part > self.start
        }
        self.loaded = set()

    def _create_weight(self):
        device = self.target_device if enable_env_vars("LIGHTLLM_QWEN4_DEVICE_NGRAM") else "cpu"
        self.weight = torch.empty(self.end - self.start, self.dim, dtype=self.data_type_, device=device)

    def load_hf_weights(self, weights):
        for name, offset in self.parts.items():
            if name in weights:
                source = weights[name]
                lo = max(offset, self.start)
                hi = min(offset + source.shape[0], self.end)
                self.weight[lo - self.start : hi - self.start].copy_(source[lo - offset : hi - offset])
                self.loaded.add(name)

    def verify_load(self):
        return self.loaded == self.parts.keys()

    def lookup(self, rows, group):
        if self.device_lookup:
            data = lookup_ple_rows(rows, self.weight, self.start)
        else:
            ids = rows.to(device=self.weight.device, dtype=torch.long) - self.start
            valid = (ids >= 0) & (ids < self.weight.shape[0])
            data = torch.index_select(self.weight, 0, ids.masked_fill(~valid, 0).flatten())
            data.masked_fill_(~valid.reshape(-1, 1), 0)
            data = data.view(rows.shape[0], -1).to(device=rows.device)
        if self.tp_world_size_ > 1:
            all_reduce(data, group=group)
        return data
