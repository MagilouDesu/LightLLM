import torch

from lightllm.utils.device_utils import is_corex
from lightllm.common.quantization.quantize_method import QuantizationMethod
from .triton_impl import FuseMoeTriton
from .marlin_impl import FuseMoeMarlin
from .deepgemm_impl import FuseMoeDeepGEMM
from .npu_impl import FuseMoeNPU
from .npu_w8a8_impl import FuseMoeNPUW8A8
from .musa_w4a8_impl import FuseMoeMusaW4A8


def select_fuse_moe_impl(quant_method: QuantizationMethod, enable_ep_moe: bool, *, dtype=None):
    method_name = quant_method.method_name
    if method_name == "w4a8-musa":
        if enable_ep_moe:
            raise NotImplementedError("w4a8-musa does not support expert parallelism yet")
        return FuseMoeMusaW4A8

    if method_name == "w8a8-ascend":
        if enable_ep_moe:
            raise NotImplementedError("Ascend W8A8 fused MoE does not support expert parallelism yet")
        return FuseMoeNPUW8A8

    if method_name == "none" and quant_method.target_device.type == "npu":
        if enable_ep_moe:
            raise NotImplementedError("Ascend native floating-point fused MoE does not support expert parallelism yet")
        return FuseMoeNPU

    if enable_ep_moe:
        return FuseMoeDeepGEMM

    if dtype == torch.bfloat16 and method_name in ("none", "w8a8-corex") and is_corex():
        from .corex_impl import FuseMoeCorex, FuseMoeCorexW8A8

        return FuseMoeCorexW8A8 if method_name == "w8a8-corex" else FuseMoeCorex

    if method_name == "awq_marlin":
        return FuseMoeMarlin
    return FuseMoeTriton
