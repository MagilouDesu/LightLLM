import torch
import triton
import triton.language as tl
from frozendict import frozendict
from lightllm.common.basemodel.triton_kernel.norm.gated_rmsnorm import (
    _get_gated_rmsnorm_static_key,
    gated_rmsnorm_forward,
)
from lightllm.common.triton_utils.autotuner import AutotuneLevel, Autotuner
from lightllm.utils.device_utils import get_current_device_name
from lightllm.utils.envs_utils import get_triton_autotune_level


@triton.jit
def _to_symmetric_int8(x, absmax):
    # 直接计算量化乘数 127 / absmax，避免输出缩放因子的舍入误差影响乘数。
    value = x * tl.div_rn(127.0, absmax)
    # absmax 极小时，量化乘数可能溢出。转为 int8 前先将数值限制在 [-127, 127]，
    # 并将 NaN 置零，包括零乘以无穷大产生的 NaN。
    value = tl.where(value == value, tl.minimum(127.0, tl.maximum(-127.0, value)), 0.0)
    return tl.extra.cuda.libdevice.rint(value).to(tl.int8)


@triton.jit
def _quantize_row(input_ptr, quant_ptr, scale_ptr, gate_ptr, gate_stride, width: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    if gate_ptr is None and (width == 4352 or width == 8704):
        # TP2/4 下投影分开处理整块和短尾，每行共用一个缩放值，减少填充。
        prefix: tl.constexpr = BLOCK // 2
        i = row * width + tl.arange(0, prefix)
        j = row * width + prefix + tl.arange(0, width - prefix)
        x0 = tl.load(input_ptr + i).to(tl.float32)
        x1 = tl.load(input_ptr + j).to(tl.float32)
        peak = tl.maximum(0.0, tl.maximum(tl.max(tl.abs(x0), 0), tl.max(tl.abs(x1), 0)))
        tl.store(quant_ptr + i, _to_symmetric_int8(x0, peak))
        tl.store(quant_ptr + j, _to_symmetric_int8(x1, peak))
        tl.store(scale_ptr + row, tl.div_rn(peak, 127.0))
        return
    col = tl.arange(0, BLOCK)
    offset = row * width + col
    x = tl.load(input_ptr + offset, mask=col < width, other=0)
    if gate_ptr is not None:
        gate = tl.load(gate_ptr + row * gate_stride + col, mask=col < width, other=0)
        # 与 sigmoid_mul_ 一致，sigmoid 和乘积分别舍入后再量化。
        x = (x * tl.sigmoid(gate.to(tl.float32)).to(gate.dtype)).to(x.dtype)
    x = x.to(tl.float32)
    absmax = tl.max(tl.abs(x), axis=0)
    tl.store(quant_ptr + offset, _to_symmetric_int8(x, absmax), mask=col < width)
    tl.store(scale_ptr + row, tl.div_rn(absmax, 127.0))


@triton.jit
def _quantize_gated_rmsnorm(
    x_ptr, gate_ptr, weight_ptr, quant_ptr, scale_ptr, gate_stride, eps, HEADS: tl.constexpr, BLOCK_HEADS: tl.constexpr
):
    row = tl.program_id(0)
    head = tl.arange(0, BLOCK_HEADS)
    col = tl.arange(0, 128)
    offset = head[:, None] * 128 + col[None, :]
    valid = head[:, None] < HEADS
    x = tl.load(x_ptr + row * HEADS * 128 + offset, valid, other=0).to(tl.float32)
    gate = tl.load(gate_ptr + row * gate_stride + offset, valid, other=0).to(tl.float32)
    weight = tl.load(weight_ptr + col).to(tl.float32)
    inv_rms = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) / 128 + eps)
    y = (x * inv_rms[:, None]) * weight[None, :] * (gate * tl.sigmoid(gate))
    # 常规投影接收 BF16 激活值，因此先舍入到 BF16，再计算绝对值的最大值。
    y = y.to(tl.bfloat16).to(tl.float32)
    absmax = tl.max(tl.max(tl.where(valid, tl.abs(y), 0.0), axis=1), axis=0)
    tl.store(quant_ptr + row * HEADS * 128 + offset, _to_symmetric_int8(y, absmax), valid)
    tl.store(scale_ptr + row, tl.div_rn(absmax, 127.0))


def can_fuse_gated_rmsnorm(x, gate, weight):
    if get_current_device_name() != "MetaX_C500":
        return gate.shape[0] == 128
    if Autotuner.is_autotune_warmup() or get_triton_autotune_level() == AutotuneLevel.CLOSE_AUTOTUNE:
        return False

    # 首次调用由普通 RMSNorm 选择布局。
    static_key = frozendict(_get_gated_rmsnorm_static_key(x, weight, None))
    config = gated_rmsnorm_forward.fast_match_configs.get(static_key, {}).get(str(x.shape[0]))
    # 该布局与融合算子的 FP32 归约顺序一致。
    return config is not None and config["BLOCK_N"] == 256 and config["num_warps"] == 1


def quantize_gated_rmsnorm(x, gate, weight, eps):
    rows, heads, head_dim = gate.shape
    quantized = torch.empty((rows, heads * head_dim), dtype=torch.int8, device=x.device)
    scales = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    # 24 头用 8 warps 时会出现个别量化取整差异。
    num_warps = 16 if heads == 24 else 8
    _quantize_gated_rmsnorm[(rows,)](
        x, gate, weight, quantized, scales, gate.stride(0), eps, heads, triton.next_power_of_2(heads), num_warps=num_warps
    )
    return quantized, scales


def quantize_decode_rows(x, gate=None):
    rows, width = x.shape
    quantized = torch.empty_like(x, dtype=torch.int8)
    scales = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    _quantize_row[(rows,)](
        x, quantized, scales, gate, gate.stride(0) if gate is not None else 0,
        width, triton.next_power_of_2(width), num_warps=4 if width == 1536 else 8,
    )
    return quantized, scales
