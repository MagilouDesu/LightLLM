"""对 CoreX W8A8 投影的 BF16 激活值逐行量化。"""

import triton
import triton.language as tl


@triton.jit
def round_bf16(x):
    # CoreX 编译器可能合并 BF16 类型转换和随后的 FP32 运算。
    # 此处保留写入 BF16 时的舍入行为，取最近值，正好居中时取偶数。
    bits = x.to(tl.uint32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def quantize_bf16_row(values):
    # 与 ixFormer 的 dynamic_scaled_int8_quant 保持一致。仅在计算乘数时使用 epsilon，
    # 乘数和乘积都舍入为 BF16。
    x = values.to(tl.float32)
    peak = tl.max(tl.abs(x), axis=0)
    multiplier = (127.0 / (peak + 1e-6)).to(tl.bfloat16)
    rounded = round_bf16(x * multiplier.to(tl.float32))
    clipped = tl.minimum(127.0, tl.maximum(-127.0, rounded))
    return tl.extra.cuda.libdevice.rint(clipped).to(tl.int8), peak * (1.0 / 127.0)
