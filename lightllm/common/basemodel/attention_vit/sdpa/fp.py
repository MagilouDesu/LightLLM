from typing import Optional, Union

import torch
import torch.nn.functional as F
from lightllm.common.basemodel.attention_vit.base_att import BaseVitAttBackend
from lightllm.utils.device_utils import is_corex


class SdpaVitAttBackend(BaseVitAttBackend):
    @staticmethod
    def head_padding(dim: int) -> Optional[int]:
        """CoreX BF16 视觉头的补零宽度。0 表示仅融合旋转，None 表示沿用普通路径。"""
        if 32 < dim <= 256:
            return 0 if dim % 32 == 0 else -dim % 64
        return None

    @staticmethod
    def _vit_att_fwd(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        o: torch.Tensor,
        cu_seqlens: Union[torch.Tensor, list[int]],
        max_seqlen: int,
    ) -> torch.Tensor:
        if is_corex():
            padding = SdpaVitAttBackend.head_padding(q.size(-1)) if q.dtype == torch.bfloat16 else 0
            if padding:
                q, k, v = (F.pad(t, (0, padding)) for t in (q, k, v))
            return SdpaVitAttBackend.forward_prepared(q, k, v, o, cu_seqlens, max_seqlen)

        assert q.ndim == k.ndim == v.ndim == o.ndim == 3
        assert cu_seqlens is not None and cu_seqlens.ndim == 1
        cu_seqlens = cu_seqlens.detach().to("cpu")
        B = cu_seqlens.numel() - 1

        with torch.no_grad():
            for b in range(B):
                s = int(cu_seqlens[b])
                e = int(cu_seqlens[b + 1])
                L = e - s
                if L <= 0:
                    continue
                if max_seqlen:
                    assert L <= max_seqlen

                # [L, H, D] -> [1, H, L, D]
                q_ = q[s:e].permute(1, 0, 2).unsqueeze(0)
                k_ = k[s:e].permute(1, 0, 2).unsqueeze(0)
                v_ = v[s:e].permute(1, 0, 2).unsqueeze(0)

                out = F.scaled_dot_product_attention(
                    q_,
                    k_,
                    v_,
                    attn_mask=None,
                    dropout_p=0.0,
                    is_causal=False,
                )
                # [1, H, L, D] -> [L, H, D]
                o[s:e].copy_(out.squeeze(0).permute(1, 0, 2))

        return o

    @staticmethod
    def forward_prepared(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        o: torch.Tensor,
        cu_seqlens: Union[torch.Tensor, list[int]],
        max_seqlen: int,
    ) -> torch.Tensor:
        assert q.ndim == k.ndim == v.ndim == o.ndim == 3
        # Qwen3/4 在进入视觉层循环前已生成边界，其他模型仍传入张量。
        if isinstance(cu_seqlens, torch.Tensor):
            assert cu_seqlens.ndim == 1
            cu_seqlens = cu_seqlens.tolist()
        # 输出缓冲区保留原维度，两种预处理共用相同的缩放和裁剪逻辑。
        out_dim = o.size(-1)
        padding = v.size(-1) - out_dim
        scale = (q.size(-1) - padding) ** -0.5 if padding else None
        with torch.no_grad():
            for s, e in zip(cu_seqlens, cu_seqlens[1:]):
                if e <= s:
                    continue
                assert not max_seqlen or e - s <= max_seqlen

                # [L, H, D] -> [1, H, L, D]
                out = F.scaled_dot_product_attention(
                    q[s:e].transpose(0, 1).unsqueeze(0),
                    k[s:e].transpose(0, 1).unsqueeze(0),
                    v[s:e].transpose(0, 1).unsqueeze(0),
                    scale=scale,
                )
                # [1, H, L, D] -> [L, H, D]
                o[s:e].copy_(out[0, ..., :out_dim].transpose(0, 1))

        return o
