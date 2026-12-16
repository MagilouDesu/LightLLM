from typing import Optional, Sequence, Tuple

import torch

from lightllm.platform.base.sampling import register_sampling_op
from lightllm.server.router.model_infer.mode_backend.generic_post_process import top_p_top_k_sample_maca


@register_sampling_op("maca", sampling_backend="maca_triton")
def top_p_top_k_sample(
    *,
    probs: torch.Tensor,
    top_ps: torch.Tensor,
    top_ks: torch.Tensor,
    generators: Sequence[Optional[torch.Generator]] | None = None,
    max_top_k: int | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return top_p_top_k_sample_maca(
        probs=probs, top_ps=top_ps, top_ks=top_ks, generators=generators, max_top_k=max_top_k
    )
