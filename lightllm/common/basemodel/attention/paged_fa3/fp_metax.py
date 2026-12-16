import dataclasses
import torch
import triton
import triton.language as tl

from lightllm.common.basemodel.attention.base_att import AttControl
from lightllm.platform.base.attention import register_att_backend
from lightllm.utils.envs_utils import get_page_size
from .fp import PagedFa3AttBackend, PagedFa3PrefillAttState, PagedFa3DecodeAttState


def get_maca_flash_attn():
    # 注册后端时跳过导入，仅在初始化 MetaX 后端时加载。
    try:
        import flash_attn
        import flash_attn_2_cuda
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            f"Failed to load MetaX FlashAttention ({exc}). Install the MetaX build of flash_attn "
            "that matches your MACA and PyTorch versions. It includes the flash_attn_2_cuda extension."
        ) from exc

    for name in ("flash_attn_varlen_func", "flash_attn_with_kvcache"):
        if not callable(getattr(flash_attn, name, None)):
            raise RuntimeError(f"MetaX FlashAttention requires flash_attn.{name}.")
    return flash_attn, flash_attn_2_cuda


@register_att_backend(name="paged_fa3", category="standard", platforms=("maca",), validate_name="fa3")
class PagedFa3MetaXAttBackend(PagedFa3AttBackend):

    def __init__(self, model, page_size=None):
        page_size = page_size or get_page_size()

        if page_size % 16 != 0:
            raise ValueError(
                "MetaX FlashAttention requires PAGE_SIZE to be a multiple "
                f"of 16, but got PAGE_SIZE={page_size}"
            )
        self.flash_attn, self.flash_attn_cuda = get_maca_flash_attn()
        super().__init__(model=model, page_size=page_size)

    def create_att_prefill_state(self, infer_state):
        return PagedFa3MetaXPrefillAttState(backend=self, infer_state=infer_state)

    def create_att_decode_state(self, infer_state):
        return PagedFa3MetaXDecodeAttState(backend=self, infer_state=infer_state)


@dataclasses.dataclass
class PagedFa3MetaXPrefillAttState(PagedFa3PrefillAttState):

    def _normal_prefill_att(self, q, k, v, att_control: AttControl, alloc_func=torch.empty):
        if att_control.use_att_sink and att_control.sink_weight is not None:
            raise NotImplementedError(
                "MetaX FlashAttention does not support attention sinks"
            )

        if att_control.use_sliding_window:
            window_size = att_control.sliding_window
        else:
            window_size = (-1, -1)

        sm_scale = 1.0 / (q.shape[-1] ** 0.5)
        return self.backend.flash_attn.flash_attn_varlen_func(
            q=q,
            k=k.view(-1, self.backend.page_size, k.shape[1], k.shape[2]),
            v=v.view(-1, self.backend.page_size, v.shape[1], v.shape[2]),
            block_table=self.page_table,
            cu_seqlens_q=self.cu_seqlens_q,
            cu_seqlens_k=self.cu_seqlens_k,
            max_seqlen_q=self.infer_state.max_q_seq_len,
            max_seqlen_k=self.infer_state.max_kv_seq_len,
            softmax_scale=sm_scale,
            causal=True,
            window_size=window_size,
            softcap=0.0,
        )


@dataclasses.dataclass
class PagedFa3MetaXDecodeAttState(PagedFa3DecodeAttState):

    supports_noncausal_block = True

    def _normal_decode_att(self, q, k, v, att_control: AttControl, alloc_func=torch.empty):
        if not self.causal and q.shape[0] != self.infer_state.batch_size:
            raise ValueError("Unexpected GPU decode query shape for noncausal block")
        if att_control.use_att_sink and att_control.sink_weight is not None:
            raise NotImplementedError(
                "MetaX FlashAttention does not support attention sinks"
            )

        if att_control.use_sliding_window:
            window_size = att_control.sliding_window
        else:
            window_size = (-1, -1)

        if not self.causal:
            return self._block_decode_att(q, k, v, window_size, alloc_func)

        sm_scale = 1.0 / (q.shape[-1] ** 0.5)
        if self.has_partial_block:
            return self.backend.flash_attn.flash_attn_varlen_func(
                q=q,
                k=k.view(-1, self.backend.page_size, k.shape[1], k.shape[2]),
                v=v.view(-1, self.backend.page_size, v.shape[1], v.shape[2]),
                block_table=self.page_table,
                cu_seqlens_q=self.cu_seqlens_q,
                cu_seqlens_k=self.cu_seqlens_k,
                max_seqlen_q=self.decode_max_q_seq_len,
                max_seqlen_k=self.infer_state.max_kv_seq_len,
                softmax_scale=sm_scale,
                causal=self.causal,
                window_size=window_size,
                softcap=0.0,
            )

        att_batch_size = self.page_table.shape[0]
        expected_tokens = att_batch_size * self.decode_max_q_seq_len
        if q.shape[0] != expected_tokens:
            raise ValueError(
                "Unexpected MetaX decode query shape: "
                f"q tokens={q.shape[0]}, batch={att_batch_size}, "
                f"q_len={self.decode_max_q_seq_len}"
            )
        q_bshd = q.view(
            att_batch_size, self.decode_max_q_seq_len, q.shape[1], q.shape[2]
        )
        k_cache = k.view(-1, self.backend.page_size, k.shape[1], k.shape[2])
        v_cache = v.view(-1, self.backend.page_size, v.shape[1], v.shape[2])
        output = self._maca_kvcache_decode(
            q_bshd, k_cache, v_cache, sm_scale, window_size, alloc_func
        )
        return output.view_as(q)

    def _block_decode_att(self, q, k, v, window_size, alloc_func):
        req_to_token = self.backend.model.req_manager.req_to_token_indexs
        # 每块只收集一次 KV，供块内查询共用。按上限分配，由 GPU 累积长度界定有效范围，避免捕图时回读。
        shape = (self.b_block_req_idx.shape[0] * self.block_max_kv_len, k.shape[1], k.shape[2])
        packed_k = alloc_func(shape, dtype=k.dtype, device=k.device)
        packed_v = alloc_func(shape, dtype=v.dtype, device=v.device)
        _gather_block_kv_kernel[
            (triton.cdiv(self.block_max_kv_len * k.shape[1] * k.shape[2], 256), self.b_block_req_idx.shape[0])
        ](
            k, v, packed_k, packed_v, req_to_token, self.b_block_req_idx,
            self.b_att_seq_len, self.cu_seqlens_k,
            req_to_token.stride(0), k.stride(0), v.stride(0),
            k.stride(1), v.stride(1), k.stride(2), v.stride(2),
            k.shape[1], k.shape[2], 256,
        )
        return self.backend.flash_attn.flash_attn_varlen_func(
            q=q, k=packed_k, v=packed_v,
            cu_seqlens_q=self.cu_seqlens_q, cu_seqlens_k=self.cu_seqlens_k,
            max_seqlen_q=self.decode_max_q_seq_len, max_seqlen_k=self.block_max_kv_len,
            softmax_scale=q.shape[-1] ** -0.5, causal=False,
            window_size=window_size, softcap=0.0,
        )

    def _maca_kvcache_decode(self, q_bshd, k_cache, v_cache, sm_scale, window_size, alloc_func):
        q_len = q_bshd.shape[1]
        group = q_bshd.shape[2] // k_cache.shape[2]
        if q_len > 1 and group > q_len:
            if window_size == (-1, -1):
                return maca_grouped_causal_kvcache(
                    q_bshd,
                    k_cache,
                    v_cache,
                    self.page_table,
                    self.b_att_seq_len,
                    sm_scale,
                    flash_attn_cuda=self.backend.flash_attn_cuda,
                )
            out = alloc_func(q_bshd.shape, dtype=q_bshd.dtype, device=q_bshd.device)
            for i in range(q_len):
                seqlens_i = (self.b_att_seq_len - (q_len - 1 - i)).clamp_min(0)
                out[:, i : i + 1] = self.backend.flash_attn.flash_attn_with_kvcache(
                    q=q_bshd[:, i : i + 1],
                    k_cache=k_cache,
                    v_cache=v_cache,
                    block_table=self.page_table,
                    cache_seqlens=seqlens_i,
                    softmax_scale=sm_scale,
                    causal=self.causal,
                    window_size=window_size,
                    softcap=0.0,
                )
            return out
        return self.backend.flash_attn.flash_attn_with_kvcache(
            q=q_bshd,
            k_cache=k_cache,
            v_cache=v_cache,
            block_table=self.page_table,
            cache_seqlens=self.b_att_seq_len,
            softmax_scale=sm_scale,
            causal=self.causal,
            window_size=window_size,
            softcap=0.0,
            num_splits=_maca_decode_num_splits(q_bshd.shape[0]),
        )


@triton.jit
def _gather_block_kv_kernel(
    K, V, OUT_K, OUT_V, REQ_TO_TOKEN, REQ_IDS, SEQ_LENS, CU_K,
    REQ_STRIDE: tl.constexpr, K_STRIDE: tl.constexpr, V_STRIDE: tl.constexpr,
    K_HEAD_STRIDE: tl.constexpr, V_HEAD_STRIDE: tl.constexpr,
    K_DIM_STRIDE: tl.constexpr, V_DIM_STRIDE: tl.constexpr,
    HEADS: tl.constexpr, DIM: tl.constexpr, BLOCK: tl.constexpr,
):
    batch = tl.program_id(1)
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    token = offsets // (HEADS * DIM)
    feature = offsets % (HEADS * DIM)
    seq_len = tl.load(SEQ_LENS + batch)
    req = tl.load(REQ_IDS + batch)
    start = tl.load(CU_K + batch)
    valid = token < seq_len
    slot = tl.load(REQ_TO_TOKEN + req * REQ_STRIDE + token, mask=valid, other=0)
    kval = tl.load(K + slot * K_STRIDE + feature // DIM * K_HEAD_STRIDE
                   + feature % DIM * K_DIM_STRIDE, mask=valid, other=0)
    vval = tl.load(V + slot * V_STRIDE + feature // DIM * V_HEAD_STRIDE
                   + feature % DIM * V_DIM_STRIDE, mask=valid, other=0)
    output_offset = (start + token) * HEADS * DIM + feature
    tl.store(OUT_K + output_offset, kval, mask=valid)
    tl.store(OUT_V + output_offset, vval, mask=valid)


@triton.jit(do_not_specialize=["softmax_scale"])
def _causal_tail_merge_kernel(
    Q,
    Kcache,
    Vcache,
    Out1,
    Lse1,
    Out,
    BlockTable,
    SeqLens,
    stride_qb,
    stride_qh,
    stride_qd,
    stride_kb,
    stride_kp,
    stride_kh,
    stride_kd,
    stride_vb,
    stride_vp,
    stride_vh,
    stride_vd,
    stride_o1b,
    stride_o1h,
    stride_o1d,
    stride_lb,
    stride_lh,
    stride_ob,
    stride_oh,
    stride_od,
    stride_tb,
    stride_tp,
    n_q,
    group,
    page_size,
    softmax_scale,
    DIM: tl.constexpr,
    N_TAIL: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    batch = tl.program_id(0)
    head = tl.program_id(1)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < DIM
    q = tl.load(Q + batch * stride_qb + head * stride_qh + offs * stride_qd, mask=mask, other=0.0).to(tl.float32)
    seqlen = tl.load(SeqLens + batch)
    query_i = (head // group) % (N_TAIL + 1)
    kv_head = head // (group * (N_TAIL + 1))

    neg = float("-inf")
    max_score = neg
    exp_sum = 0.0
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    for t in range(N_TAIL):
        pos = seqlen - N_TAIL + t
        keep = (pos >= 0) & (t < query_i)
        pos_c = tl.maximum(pos, 0)
        page = pos_c // page_size
        offset = pos_c % page_size
        block = tl.load(BlockTable + batch * stride_tb + page * stride_tp)
        k = tl.load(
            Kcache + block * stride_kb + offset * stride_kp + kv_head * stride_kh + offs * stride_kd,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        v = tl.load(
            Vcache + block * stride_vb + offset * stride_vp + kv_head * stride_vh + offs * stride_vd,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        score = tl.sum(q * k, axis=0) * softmax_scale
        new_max = tl.where(keep, tl.maximum(max_score, score), max_score)
        alpha = tl.where(keep, tl.exp(max_score - new_max), 1.0)
        prob = tl.where(keep, tl.exp(score - new_max), 0.0)
        acc = acc * alpha + prob * v
        exp_sum = exp_sum * alpha + prob
        max_score = new_max

    has_tail = exp_sum > 0
    out2 = acc / tl.where(has_tail, exp_sum, 1.0)
    lse2 = tl.where(has_tail, max_score + tl.log(tl.where(has_tail, exp_sum, 1.0)), neg)

    has_prefix = seqlen > N_TAIL
    lse1 = tl.where(has_prefix, tl.load(Lse1 + batch * stride_lb + head * stride_lh), neg)
    out1 = tl.load(
        Out1 + batch * stride_o1b + head * stride_o1h + offs * stride_o1d,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    out1 = tl.where(has_prefix, out1, 0.0)

    has_any = has_prefix | has_tail
    peak = tl.maximum(tl.where(has_prefix, lse1, neg), lse2)
    peak = tl.where(has_any, peak, 0.0)
    lse = peak + tl.log(tl.exp(tl.where(has_prefix, lse1, neg) - peak) + tl.exp(lse2 - peak))
    merged = tl.where(has_prefix, tl.exp(lse1 - lse), 0.0) * out1 + tl.where(has_tail, tl.exp(lse2 - lse), 0.0) * out2
    output_head = query_i * n_q + kv_head * group + head % group
    tl.store(
        Out + batch * stride_ob + output_head * stride_oh + offs * stride_od,
        merged.to(Out.dtype.element_ty),
        mask=mask,
    )


def _merge_causal_tail(q_flat, k_cache, v_cache, out1, lse1, block_table, cache_seqlens, softmax_scale, n_q, n_tail):
    batch, q_heads, dim = q_flat.shape
    lse = lse1.float()
    if lse.shape[-1] == 1:
        lse = lse.squeeze(-1)
    else:
        lse = torch.logsumexp(lse, dim=-1)
    lse = lse.contiguous()
    out = torch.empty_like(q_flat)
    block_d = 1 << (dim - 1).bit_length()
    _causal_tail_merge_kernel[(batch, q_heads)](
        q_flat,
        k_cache,
        v_cache,
        out1,
        lse,
        out,
        block_table,
        cache_seqlens,
        q_flat.stride(0),
        q_flat.stride(1),
        q_flat.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        k_cache.stride(3),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        v_cache.stride(3),
        out1.stride(0),
        out1.stride(1),
        out1.stride(2),
        lse.stride(0),
        lse.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        block_table.stride(0),
        block_table.stride(1),
        n_q,
        n_q // k_cache.shape[2],
        k_cache.shape[1],
        softmax_scale,
        DIM=dim,
        N_TAIL=n_tail,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out


def _maca_decode_num_splits(batch):
    return 16 if batch >= 64 else 0


def maca_grouped_causal_kvcache(
    q_bshd, k_cache, v_cache, block_table, cache_seqlens, softmax_scale, *, flash_attn_cuda=None
):
    if flash_attn_cuda is None:
        _, flash_attn_cuda = get_maca_flash_attn()
    batch, q_len, n_q, dim = q_bshd.shape
    n_kv = k_cache.shape[2]
    # 将查询从 [查询, KV 头, 分组] 重排为 [KV 头, 查询, 分组]。
    grouped_q = q_bshd.reshape(batch, q_len, n_kv, n_q // n_kv, dim).transpose(1, 2)
    qq = grouped_q.reshape(batch, 1, q_len * n_q, dim)
    prefix = (cache_seqlens - (q_len - 1)).clamp_min(0)
    out1, lse1 = flash_attn_cuda.fwd_kvcache(
        qq,
        k_cache,
        v_cache,
        None,
        None,
        prefix,
        None,
        None,
        None,
        None,
        block_table,
        None,
        None,
        softmax_scale,
        False,
        -1,
        -1,
        0.0,
        True,
        _maca_decode_num_splits(batch),
    )
    merged = _merge_causal_tail(
        qq[:, 0],
        k_cache,
        v_cache,
        out1[:, 0],
        lse1,
        block_table,
        cache_seqlens,
        softmax_scale,
        n_q,
        q_len - 1,
    )
    return merged.view(batch, q_len, n_q, dim)
