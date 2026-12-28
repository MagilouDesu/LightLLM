"""固定布局与动态布局共同使用的 MTP Triton 算子。"""

from typing import Optional

import triton
import triton.language as tl
import torch

from lightllm.utils.envs_utils import get_diverse_max_batch_shared_group_size


@triton.jit
def _fwd_kernel_build_mtp_shared_group_markers(
    b_req_idx,
    b_mark_mtp_shared_group,
    hold_req_id,
    MAX_GROUP_SIZE: tl.constexpr,
    SCAN_BLOCK_SIZE: tl.constexpr,
):
    current_row = tl.program_id(axis=0)
    current_req_idx = tl.load(b_req_idx + current_row)

    # HOLD rows never participate in request grouping. Each one directly forms
    # an independent one-row group, even when multiple HOLD rows are adjacent.
    has_next_row = current_row + 1 < tl.num_programs(0)
    next_req_idx = tl.load(
        b_req_idx + current_row + 1,
        mask=has_next_row,
        other=-1,
    )
    is_hold_row = current_req_idx == hold_req_id
    if is_hold_row:
        tl.store(b_mark_mtp_shared_group + current_row, 1)
        return

    # A normal request only needs work on the final row of its consecutive run.
    is_request_run_end = (~has_next_row) | (next_req_idx != current_req_idx)
    if not is_request_run_end:
        return

    # ModelInput keeps all MTP rows of one real request together and emits each
    # request only once. Count the rows matching the current request, then use
    # that count to recover the request's first row.
    backward_offsets = tl.arange(0, SCAN_BLOCK_SIZE)
    scanned_rows = current_row - backward_offsets
    valid_scanned_rows = scanned_rows >= 0
    scanned_req_idx = tl.load(
        b_req_idx + scanned_rows,
        mask=valid_scanned_rows,
        other=-1,
    )
    belongs_to_current_request = valid_scanned_rows & (scanned_req_idx == current_req_idx)
    request_row_count = tl.sum(belongs_to_current_request, axis=0)
    request_start_row = current_row - request_row_count + 1

    # Split the request run from left to right into groups of MAX_GROUP_SIZE.
    # Each loop iteration finds one group's final row and writes its size.
    for group_start_offset in tl.range(0, request_row_count, MAX_GROUP_SIZE):
        group_size = tl.minimum(MAX_GROUP_SIZE, request_row_count - group_start_offset)
        group_end_row = request_start_row + group_start_offset + group_size - 1
        tl.store(b_mark_mtp_shared_group + group_end_row, group_size)


def build_mtp_shared_group_markers(b_req_idx: torch.Tensor, hold_req_id: int) -> torch.Tensor:
    """Build MTP group markers from consecutive request indexes on GPU.

    Only the final row of each group stores its size. Long request runs are
    split by ``max_batch_shared_group_size``. Every ``hold_req_id`` row forms
    an independent one-row group. For example, with limit 3 and ``H`` denoting
    ``hold_req_id``::

        b_req_idx:               [7, 7, 7, 7, 11, 11, H, H]
        b_mark_mtp_shared_group: [0, 0, 3, 1,  0,  2,  1,  1]
    """

    # assert b_req_idx.is_cuda
    batch_size = b_req_idx.shape[0]
    if batch_size == 0:
        return torch.empty((0,), dtype=torch.int32, device=b_req_idx.device)

    max_group_size = int(get_diverse_max_batch_shared_group_size())
    assert max_group_size > 0
    b_mark_mtp_shared_group = torch.zeros((batch_size,), dtype=torch.int32, device=b_req_idx.device)
    _fwd_kernel_build_mtp_shared_group_markers[(batch_size,)](
        b_req_idx=b_req_idx,
        b_mark_mtp_shared_group=b_mark_mtp_shared_group,
        hold_req_id=hold_req_id,
        MAX_GROUP_SIZE=max_group_size,
        SCAN_BLOCK_SIZE=max(32, triton.next_power_of_2(batch_size)),
        num_warps=8,
        num_stages=1,
    )
    return b_mark_mtp_shared_group


@triton.jit(do_not_specialize=["verify_batch_size"])
def _fwd_kernel_mtp_verify(
    req_to_next_token_ids,
    stride_req,
    new_next_token_ids,
    mtp_accept_len,
    b_req_mtp_start_loc,
    b_req_idx,
    accepted_index,
    b_mtp_index,
    req_to_mtp_state_index,
    verify_batch_size,
    STRIDE_TOKEN: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    cur_index = tl.program_id(0)
    req_nums = tl.num_programs(axis=0)

    req_start_loc = tl.load(b_req_mtp_start_loc + cur_index)
    req_start_end = tl.load(
        b_req_mtp_start_loc + cur_index + 1,
        mask=cur_index + 1 < req_nums,
        other=verify_batch_size,
    )
    req_mtp_num = req_start_end - req_start_loc
    cur_req_idx = tl.load(b_req_idx + req_start_loc)

    offset = tl.arange(0, BLOCK_SIZE)
    req_offset = req_start_loc + offset

    cur_next_token_id = tl.load(
        req_to_next_token_ids + cur_req_idx * stride_req + (offset + 1) * STRIDE_TOKEN,
        mask=offset + 1 < req_mtp_num,
        other=-1,
    )
    cur_new_next_token_id = tl.load(new_next_token_ids + req_offset, mask=offset + 1 < req_mtp_num, other=-2)

    match_mask = cur_next_token_id == cur_new_next_token_id
    mismatch_positions = tl.where(match_mask, BLOCK_SIZE, offset)
    first_mismatch_pos = tl.min(mismatch_positions)
    accept_len = first_mismatch_pos + 1
    tl.store(mtp_accept_len + cur_index, accept_len)
    accepted = offset < accept_len
    tl.store(accepted_index + req_offset, accepted.to(tl.int32), mask=offset < req_mtp_num)
    if req_to_mtp_state_index is not None:
        # 动态验证可能跳过部分草稿位置，因此要读取实际接受的草稿索引，
        # 不能用批次中的连续行数推算。
        indices = tl.load(b_mtp_index + req_offset, accepted & (offset < req_mtp_num), -1)
        tl.store(req_to_mtp_state_index + cur_req_idx, tl.max(indices, 0))
    return


def mtp_verify(
    req_to_next_token_ids: torch.Tensor,
    b_req_mtp_start_loc: torch.Tensor,
    new_next_token_ids: torch.Tensor,
    b_req_idx: torch.Tensor,
    *,
    b_mtp_index: Optional[torch.Tensor] = None,
    req_to_mtp_state_index: Optional[torch.Tensor] = None,
):
    """
    This function is used to verify the accept_len.
    Args:
        req_to_next_token_ids: (max_req_num, verify_width)
        b_req_mtp_start_loc: (num_reqs,)
        new_next_token_ids: (verify_batch_size,)
        b_req_idx: (verify_batch_size,)
        b_mtp_index: (verify_batch_size,) 线性注意力使用的逐行草稿位置。
        req_to_mtp_state_index: 可选的请求状态槽位表，原地更新为各请求最后接受的位置。
    Returns:
        mtp_accept_len: (num_reqs,)
        accepted_index: (verify_batch_size,)
        accepted_index: [1, 0, 1, 1, 0], 0 means the token is not accepted, 1 means the token is accepted.
    """
    verify_width = req_to_next_token_ids.shape[1]
    BLOCK_SIZE = 16
    assert verify_width <= BLOCK_SIZE, f"verify_width must be less than {BLOCK_SIZE}"
    num_reqs = b_req_mtp_start_loc.shape[0]
    verify_batch_size = b_req_idx.shape[0]
    assert new_next_token_ids.shape == b_req_idx.shape
    if req_to_mtp_state_index is not None:
        assert b_mtp_index is not None and b_mtp_index.shape == b_req_idx.shape
    mtp_accept_len = torch.empty((num_reqs,), dtype=torch.int32, device=req_to_next_token_ids.device)
    accepted_index = torch.empty((verify_batch_size,), dtype=torch.int32, device=req_to_next_token_ids.device)

    grid = (num_reqs,)
    num_warps = 1
    _fwd_kernel_mtp_verify[grid](
        req_to_next_token_ids=req_to_next_token_ids,
        stride_req=req_to_next_token_ids.stride(0),
        new_next_token_ids=new_next_token_ids,
        mtp_accept_len=mtp_accept_len,
        b_req_mtp_start_loc=b_req_mtp_start_loc,
        b_req_idx=b_req_idx,
        accepted_index=accepted_index,
        b_mtp_index=b_mtp_index,
        req_to_mtp_state_index=req_to_mtp_state_index,
        verify_batch_size=verify_batch_size,
        STRIDE_TOKEN=req_to_next_token_ids.stride(1),
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
        num_stages=1,
    )
    return mtp_accept_len, accepted_index


@triton.jit
def _fwd_kernel_mtp_scatter_next_token_ids(
    req_to_next_token_ids,
    stride_req,
    target_next_token_ids,
    draft_token_ids,
    draft_token_ids_stride,
    req_to_next_token_scores,
    req_to_next_token_scores_stride,
    schedule_scores,
    schedule_scores_stride,
    mtp_accept_len,
    b_req_mtp_start_loc,
    b_req_idx,
    draft_step,
    verify_width,
    STRIDE_TOKEN: tl.constexpr,
    HAS_NEXT_TOKEN_SCORES: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):

    cur_index = tl.program_id(0)
    req_start_loc = tl.load(b_req_mtp_start_loc + cur_index)
    accept_len = tl.load(mtp_accept_len + cur_index)
    cur_req_idx = tl.load(b_req_idx + req_start_loc)
    offset = tl.arange(0, BLOCK_SIZE)
    selected_row = req_start_loc + accept_len - 1

    # 第 0 列写入当前请求最终接受位置对应的 target token。
    target_token_id = tl.load(target_next_token_ids + selected_row)
    tl.store(
        req_to_next_token_ids + cur_req_idx * stride_req,
        target_token_id,
    )

    # 从第 1 列开始写入 draft token；固定宽度 buffer 的未使用列填 1。
    draft_token_id = tl.load(
        draft_token_ids + cur_index * draft_token_ids_stride + offset,
        mask=offset < draft_step,
        other=1,
    )
    tl.store(
        req_to_next_token_ids + cur_req_idx * stride_req + (offset + 1) * STRIDE_TOKEN,
        draft_token_id,
        mask=offset + 1 < verify_width,
    )

    if HAS_NEXT_TOKEN_SCORES:
        # Target token 必然接受，因此第 0 列分数固定为 1.0。
        tl.store(
            req_to_next_token_scores + cur_req_idx * req_to_next_token_scores_stride,
            1.0,
        )

        draft_scores = tl.load(
            schedule_scores + cur_index * schedule_scores_stride + offset,
            mask=offset < draft_step,
            other=0.0,
        )
        tl.store(
            req_to_next_token_scores + cur_req_idx * req_to_next_token_scores_stride + offset + 1,
            draft_scores,
            mask=offset + 1 < verify_width,
        )
    return


def mtp_scatter_next_token_ids(
    req_to_next_token_ids: torch.Tensor,  # [max_req_num, verify_width]
    b_req_mtp_start_loc: torch.Tensor,  # [req_num]
    target_next_token_ids: torch.Tensor,  # [verify_batch_size]
    draft_token_ids: torch.Tensor,  # [req_num, draft_step]
    b_req_idx: torch.Tensor,  # [verify_batch_size]
    mtp_accept_len: torch.Tensor,  # [req_num]
    req_to_next_token_scores: Optional[torch.Tensor] = None,  # [max_req_num, verify_width]
    schedule_scores: Optional[torch.Tensor] = None,  # [req_num, draft_step]
):
    """将 target token 和 draft proposal 写入请求级 MTP buffer。"""

    verify_width = req_to_next_token_ids.shape[1]
    BLOCK_SIZE = 16
    assert verify_width <= BLOCK_SIZE, f"verify_width must be less than {BLOCK_SIZE}"
    num_reqs = b_req_mtp_start_loc.shape[0]
    draft_step = draft_token_ids.shape[1]
    assert draft_token_ids.shape[0] == num_reqs
    assert draft_step < verify_width
    has_next_token_scores = req_to_next_token_scores is not None
    if has_next_token_scores:
        assert schedule_scores is not None
        assert schedule_scores.shape == draft_token_ids.shape
        # 零步草稿无需读取调度分数，用非空表占位。
        if draft_step == 0:
            schedule_scores = req_to_next_token_scores
    else:
        # 固定验证不读写分数，复用 token 表占位。
        req_to_next_token_scores = schedule_scores = req_to_next_token_ids

    grid = (num_reqs,)
    num_warps = 1
    _fwd_kernel_mtp_scatter_next_token_ids[grid](
        req_to_next_token_ids=req_to_next_token_ids,
        stride_req=req_to_next_token_ids.stride(0),
        target_next_token_ids=target_next_token_ids,
        draft_token_ids=draft_token_ids,
        draft_token_ids_stride=draft_token_ids.stride(0),
        req_to_next_token_scores=req_to_next_token_scores,
        req_to_next_token_scores_stride=req_to_next_token_scores.stride(0),
        schedule_scores=schedule_scores,
        schedule_scores_stride=schedule_scores.stride(0),
        mtp_accept_len=mtp_accept_len,
        b_req_mtp_start_loc=b_req_mtp_start_loc,
        b_req_idx=b_req_idx,
        draft_step=draft_step,
        verify_width=verify_width,
        STRIDE_TOKEN=req_to_next_token_ids.stride(1),
        HAS_NEXT_TOKEN_SCORES=has_next_token_scores,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
        num_stages=1,
    )


@triton.jit(do_not_specialize=["batch_size"])
def _fwd_kernel_gen_b_req_mtp_start_loc(
    b_mtp_index,
    b_req_mtp_start_loc,
    batch_size,
    BLOCK_SIZE: tl.constexpr,
):
    offset = tl.arange(0, BLOCK_SIZE)
    cur_mtp_index = tl.load(b_mtp_index + offset, mask=offset < batch_size, other=-1)
    non_zero_mask = tl.where(cur_mtp_index == 0, 1, 0)  # 1 0 1 0 0
    output_offset = tl.cumsum(non_zero_mask) - 1
    tl.store(b_req_mtp_start_loc + output_offset, offset, mask=non_zero_mask == 1)
    return


def gen_b_req_mtp_start_loc(b_mtp_index: torch.Tensor, num_reqs: int):
    b_req_mtp_start_loc = torch.empty((num_reqs,), dtype=torch.int32, device=b_mtp_index.device)
    batch_size = b_mtp_index.shape[0]
    # 一次带掩码的扫描最多覆盖 64 个请求，每个请求有 4 个验证行。
    block_size = max(256, triton.next_power_of_2(batch_size))
    grid = (1,)
    _fwd_kernel_gen_b_req_mtp_start_loc[grid](
        b_mtp_index=b_mtp_index,
        b_req_mtp_start_loc=b_req_mtp_start_loc,
        batch_size=batch_size,
        BLOCK_SIZE=block_size,
        num_warps=8,
    )
    return b_req_mtp_start_loc


def test_mtp_verify():
    req_to_next_token_ids = torch.tensor(
        [[1, 2, -2, -1, -1], [1, 2, 0, -1, -1], [1, 3, 4, 4, 5]], dtype=torch.int64, device="cuda"
    )
    b_req_idx = torch.tensor([0, 0, 2, 2, 2], dtype=torch.int32, device="cuda")
    b_req_mtp_start_loc = torch.tensor([0, 2], dtype=torch.int32, device="cuda")
    new_next_token_ids = torch.tensor([1, 4, 2, 4, 13], dtype=torch.int64, device="cuda")
    draft_token_ids = torch.tensor([[2, 3], [8, 9]], dtype=torch.int64, device="cuda")
    mtp_accept_len, accepted_index = mtp_verify(
        req_to_next_token_ids, b_req_mtp_start_loc, new_next_token_ids, b_req_idx
    )
    mtp_scatter_next_token_ids(
        req_to_next_token_ids,
        b_req_mtp_start_loc,
        new_next_token_ids,
        draft_token_ids,
        b_req_idx,
        mtp_accept_len,
    )
    print(mtp_accept_len)
    print(req_to_next_token_ids)
    print(accepted_index)


def test_gen_b_req_mtp_start_loc():
    b_mtp_index = torch.tensor([0, 1, 0, 1, 2], dtype=torch.int32, device="cuda")
    gt_output = torch.where(b_mtp_index == 0)[0]
    b_req_mtp_start_loc = gen_b_req_mtp_start_loc(b_mtp_index, 2)
    print(b_req_mtp_start_loc, gt_output)


if __name__ == "__main__":
    test_mtp_verify()
    # test_gen_b_req_mtp_start_loc()
