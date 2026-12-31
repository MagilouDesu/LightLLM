import time
from contextlib import contextmanager

import atomics

from lightllm.utils.device_utils import is_corex
from lightllm.utils.envs_utils import get_unique_server_name
from lightllm.utils.shm_utils import create_or_link_shm


class VisionHandoffTimeout(TimeoutError):
    """视觉任务未能及时取得同卡执行权。"""


class CorexVisionSync:
    """在同一张卡上交替执行视觉任务和文本 TP 计算。"""

    IDLE, WAITING, RUNNING = range(3)

    @classmethod
    def create(cls, args, device):
        if (
            is_corex()
            and args.run_mode == "normal"
            and args.nnodes == args.dp == 1
            and args.tp > 1
            and not args.disable_vision
            and args.visual_tp == 1
            and device < args.tp
            and device in args.visual_gpu_ids
        ):
            return cls(args.visual_gpu_ids, device)
        return None

    def __init__(self, devices, device):
        # 每个视觉进程独占一个字节，只有同卡文本进程可以放行。
        self.shm = create_or_link_shm(f"{get_unique_server_name()}_vision_sync", len(devices))
        self.workers = [i for i, gpu in enumerate(devices) if gpu == device]

    def has_work(self):
        return any(self.shm.buf[worker] != self.IDLE for worker in self.workers)

    def _resolve_request(self, worker, state):
        # 放行和超时取消竞争同一个申请，只有一方能改写 WAITING。
        slot = memoryview(self.shm.buf)[worker : worker + 1]
        with atomics.atomicview(slot, atype=atomics.UINT) as value:
            return value.cmpxchg_strong(self.WAITING, state).success

    def _wait(self, worker, state):
        deadline = time.monotonic() + 120
        while self.shm.buf[worker] == state:
            if time.monotonic() >= deadline:
                if state == self.WAITING:
                    if not self._resolve_request(worker, self.IDLE):
                        return
                    raise VisionHandoffTimeout(f"CoreX vision worker {worker} timed out waiting for GPU access")
                if self.shm.buf[worker] != state:
                    return
                raise TimeoutError(f"Timed out waiting for CoreX vision worker {worker} to release the GPU")
            time.sleep(0.0005)

    def run_pending(self, context):
        slots = self.shm.buf
        for worker in self.workers:
            if slots[worker] == self.WAITING:
                context.get_overlap_stream().synchronize()
                if self._resolve_request(worker, self.RUNNING):
                    self._wait(worker, self.RUNNING)

    def _request(self, worker):
        self.shm.buf[worker] = self.WAITING
        self._wait(worker, self.WAITING)

    def yield_to_text(self, worker, runtime):
        runtime.current_stream().synchronize()
        self._request(worker)

    @contextmanager
    def acquire(self, worker, runtime):
        try:
            self._request(worker)
            try:
                yield
            finally:
                # 图像特征回拷完成后，才可发起下一轮同卡集合通信。
                runtime.current_stream().synchronize()
        finally:
            self.shm.buf[worker] = self.IDLE
