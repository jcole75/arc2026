"""vLLM's custom all-reduce on 4 PCIe GPUs (ARC2_FNX_FORCE_CAR=1).

vLLM 0.30 turns its custom all-reduce off for more than two GPUs unless NVML reports NVLink between every pair
(custom_all_reduce.py: "not supported on more than two PCIe-only GPUs"), so every decode all-reduce on 4x L4 goes
through NCCL. Decode all-reduces are small and latency-bound (~2 per layer, ~100 per step), where a one-shot
P2P kernel can beat NCCL's ring. This reports the GPUs as fully connected, so the custom all-reduce is used for
inputs under its max size. It still needs working PCIe P2P: vLLM's own P2P test runs first and disables the
custom all-reduce if P2P fails. Numerics: a different summation order than NCCL, same as any all-reduce change.
"""
from __future__ import annotations

import logging
import os

log = logging.getLogger("arc2_fnx_plugins")


def install() -> None:
    from vllm.platforms import cuda as pc

    def is_fully_connected(cls, physical_device_ids):  # noqa: ARG001
        return True

    for name in ("CudaPlatformBase", "NvmlCudaPlatform", "NonNvmlCudaPlatform"):
        klass = getattr(pc, name, None)
        if klass is not None:
            klass.is_fully_connected = classmethod(is_fully_connected)
    log.warning("arc2_fnx_plugins: custom all-reduce forced on (GPUs reported fully connected) (pid %d)", os.getpid())
