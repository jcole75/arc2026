#!/usr/bin/env python3
"""Kernel lab: the QSA FP8 / INT4 kernel check and timings on a 4x L4 box, without the 125 GB model download.

Installs the vLLM 0.30 venv and our plugin wheel (fnx_boot.phase_env), then runs check_qsa_fp8.py: FP8 exact to
rounding vs the dequantized cache, INT4 (fused and unfused rotation) vs the decoded reference, the fused rotation
vs vLLM's single_rht, and per-call times both eager and as CUDA-graph replays (what decode pays). ~10 min.
"""
import time

import fnx_boot as fb


def main():
    fb.event("start", budget=fb.BUDGET, job="fnx_kernel")
    try:
        if not fb.done("env"):
            fb.event("phase_start", phase="env")
            fb.phase_env()
            fb.event("phase_end", phase="env")
        d = fb.OUT / "kernel_check"
        d.mkdir(parents=True, exist_ok=True)
        fb.fp8_kernel_check(d)
    finally:
        fb.event("end", seconds=round(time.time() - fb.T_START))


if __name__ == "__main__":
    main()
