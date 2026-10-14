#!/usr/bin/env python3
"""C19b guarded retry: two attempts, one qualifying L4x4, original $12 cap.

The requested dev digest is ARM64. Use the pinned AMD64 stock-0.30 image and
native host-sharded PLE; no experimental connector is installed into stock.
Credentials remain local. C19's observed debit is reserved as well, so the
combined C19/C19b spend cannot exceed the unchanged original authorization.
"""
import math

import task_c19_vast_20261014 as base

PREFIX = "task-c19b-20261014-l4x4"
PRIOR_DEBIT = 0.5609699699999169
BUDGET = 12.0 - PRIOR_DEBIT
STOCK_IMAGE = "vllm/vllm-openai@sha256:5f5e535216848d0c52159c8c13a0af04be5f6fe1a84e79914300610796f76d40"
ORIGINAL_CONFIGURE = base.configure


def choose(offers):
    candidates = []
    for row in offers:
        disk = min(300, int(float(row.get("disk_space", 0))))
        rate = float(row.get("dph_base", math.inf)) + disk * float(row.get("storage_cost", math.inf)) / 720
        values = [float(row.get(key, 0)) for key in
                  ("cpu_ram", "reliability2", "inet_down", "cuda_max_good")]
        if (row.get("gpu_name") == "L4" and row.get("num_gpus") == 4
                and row.get("rentable") is True and row.get("rented") is False
                and disk >= 260 and all(math.isfinite(v) for v in values)
                and values[0] >= 160 * 1024 and values[1] >= .95
                and values[2] >= 500 and values[3] >= 12.9
                and math.isfinite(rate) and 0 < rate <= 1.70):
            candidates.append((rate, -values[1], -values[2], row["id"], disk, row))
    if not candidates:
        raise RuntimeError("no currently rentable offer meets the C19b RAM/disk/reliability/download gates")
    selected = min(candidates, key=lambda x: x[:4])
    base.api.DISK_GB = selected[4]
    return selected[5]


def configure():
    base.PREFIX = PREFIX
    base.BUDGET = BUDGET
    base.choose = choose
    ORIGINAL_CONFIGURE()
    base.old.IMAGES = (STOCK_IMAGE, STOCK_IMAGE)
    base.old.choose = choose


if __name__ == "__main__":
    base.configure = configure
    base.main()
