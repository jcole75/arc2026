"""L4 launch table for the INT4 QSA sparse attention decode (ARC2_FNX_QSA_SPARSE="rows:block_n,warps,splits,stages;...").

qsa_int4_kernel.py launches _qsa_sparse_paged_gqa_int4_kernel with vLLM's _select_config, tuned on GB300 and keyed on
rows x KV heads. Under TP2 each GPU holds one KV head, so a 24-row decode graph gets block_n 32 with 64 splits: 1,536
programs of one 32-token tile each and 19 MB of fp32 partials for the merge, 182 us/layer at 24 rows against a ~45 us
read floor (2,048 selected tokens x 264 B per row). This swaps in the launch qsa_sparse_bench.py measured fastest on
L4 for each decode graph size; other row counts and prefill keep the stock choice.

Not bitwise: splits change the order of the softmax merge, the same kind of change the stock table already makes when
the batch moves between row counts (24 rows: 64 splits, 28 rows: 16). The bench gates each entry on its error against
an fp32 reference staying within the stock launch's.
"""
from __future__ import annotations

import logging

log = logging.getLogger("vllm.arc2_fnx_plugins")


def parse(spec: str) -> dict[int, tuple[int, int, int, int]]:
    table = {}
    for part in filter(None, (p.strip() for p in spec.split(";"))):
        rows, cfg = part.split(":")
        bn, warps, splits, stages = (int(x) for x in cfg.split(","))
        table[int(rows)] = (bn, warps, splits, stages)
    return table


def install(spec: str) -> None:
    from vllm.triton_utils import triton

    from . import qsa_fp8_kernel, qsa_int4_kernel

    table = parse(spec)
    stock_select, stock_launch = qsa_int4_kernel._select_config, qsa_int4_kernel.launch_with_stage_fallback
    stages = {}  # (block_n, warps, splits) -> num_stages for the table's launches

    def select(num_rows, num_kv_heads, use_prefill_config, num_columns):
        cfg = None if use_prefill_config or num_kv_heads != 1 else table.get(num_rows)
        if cfg is None:
            return stock_select(num_rows, num_kv_heads, use_prefill_config, num_columns)
        bn, warps, splits, st = cfg
        tiles = triton.cdiv(num_columns, bn)
        splits = max(1, min(splits, tiles))
        stages[(bn, warps, splits)] = st
        return bn, warps, tiles, splits

    def launch(kernel, grid, key, *args, **kwargs):
        # key = ("int4", block_n, warps, splits, group, head_dim, fold); the stage count only changes pipelining
        if key[1:4] in stages and key not in qsa_fp8_kernel._STAGES:
            qsa_fp8_kernel._STAGES[key] = stages[key[1:4]]
        return stock_launch(kernel, grid, key, *args, **kwargs)

    qsa_int4_kernel._select_config = select
    qsa_int4_kernel.launch_with_stage_fallback = launch
    log.warning("arc2_fnx_plugins: QSA int4 sparse decode launch table %s", table)
