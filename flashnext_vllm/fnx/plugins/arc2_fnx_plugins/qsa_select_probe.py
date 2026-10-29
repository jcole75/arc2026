"""Probe: which compressed groups QSA's indexer selects, step after step (ARC2_FNX_QSA_PROBE=<dir>[,<period>,<burst>]).

Host-RAM KV tier feasibility, part 2 (Son, 28-Oct). FN's QSA reads, per decode query and layer, 512 selected groups
of 4 tokens. A GPU hot cache in front of a host-RAM KV tier only pays if consecutive steps select mostly the same
groups. Every <period> indexer calls per layer (default 400), the next <burst> calls (default 8) save each decode
row's selected group ids (unique, sorted) with a request key (the request's first compressed-cache block id) to
<dir>/<pid>_<layer>_<n>.npz. Offline: per request and layer, the share of a step's groups already selected in the
previous step(s), i.e. the hit rate of a hot cache of a given size.
Needs --enforce-eager (CUDA-graph replays skip Python). Diagnosis only: GPU->CPU copies slow the sampled steps.
"""
from __future__ import annotations

import logging
import os

log = logging.getLogger("vllm.arc2_fnx_plugins")


def install(spec: str) -> None:
    import numpy as np

    from vllm.forward_context import get_forward_context
    from vllm.models.qwen4_exp.nvidia import indexer_qsa

    parts = spec.split(",")
    out_dir = parts[0]
    period = int(parts[1]) if len(parts) > 1 else 400
    burst = int(parts[2]) if len(parts) > 2 else 8
    os.makedirs(out_dir, exist_ok=True)
    cls = indexer_qsa.QSAIndexer
    stock = cls.forward
    calls: dict[str, int] = {}

    def forward(self, *args, **kwargs):
        out = stock(self, *args, **kwargs)
        key = self.compressed_key_cache.prefix
        n = calls.get(key, 0)
        calls[key] = n + 1
        if n % period >= burst:
            return out
        try:
            md = get_forward_context().attn_metadata
            if isinstance(md, list):
                md = md[0]
            cm = md[key]
            nd, q = int(cm.num_decodes), int(cm.decode_query_len)
            if nd == 0:
                return out
            rows = out[: nd * q].to("cpu", non_blocking=False).numpy()
            reqs = cm.block_table[:nd, 0].to("cpu").numpy()
            groups = [np.unique(r[r >= 0] // self.compress_ratio).astype(np.int32) for r in rows]
            lens = np.array([len(g) for g in groups], dtype=np.int32)
            np.savez_compressed(os.path.join(out_dir, f"{os.getpid()}_{key.replace('.', '_')}_{n}.npz"),
                                groups=np.concatenate(groups) if groups else np.zeros(0, np.int32), lens=lens,
                                reqs=reqs.astype(np.int64), query_len=np.int32(q), call=np.int64(n))
        except Exception as exc:  # noqa: BLE001 - a probe must not break serving
            log.warning("arc2_fnx_plugins: qsa probe %s: %r", key, exc)
        return out

    forward.__wrapped_original__ = stock
    cls.forward = forward
    log.warning("arc2_fnx_plugins: QSA selection probe -> %s (every %d calls, %d in a row; pid %d)", out_dir, period,
                burst, os.getpid())
