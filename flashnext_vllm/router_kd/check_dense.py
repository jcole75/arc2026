#!/usr/bin/env python3
"""Check that a dense source (the GH200 NVFP4 checkpoint's BF16 tensors) holds exactly Intel W4A16's dense tensors, before the teacher is
built from it (research/router_kd_pilot_runbook.md, pre-flight; CPU + network, no GPU).

For a sample of tensors across every category (embedding, lm_head, GatedDeltaNet, attention + QSA indexer, hyper-connections, shared expert,
router, PLE projections and the first n-gram shard, vision), the local bytes are compared with Intel's
(``Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`` at the pinned revision of scripts/router_recovery.py) by HTTP range reads: dtype, shape and the
SHA-256 of the bytes (the n-gram shard and other tensors above ``--max-bytes`` on their first ``--max-bytes`` only).  Exit 0 only if all match.

    python -m scripts.router_kd.check_dense --dense /home/ubuntu/arc3-agent-research-20260925/models/flash-next-nvfp4-e1b0da67618c \\
        --intel-index /path/to/intel-w4a16/model.safetensors.index.json [--out check_dense.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.router_kd import checkpoint as ck

SAMPLE = [
    "model.language_model.embed_tokens.weight", "lm_head.weight",
    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight", "model.language_model.layers.0.linear_attn.A_log",
    "model.language_model.layers.0.linear_attn.conv1d.weight", "model.language_model.layers.46.linear_attn.out_proj.weight",
    "model.language_model.layers.3.self_attn.q_proj.weight", "model.language_model.layers.47.self_attn.indexer.index_qk_proj.weight",
    "model.language_model.layers.10.attn_hyper_connection.input_mix_weight_down.weight", "model.language_model.hyper_connection_mixer.hc_norm.weight",
    "model.language_model.layers.20.mlp.shared_expert.gate_proj.weight", "model.language_model.layers.20.mlp.shared_expert_gate.weight",
    "model.language_model.layers.0.mlp.gate.weight", "model.language_model.layers.47.mlp.gate.weight",
    "model.language_model.layers.1.ple.key_proj.weight", "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_127.weight",
    "model.visual.blocks.0.attn.qkv.weight", "model.visual.merger.linear_fc1.weight",
]


def local_bytes(src: ck.DenseSource, name: str, limit: int) -> tuple[dict, bytes]:
    meta = src.meta(name)
    f = src._file(src.where[name])
    start, end = meta["data_offsets"]
    with open(f.path, "rb") as fh:
        fh.seek(f.base + start)
        return meta, fh.read(min(end - start, limit))


def remote_bytes(weight_map: dict[str, str], name: str, limit: int, repo: str, revision: str) -> tuple[dict, bytes]:
    from scripts import w3_overlay as w3  # noqa: PLC0415

    url = w3.hf_url(repo, revision, weight_map[name])
    n, header = w3.safetensors_header(url)
    meta = header[name]
    start, end = meta["data_offsets"]
    return meta, w3.http_range(url, 8 + n + start, 8 + n + start + min(end - start, limit))


def check(dense: Path, intel_index: Path, *, names=SAMPLE, max_bytes: int = 64 << 20, repo: str | None = None, revision: str | None = None,
          remote=None) -> dict:
    from scripts import router_recovery as rr  # noqa: PLC0415

    repo, revision = repo or rr.INTEL_REPO, revision or rr.INTEL_REVISION
    src = ck.DenseSource(dense)
    wm = json.loads(Path(intel_index).read_text())["weight_map"]
    remote = remote or (lambda name, limit: remote_bytes(wm, name, limit, repo, revision))
    rows = []
    for name in names:
        if name not in src or name not in wm:
            rows.append({"name": name, "ok": False, "why": "missing locally" if name not in src else "missing in Intel's index"})
            continue
        lm, lb = local_bytes(src, name, max_bytes)
        rmeta, rb = remote(name, max_bytes)
        same_meta = lm["dtype"] == rmeta["dtype"] and list(lm["shape"]) == list(rmeta["shape"])
        ha, hb = hashlib.sha256(lb).hexdigest(), hashlib.sha256(rb).hexdigest()
        rows.append({"name": name, "dtype": lm["dtype"], "shape": lm["shape"], "bytes_compared": len(lb), "ok": same_meta and ha == hb,
                     "local_sha256": ha, "intel_sha256": hb, **({} if same_meta else {"intel_dtype": rmeta["dtype"], "intel_shape": rmeta["shape"]})})
    return {"dense": str(dense), "repo": repo, "revision": revision, "all_ok": all(r["ok"] for r in rows), "tensors": rows}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dense", type=Path, required=True)
    p.add_argument("--intel-index", type=Path, required=True)
    p.add_argument("--max-bytes", type=int, default=64 << 20)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)
    res = check(a.dense, a.intel_index, max_bytes=a.max_bytes)
    if a.out:
        a.out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"all_ok": res["all_ok"], "bad": [r["name"] for r in res["tensors"] if not r["ok"]]}))
    return 0 if res["all_ok"] else 6


if __name__ == "__main__":
    raise SystemExit(main())
