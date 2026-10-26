"""End-to-end check against a small pruned dots3 proxy (int4 compressed-tensors).

Skipped unless DOTS3_PROXY (default /home/jcole75/dots3-proxy-hf, or a single
sub-directory of it holding config.json) exists and the GPU has at least
DOTS3_PROXY_MIN_FREE_GB (default 14) free.  Each vLLM instance runs in a
subprocess (vLLM cannot be re-initialised in process); the plugin is loaded
from the source tree via DOTS3_SM89_PATH, so no ``pip install`` of the plugin
is needed.  Text-only mode (``limit_mm_per_prompt`` all 0) skips the 15 GB of
vision/audio encoders.  DOTS3_PROXY_CPU_OFFLOAD_GB offloads weights when the
GPU is shared (slow, but fine for correctness).

Checks:
  1. smoke: the engine starts with the plugin, selects the sm89 DSA backend
     (log line), and generates text at a prompt < index_topk tokens
     (dense FA2 prefill) and at a prompt > index_topk tokens (sparse MQA
     prefill + decode);
  2. exactness: for a prompt < index_topk tokens, greedy continuation with the
     dense prefill vs ``sparse_mla_force_mqa`` (every token through the
     Triton page-size-1 sparse kernel) must agree on the argmax tokens and
     match logprobs to ~5e-2 (both are exact attention over the context).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

import pytest


def _resolve_proxy(path: str) -> str | None:
    if not os.path.isdir(path):
        return None
    if os.path.exists(os.path.join(path, "config.json")):
        return path
    subs = [os.path.join(path, d) for d in os.listdir(path)]
    subs = [d for d in subs if os.path.isdir(d) and os.path.exists(os.path.join(d, "config.json"))]
    return subs[0] if len(subs) == 1 else None


def _free_gb() -> float:
    try:
        import torch

        free, _ = torch.cuda.mem_get_info()
        return free / 2**30
    except Exception:
        return 0.0


PROXY = _resolve_proxy(os.environ.get("DOTS3_PROXY", "/home/jcole75/dots3-proxy-hf"))
MIN_FREE_GB = float(os.environ.get("DOTS3_PROXY_MIN_FREE_GB", "14"))
CPU_OFFLOAD_GB = float(os.environ.get("DOTS3_PROXY_CPU_OFFLOAD_GB", "0"))
GPU_MEM_UTIL = float(os.environ.get("DOTS3_PROXY_GPU_MEM_UTIL", "0.60"))
PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if PROXY is None:
    pytestmark = pytest.mark.skip(reason="no dots3 proxy HF dir (DOTS3_PROXY)")
elif _free_gb() < MIN_FREE_GB:
    pytestmark = pytest.mark.skip(
        reason=f"only {_free_gb():.1f} GB free on the GPU (< {MIN_FREE_GB} GB); "
        "set DOTS3_PROXY_MIN_FREE_GB / DOTS3_PROXY_CPU_OFFLOAD_GB"
    )

_RUNNER = textwrap.dedent(
    """
    import json, os, sys
    sys.path.insert(0, os.environ["DOTS3_SM89_PATH"])
    os.environ["DOTS3_SM89_PATCH"] = "1"
    import dots3_sm89; dots3_sm89.register()
    from vllm import LLM, SamplingParams
    from vllm.config import AttentionConfig
    cfg = json.loads(sys.argv[1])
    llm = LLM(
        model=cfg["model"], kv_cache_dtype="auto", block_size=64,
        max_model_len=cfg["max_model_len"], max_num_seqs=4,
        max_num_batched_tokens=cfg.get("batched", 2048),  # >2048-token prompts are chunked: chunk 2 runs the sparse MQA prefill
        gpu_memory_utilization=cfg["gpu_mem"],
        cpu_offload_gb=cfg["cpu_offload_gb"],
        enforce_eager=cfg.get("enforce_eager", True),
        trust_remote_code=True,
        limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0},
        attention_config=AttentionConfig(sparse_mla_force_mqa=cfg.get("force_mqa", False)),
    )
    sp = SamplingParams(temperature=0.0, max_tokens=cfg["max_tokens"], logprobs=1)
    outs = llm.generate(cfg["prompts"], sp)
    res = []
    for o in outs:
        c = o.outputs[0]
        lps = [max(d.values(), key=lambda x: x.logprob).logprob for d in c.logprobs]
        res.append({"text": c.text, "token_ids": list(c.token_ids), "logprobs": lps,
                    "prompt_tokens": len(o.prompt_token_ids)})
    print("RESULT_JSON " + json.dumps(res))
    """
)


def _run(cfg: dict, timeout=3600):
    cfg = dict(cfg, gpu_mem=GPU_MEM_UTIL, cpu_offload_gb=CPU_OFFLOAD_GB)
    # Humming's FP8 W8A16 kernel rejects dots3's block-scale shapes (schema
    # mismatch (12,40) vs (13,40) on the shared expert); Marlin FP8 is next.
    env = dict(os.environ, DOTS3_SM89_PATH=PKG_ROOT, VLLM_USE_DEEP_GEMM="0",
               VLLM_DISABLED_KERNELS=os.environ.get("VLLM_DISABLED_KERNELS", "HummingFP8ScaledMMLinearKernel"))
    p = subprocess.run(
        [sys.executable, "-c", _RUNNER, json.dumps(cfg)],
        capture_output=True, text=True, timeout=timeout, env=env,
    )
    out = p.stdout + p.stderr
    log_path = os.path.join(PKG_ROOT, "tests", "_e2e_last_run.log")
    with open(log_path, "w") as f:
        f.write(out)
    assert p.returncode == 0, out[-6000:]
    line = [l for l in p.stdout.splitlines() if l.startswith("RESULT_JSON ")]
    assert line, out[-6000:]
    return json.loads(line[-1][len("RESULT_JSON "):]), out


def _long_prompt(n_words: int) -> str:
    words = ["grid", "cell", "row", "column", "color", "shape", "rule", "mirror", "rotate", "count"]
    return " ".join(words[i % len(words)] + str(i) for i in range(n_words)) + "\nAnswer:"


def test_smoke_short_and_long_prompts():
    cfg = dict(model=PROXY, max_model_len=8192, max_tokens=16,
               prompts=["The capital of France is", _long_prompt(2600)])
    res, log = _run(cfg)
    assert "DOTS3_SM89_TRITON_MLA_SPARSE" in log or "dots3_sm89:" in log
    assert res[1]["prompt_tokens"] > 2048, "second prompt must exceed index_topk"
    for r in res:
        assert len(r["token_ids"]) > 0


def test_dense_vs_forced_sparse_agree_below_topk():
    prompts = ["The capital of France is", _long_prompt(700)]
    base = dict(model=PROXY, max_model_len=4096, max_tokens=12, prompts=prompts)
    dense, _ = _run(dict(base, force_mqa=False))
    sparse, _ = _run(dict(base, force_mqa=True))
    for d, s in zip(dense, sparse):
        assert d["prompt_tokens"] < 2048
        n = min(len(d["token_ids"]), len(s["token_ids"]), 8)
        assert d["token_ids"][:n] == s["token_ids"][:n], (d["text"], s["text"])
        for a, b in zip(d["logprobs"][:n], s["logprobs"][:n]):
            assert abs(a - b) < 5e-2, (a, b)
