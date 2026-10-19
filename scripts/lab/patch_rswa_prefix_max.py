#!/usr/bin/env python3
"""Test-only R-SWA prefix clamp, for decode-vs-prefill self-consistency checks: with ARC_RSWA_PREFIX_MAX=N every
request's protected prefix is min(prompt_len, N) (+ ARC_RSWA_HEAD), in both the KV eviction and the Triton mask.

Why: R-SWA protects the request's whole prompt. A teacher-forced re-score (prompt = original prompt + generated ids,
prompt_logprobs) therefore sees everything (full attention), not prompt | head | window as the decode did, so its
logprobs differ from decode's past K+W for a reason that has nothing to do with bugs (rswa_exactness.py gate 2,
2026-10-09). Set N = the original prompt's token count on the server for both the decode pass and the re-score;
the decode pass is unchanged (its prompt_len is already N) and the re-score then masks exactly as decode did.

Unset or 0 = no effect. Needs patch_rswa_head.py applied first (anchors on its lines). Idempotent.
usage: patch_rswa_prefix_max.py [--site <dir containing vllm/>]
"""
import argparse
from pathlib import Path

_ap = argparse.ArgumentParser()
_ap.add_argument("--site", default="/home/jcole75/vllm030-3090-env/lib/python3.12/site-packages",
                 help="directory containing vllm/ (e.g. /usr/local/lib/python3.12/dist-packages inside the vLLM image)")
V = Path(_ap.parse_args().site) / "vllm"
MARK = "# ARC-LAB patch: rswa-prefix-max"


def patch(path, old, new):
    p = V / path; s = p.read_text()
    if MARK in s:
        print("already", path); return
    if s.count(old) != 1:
        raise SystemExit(f"{path}: anchor found {s.count(old)} times (apply patch_rswa_head.py first)")
    p.write_text(s.replace(old, new)); print("patched", path)


HEAD_MGR = """        num_prompt_tokens = num_prompt_tokens + int(os.environ.get("ARC_RSWA_HEAD", "0"))"""
patch("v1/core/single_type_kv_cache_manager.py", HEAD_MGR,
      f"""        _pmax = int(os.environ.get("ARC_RSWA_PREFIX_MAX", "0"))  {MARK}
        if _pmax:
            num_prompt_tokens = min(num_prompt_tokens, _pmax)
""" + HEAD_MGR)

HEAD_TRI = """            _head = int(os.environ.get("ARC_RSWA_HEAD", "0"))"""
patch("v1/attention/backends/triton_attn.py", HEAD_TRI,
      f"""            _pmax = int(os.environ.get("ARC_RSWA_PREFIX_MAX", "0"))  {MARK}
            if _pmax:  # dummy CUDA-graph batches carry 0 and stay 0
                rswa_prefix_lens = torch.clamp(rswa_prefix_lens, max=_pmax)
""" + HEAD_TRI)
