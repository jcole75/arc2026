#!/usr/bin/env python3
"""Primacy + recency for R-SWA ("memory hole" in the middle of the reasoning): with ARC_RSWA_HEAD=K the protected
prefix becomes prompt + the first K generated tokens, so the 16 full-attention layers see
    prompt | first K reasoning tokens | ...hole... | last W tokens (rswa_window).
Unset or 0 = unchanged R-SWA (and no effect at all without an rswa_window model), so other users of the venv are
unaffected. Idempotent. Needs vLLM 0.30.0 with scripts/speed3090/patch_vllm030.py already applied (R-SWA patches 3–11);
usage: patch_rswa_head.py [--site <dir containing vllm/>]

Patched: KV eviction (RSWAManager.remove_skipped_blocks), the Triton backend's per-request prefix lengths (dummy
CUDA-graph batches keep 0), and the R-SWA memory sizing (ARC_RSWA_PREFIX_CAP).
"""
import argparse
from pathlib import Path

_ap = argparse.ArgumentParser()
_ap.add_argument("--site", default="/home/jcole75/vllm030-3090-env/lib/python3.12/site-packages",
                 help="directory containing vllm/ (e.g. /usr/local/lib/python3.12/dist-packages inside the vLLM image)")
V = Path(_ap.parse_args().site) / "vllm"
MARK = "# ARC-LAB patch: rswa-head"


def patch(path, old, new):
    p = V / path; s = p.read_text()
    if MARK in s and new.split("\n")[0] in s:
        print("already", path); return
    if s.count(old) != 1:
        raise SystemExit(f"{path}: anchor found {s.count(old)} times")
    p.write_text(s.replace(old, new)); print("patched", path)


patch("v1/core/single_type_kv_cache_manager.py",
      """        bs = self.block_size
        # First block fully after the prefill boundary.""",
      f"""        bs = self.block_size
        import os  {MARK}
        num_prompt_tokens = num_prompt_tokens + int(os.environ.get("ARC_RSWA_HEAD", "0"))
        # First block fully after the prefill boundary.""")

patch("v1/attention/backends/triton_attn.py",
      """            rswa_prefix_lens = rswa_prefix_lens.to(
                device=self.device, dtype=torch.int32, non_blocking=True
            )""",
      f"""            rswa_prefix_lens = rswa_prefix_lens.to(
                device=self.device, dtype=torch.int32, non_blocking=True
            )
            import os  {MARK}
            _head = int(os.environ.get("ARC_RSWA_HEAD", "0"))
            if _head:  # real requests only: dummy CUDA-graph batches carry 0
                rswa_prefix_lens = torch.where(rswa_prefix_lens > 0, rswa_prefix_lens + _head, rswa_prefix_lens)""")

patch("v1/kv_cache_interface.py",
      """                      int(cap) + self.rswa_window + vllm_config.max_in_flight_tokens)""",
      f"""                      int(cap) + int(os.environ.get("ARC_RSWA_HEAD", "0")) + self.rswa_window  {MARK}
                      + vllm_config.max_in_flight_tokens)""")
