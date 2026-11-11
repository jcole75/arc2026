"""
Author: Claude Opus 5.5 (autoresearch-arena session)
Date: 12-October-2026
PURPOSE: Apply the drift gate written down before the screen ran (status doc section 11, speed ledger, 12-Oct
    02:35 UTC) to the screen's comparisons, so the verdict is mechanical. All numbers are on the recorded response
    tokens, every setting against ctl-a (official FP8 weights + fp8 KV, TRITON_ATTN):
      F = ctl-b vs ctl-a mean |delta logprob| (same server, different batching: the noise floor)
      R = kv-bf16 vs ctl-a (the cost of the fp8 KV cache we already ship)
      PASS       drift <= R + F, mean recorded-token logprob down by less than 0.01, top-1 within 1 point of R's
      FAIL       drift > 2 (R + F), or logprob down by more than 0.03
      BORDERLINE anything else: a paired accuracy run on Jethro decides
    Usage: python3 -I gate.py SCREEN_DIR   (reads compare_<label>.json written by after_gen.sh)
SRP/DRY check: Pass - the verdict only; drift numbers come from drift_probe.py compare.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    d = Path(sys.argv[1])
    comp = {f.stem[len("compare_"):]: json.loads(f.read_text())["all"] for f in sorted(d.glob("compare_*.json"))}
    if "ctl-b" not in comp:
        print("no floor yet (ctl-b vs ctl-a missing)")
        return 1
    floor = comp["ctl-b"]["mean_abs_dlogprob"]
    ref = comp.get("kv-bf16")
    if ref is None:
        print(f"floor F = {floor:.4f}; reference R (kv-bf16) not scored yet, verdicts wait for it")
    r, r_top1 = (ref["mean_abs_dlogprob"], ref["top1_agree"]) if ref else (None, None)
    print(f"floor F = {floor:.4f}" + (f"; reference R = {r:.4f}, R top-1 {r_top1:.2%}" if ref else ""))
    for name, c in comp.items():
        drift, top1 = c["mean_abs_dlogprob"], c["top1_agree"]
        dlp = c["mean_logprob_b"] - c["mean_logprob_a"]
        line = f"{name:>14}: drift {drift:.4f}, top-1 {top1:.2%}, recorded-token logprob {dlp:+.4f}"
        if name in ("ctl-b", "kv-bf16") or ref is None:
            print(line + ("  (floor)" if name == "ctl-b" else "  (reference)" if name == "kv-bf16" else ""))
            continue
        if drift > 2 * (r + floor) or dlp < -0.03:
            verdict = "FAIL"
        elif drift <= r + floor and dlp > -0.01 and top1 >= r_top1 - 0.01:
            verdict = "PASS"
        else:
            verdict = "BORDERLINE (paired accuracy run decides)"
        print(f"{line}  -> {verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
