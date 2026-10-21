#!/usr/bin/env python3
"""V1 preemption policy on the Flash-Next keep-384 INT4 stack (INT4 dense + HC up, K4V4 QSA KV, FP8 indexer, TP4 + EP,
util 0.96, embedding on the host): under Jack's KV-aware admission at the 64k cap, stock vLLM 0.30 preempts (by
recompute) the same deep lanes again and again (hostkv-04: 10 preemptions on 4 requests, 497k tokens recomputed).
arc2_fnx_plugins.preempt_policy (ARC2_FNX_PREEMPT_POLICY) changes only which request waits; this job measures it
against stock on the same workload.

Phases (results under /kaggle/working/<phase>/, resume-safe markers):
  env, dl          shared with fnx_boot
  sched_check      check_preempt_policy.py with the installed vLLM's own Scheduler / AsyncScheduler on CPU, every mode:
                   anchors, victim choice, resume headroom, token accounting, no KV block leak. If it fails, only the
                   stock arm runs.
  puzzles_<arm>    30 dev puzzles at the 64k cap with Jack's admission (fnx_quality.puzzles, as fnx_hostkv's
                   puzzles_host384), every preemption logged (ARC2_FNX_PREEMPT_LOG) plus the policy's own log
                   (ARC2_FNX_PREEMPT_POLICY_LOG: install / victim / hold / resume). Arms in FNX_PP_ARMS order.
An arm starts only with the full puzzle deadline left (fnx_quality.puzzles shortens it otherwise), so every arm runs the
same client settings.
Env: FNX_PP_ARMS (comma list of stock|fewest|headroom|both; default stock,fewest,headroom), FNX_PP_MARGIN (headroom
margin tokens, default 65536), FNX_PP_INDEXER_MB (VLLM_SPARSE_INDEXER_MAX_LOGITS_MB in every arm, default 128),
FNX_HK_MASK (keep384_jack.json), FNX_Q_MINUTES (puzzle client deadline, 60).
Local summary: python jobs/fnx_preempt/summarize_preempt.py <download dir> [--baseline <fnx_hostkv download>].
"""
from __future__ import annotations

import json
import os
import time

import fnx_boot as fb
import fnx_lanes as fl

os.environ.setdefault("FNX_Q_MINUTES", "60")
import fnx_quality as fq  # noqa: E402

fq.KEEP = 384
MASK = os.environ.get("FNX_HK_MASK", "keep384_jack.json")
KV = "int4_per_token_head"
HOST = {"ARC2_FNX_EMBED_HOST": "1"}
# A preempted lane re-prefills at up to ~65k context, and the QSA indexer's prefill logits for one chunk then exceed
# what vLLM's short-context startup profile left free (arc2fnx-preempt-1020a's stock arm died of it, 440 MiB, 13 s after
# its 3rd preemption). The cap only splits the indexer's query loop (lossless, as fnx_dp2 / fnx_speed); "" turns it off.
INDEXER_MB = os.environ.get("FNX_PP_INDEXER_MB", "128")
ARMS = {"stock": None, "fewest": "fewest", "headroom": "headroom", "both": "fewest,headroom"}
ORDER = [a for a in os.environ.get("FNX_PP_ARMS", "stock,fewest,headroom").split(",") if a]
MARGIN = os.environ.get("FNX_PP_MARGIN", "65536")
# fnx_quality.puzzles caps the client deadline at (left - 2400 s): start an arm only with the whole deadline left
ARM_NEED = float(os.environ["FNX_Q_MINUTES"]) * 60 + 2400 + 60


def prepare():
    """keep-384 prune + INT4 requant (gdn, qsa, hc_up): (model dir name, server env)."""
    pruned = fq.prune(384, MASK)
    model, env = fl.config_args(384, pruned, "full", True, True, KV)
    if model is None:
        raise RuntimeError("requant failed")
    return model, env


def sched_check() -> bool:
    d = fb.OUT / "sched_check"
    d.mkdir(exist_ok=True)
    rc = fb.run([fb.PY, fb.JOB / "check_preempt_policy.py", d / "check.json"], log=d / "check.log", check=False,
                timeout=1800)
    ok = rc == 0 and "PREEMPT POLICY CHECK OK" in (d / "check.log").read_text(errors="replace")
    fb.event("sched_check", rc=rc, ok=ok, tail=fb.tail(d / "check.log", 12))
    fb.mark("sched_check", rc=rc, ok=ok)
    return ok


def check_ok() -> bool:
    try:
        return bool(json.loads((fb.OUT / "phases" / "sched_check.done").read_text()).get("ok"))
    except (OSError, ValueError):
        return False


def install_info(arm: str) -> dict:
    """The engine core's install record for this arm's server (empty for stock)."""
    f = fb.OUT / f"puzzles_{arm}" / "policy.jsonl"
    recs = [json.loads(x) for x in f.read_text().splitlines() if x.startswith("{")] if f.exists() else []
    inst = [r for r in recs if r.get("event") == "install"]
    want = ARMS[arm]
    ok = not want or bool(inst) and all(
        ("fewest" not in want or r.get("fewest") == "on") and ("headroom" not in want or r.get("margin_blocks"))
        for r in inst)
    return {"ok": ok, "install": inst[:1], "events": {k: sum(r.get("event") == k for r in recs)
                                                      for k in ("victim", "hold", "resume")}}


def arm_env(arm: str, base: dict) -> dict:
    d = fb.OUT / f"puzzles_{arm}"
    d.mkdir(parents=True, exist_ok=True)
    env = {**base, "ARC2_FNX_PREEMPT_LOG": str(d / "preempt.jsonl")}
    if ARMS[arm]:
        env.update(ARC2_FNX_PREEMPT_POLICY=ARMS[arm], ARC2_FNX_PREEMPT_MARGIN=MARGIN,
                   ARC2_FNX_PREEMPT_POLICY_LOG=str(d / "policy.jsonl"))
    return env


def step(name, fn, need=0):
    """Run one phase unless done or out of budget; a failed phase is logged and the job goes on."""
    if fb.done(name):
        return None
    if fb.left() < need:
        fb.event("skip_budget", phase=name, left=round(fb.left()), need=round(need))
        return None
    fb.event("phase_start", phase=name)
    t = time.time()
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001
        fb.event("phase_error", phase=name, error=repr(exc)[:500])
        fb.stop_server()
        return None
    finally:
        fb.event("phase_end", phase=name, seconds=round(time.time() - t))


def main():
    bad = [a for a in ORDER if a not in ARMS]
    if bad:
        raise SystemExit(f"FNX_PP_ARMS: unknown arms {bad}")
    fb.event("start", budget=fb.BUDGET, job="fnx_preempt", mask=MASK, arms=ORDER, margin=MARGIN, indexer_mb=INDEXER_MB)
    results = {"arms": {}}
    try:
        for name, fn in (("env", fb.phase_env), ("dl", fb.phase_dl)):
            if not fb.done(name):
                fb.event("phase_start", phase=name)
                fn()
                fb.event("phase_end", phase=name)
        step("sched_check", sched_check)
        results["sched_check_ok"] = check_ok()
        model, env = prepare()
        base = {**env, **HOST, **({"VLLM_SPARSE_INDEXER_MAX_LOGITS_MB": INDEXER_MB} if INDEXER_MB else {})}
        for arm in ORDER:
            if ARMS[arm] and not results["sched_check_ok"]:
                fb.event("skip_arm", arm=arm, reason="sched_check failed")
                continue
            step(f"puzzles_{arm}", lambda arm=arm: fq.puzzles(arm, model, arm_env(arm, base), KV, 1), need=ARM_NEED)
            if fb.done(f"puzzles_{arm}"):
                results["arms"][arm] = info = install_info(arm)
                fb.event("arm_policy", arm=arm, **info)
    finally:
        fb.stop_server()
        (fb.OUT / "preempt_results.json").write_text(json.dumps(results, indent=1) + "\n")
        fb.event("end", seconds=round(time.time() - fb.T_START), sched_check_ok=results.get("sched_check_ok"),
                 arms={k: v["ok"] for k, v in results["arms"].items()})


if __name__ == "__main__":
    main()
