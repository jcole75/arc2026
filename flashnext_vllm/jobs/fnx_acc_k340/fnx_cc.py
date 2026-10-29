#!/usr/bin/env python3
"""The continue-capped test for Flash-Next: resume a finished accuracy run's capped outputs on the same stack.

Serves one fnx_acc arm (FNX_CC_ARM, default int8: keep-340 DP2 x TP2, INT8 dense + INT4 KV + BF16 indexer) with a
longer context (FNX_CC_MAX_LEN, 131072) so a resumed output can reach FNX_CC_TOTAL (100,000) generated tokens, then
runs continue_capped.py on the bundled run (cc_input/: records.jsonl + the capped outputs' traces). The question is
how many outputs that hit the 65k cap answer correctly given ~35k more tokens; score with score_cc.py after download.
Output: /kaggle/working/cc_<arm>/{records.jsonl, traces/, server.log, summary.json}.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import fnx_acc as A  # noqa: E402  (the accuracy job's arms, prep and fnx_dp2 config)

fb, dp = A.fb, A.dp
ARM = os.environ.get("FNX_CC_ARM", "int8")
MAX_LEN = int(os.environ.get("FNX_CC_MAX_LEN", "131072"))
TOTAL = int(os.environ.get("FNX_CC_TOTAL", "100000"))
LANES = int(os.environ.get("FNX_CC_LANES", "16"))
FORCE = int(os.environ.get("FNX_CC_FORCE", "0"))  # continue_capped --force-answer N (0: off)


def arm_env(spec: dict, d) -> dict:
    """The serving env an fnx_acc arm adds (fnx_acc.arm's rules, minus -pause / -ltk / -hum), so a resume runs on the
    stack that produced the capped outputs (e.g. int8-skip4-fuse-lmh8-hcd-embed-mix, the stack48 arm)."""
    env = {}
    if spec["skip"]:
        env.update(ARC2_FNX_SKIP_EXPERTS=str(spec["skip"]), ARC2_FNX_SKIP_MIN_ROWS="8")
        if spec["skip_topk"]:
            env["ARC2_FNX_SKIP_TOPK"] = str(spec["skip_topk"])
    if spec["hcd"]:
        env["ARC2_FNX_QUANT_HC_DOWN"] = "1"
    if spec["lmh8"]:
        env["ARC2_FNX_QUANT_LM_HEAD"] = "1"
    if spec["embed"]:
        env["ARC2_FNX_EMBED_HOST"] = "1"
    if spec["fuse"]:
        chk = fb.run([fb.PY, fb.JOB / "skipfuse_check.py", d / "skipfuse.json"], log=d / "skipfuse.log",
                     env={**fb.ENV_BASE, "CUDA_VISIBLE_DEVICES": "0"}, check=False, timeout=1800)
        fb.event("skipfuse_check", arm=ARM, rc=chk)
        if chk == 0:
            env.update(ARC2_FNX_SKIP_FUSED="1", ARC2_FNX_SKIP_FUSED_CHECK="50")
    if spec["mix"]:
        env["ARC2_FNX_W8A16"] = "mix"
        if (fb.JOB / "w8a16_configs.json").exists():
            env["ARC2_FNX_W8A16_CONFIG"] = str(fb.JOB / "w8a16_configs.json")
    if any(spec.get(k) for k in ("pause", "ltk", "hum", "rep")):
        raise ValueError(f"fnx_cc: arm {ARM!r} uses an option this job does not serve")
    return env


def run() -> None:
    spec = A.arm_spec(ARM)
    d = fb.OUT / f"cc_{ARM}"
    d.mkdir(exist_ok=True)
    model = A.prep(spec["bits"], spec["hcd"], spec["lmh8"])
    dp.EXTRA_ENV.update(VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="128", ARC2_FNX_PER_LAYER_EXPERTS="1")
    _, env, extra = dp.cfg("dp2_dp")
    per = -(-LANES // 2)
    sizes = sorted({1, 2, 4, 8} & set(range(1, per + 1)) | {per})
    argv = fb.fnx_server_argv(fb.MODELS / model, dp.PORT, LANES, dp.batch_of("dp2_dp"), dp.LANES_UTIL, sizes,
                              A.KV_DTYPE[spec["kv"]], extra_args=extra, dp=2, max_len=MAX_LEN)
    if spec["ssm32"]:
        argv[argv.index("--mamba-ssm-cache-dtype") + 1] = "float32"
    server_env = {"VLLM_PLE_CPU_OFFLOAD": "1", "OMP_NUM_THREADS": "4", **env, **dp.EXTRA_ENV, **arm_env(spec, d)}
    if spec["kv"] == "bf16kv":
        server_env.pop("ARC2_FNX_QSA_FP8KV", None)
    ready = fb.start_server(argv, d / "server.log", env_extra=server_env, port=dp.PORT)
    summary = {"arm": ARM, "model": model, "max_model_len": MAX_LEN, "total_tokens": TOTAL, "lanes": LANES,
               "force_answer": FORCE, "server_env": server_env,
               "server_ready_seconds": ready, "argv": " ".join(map(str, argv[1:]))}
    summary.update(fb.server_facts(d / "server.log", d / "server_facts.txt"))
    if not ready:
        fb.stop_server()
        (d / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        fb.mark(f"cc_{ARM}", ok=False, reason="server")
        return
    cmd = [sys.executable, "-u", fb.JOB / "continue_capped.py", "--run", fb.JOB / "cc_input", "--out", d,
           "--base-url", dp.BASE, "--model", "fnx", "--max-model-len", MAX_LEN, "--total-tokens", TOTAL,
           "--concurrency", LANES] + (["--force-answer", FORCE] if FORCE else [])
    sampler = fb.vllm_metrics.Sampler(dp.BASE, d / "metrics.jsonl")
    sampler.start()
    t0 = time.time()
    fb.event("cc_start", arm=ARM, max_len=MAX_LEN, total=TOTAL)
    with open(d / "cc.log", "a") as fh:
        rc = subprocess.run(list(map(str, cmd)), stdout=fh, stderr=subprocess.STDOUT, env=fb.ENV_BASE,
                            cwd=fb.JOB).returncode
    sampler.stop()
    fb.stop_server()
    rows = [json.loads(l) for l in (d / "records.jsonl").read_text().splitlines() if l.strip()] \
        if (d / "records.jsonl").exists() else []
    summary.update(rc=rc, seconds=round(time.time() - t0), resumed=len(rows),
                   finish={k: sum(1 for r in rows if r.get("finish") == k) for k in {r.get("finish") for r in rows}},
                   parsed=sum(1 for r in rows if r.get("parsed")),
                   continued_tokens=sum(r.get("continued_tokens") or 0 for r in rows),
                   whole_run=fb.vllm_metrics.window(sampler.samples, t0 + 30, time.time()))
    (d / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    fb.event("cc_done", arm=ARM, resumed=len(rows), parsed=summary["parsed"], finish=summary["finish"], rc=rc)
    fb.mark(f"cc_{ARM}", ok=bool(rows))


def main():
    fb.event("start", budget=fb.BUDGET, job="fnx_cc", arm=ARM, max_len=MAX_LEN, total=TOTAL)
    try:
        for name, fn in (("env", fb.phase_env), ("dl", fb.phase_dl)):
            if not fb.done(name):
                fb.event("phase_start", phase=name)
                fn()
                fb.event("phase_end", phase=name)
        dp.phase_entry()
        dp.set_keep(340, "keep340_tau.json", True)
        if not fb.done(f"cc_{ARM}"):
            fb.event("phase_start", phase=f"cc_{ARM}")
            run()
            fb.event("phase_end", phase=f"cc_{ARM}")
    finally:
        fb.stop_server()
        fb.event("end", seconds=round(time.time() - fb.T_START))


if __name__ == "__main__":
    main()
