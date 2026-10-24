#!/usr/bin/env python3
"""Flash-Next ARC accuracy on one 4x L4 box: our fastest serving config, Jack's client, full traces.

Why: Jack's fnxacc-001 (21-Oct) ran our INT4 stack (keep-384, TP4) at 538 tok/s and got 27 of 30 requests at the 65k
cap, 1 parsed, 0 solved, where the GH200 Flash-Next stacks solve 16-18 of the same 30. This box reruns that test on the
config FLASHNEXT-START-HERE publishes (keep-340 DP2; Jack's own fnx_acc job is keep-384 only), on Jack's panel, and
keeps every trace so we can read where the reasoning goes wrong.

Arms (FNX_ACC_ARMS, in order, default "int4"): the dense precision, then optional modifiers joined by "-":
  int4  keep-340 uneven (keep340_tau.json), INT4 dense/QSA/HC-up (requant_dense --bits 4 --clip), INT4 KV + BF16
        indexer, DP2 x TP2 + EP4 (dp_tp_moe dp), util 0.96, chunk 4096 per engine: the 536.2 tok/s / 34-lane config.
        On Jack's panel: 0/30 (his keep-384 fnxacc-001).
  int8  the same with INT8 dense/QSA/HC-up: 12/30 at 448 tok/s, 12 cap-outs (21-Oct).
  -fp8kv   FP8 KV (fp8_e4m3) instead of INT4: about half INT4's pool, 16 lanes by default (FNX_ACC_LANES_FP8KV).
  -bf16kv  bf16 KV (QSA plugin off): about a quarter of the pool, 10 lanes (FNX_ACC_LANES_BF16KV); at 16 lanes Jack's
           keep-384 arm thrashed. His BF16-dense A/B: INT4 KV 6 cap-outs / 4 solved vs bf16 KV 3 / 8.
  -ssm32   --mamba-ssm-cache-dtype float32 instead of bfloat16.
  -hum     --moe-backend humming instead of marlin (vLLM 0.30 ships humming-kernels; the NVRTC builtins dir goes on
           LD_LIBRARY_PATH as for the INT3 arm). On SGLang the same kernels ran 384 tok/s vs Marlin's 177 (Jack).
  e.g. FNX_ACC_ARMS=int8-fp8kv-ssm32,int8-hum
Client: Jack's scripts/direct_arm.py, unchanged, with the flags of his fnx_acc job (flashnext_vllm/jobs/fnx_acc,
15d90aa0): xhigh, --max-tokens 65536, --attempts 1, --chain-tests, --context-tokens 81920, --seed-base 20261021,
--save-traces, --resume.
Panel (FNX_ACC_PANEL): targets30 (default) = his targets30.json, the 30 smallest eval120 outputs behind the 0/30
(GH200 references 16-18/30); holdout30 = every output of data/arc2_holdout30_task_ids.json (30 tasks, 50 outputs).
No solutions go to the box; score_acc.py scores the download.
Env: FNX_ACC_ARMS, FNX_ACC_PANEL, FNX_ACC_MINUTES (stop launching new requests after this, per arm; 120),
FNX_ACC_LANES (box total max-num-seqs, 34), FNX_ACC_CONCURRENCY (client chains in flight, 30).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time

os.environ.setdefault("FNX_DP2_INDEXER", "bf16")  # INT4 KV + the FP8 indexer corrupts mixed-length prefills
import fnx_dp2 as dp  # noqa: E402  (also routes fb.fnx_server_argv through fnx_dp2's single --engram-config)

fb = dp.fb
ARMS = [a for a in os.environ.get("FNX_ACC_ARMS", "int4").split(",") if a]
MINUTES = float(os.environ.get("FNX_ACC_MINUTES", "120"))
LANES = int(os.environ.get("FNX_ACC_LANES", "34"))
CONCURRENCY = int(os.environ.get("FNX_ACC_CONCURRENCY", "30"))
PANEL = os.environ.get("FNX_ACC_PANEL", "targets30")
MAX_LEN = int(os.environ.get("FNX_ACC_MAX_LEN", "98304"))  # server; the client keeps Jack's 81920 context budget
CAP = int(os.environ.get("FNX_ACC_CAP", "65536"))  # client --max-tokens (Jack 10-23: cap test)
CONTEXT = int(os.environ.get("FNX_ACC_CONTEXT", "81920"))  # client --context-tokens; must fit CAP + prompt
KV_DTYPE = {"int4kv": dp.KV, "fp8kv": "fp8_e4m3", "bf16kv": "auto"}
KV_LANES = {"int4kv": LANES, "fp8kv": 16, "bf16kv": 10}   # box total; the pool shrinks ~2x (FP8) / ~4x (bf16)


def arm_spec(name: str) -> dict:
    """'int8-fp8kv-ssm32' -> dense bits, KV kind, lanes, float32 Mamba state?, humming MoE?"""
    head, *mods = name.split("-")
    bad = set(mods) - {"fp8kv", "bf16kv", "ssm32", "hum"}
    if head not in ("int4", "int8") or bad or {"fp8kv", "bf16kv"} <= set(mods):
        raise ValueError(f"arm {name!r}: int4|int8, then any of -fp8kv|-bf16kv, -ssm32, -hum")
    kv = "bf16kv" if "bf16kv" in mods else "fp8kv" if "fp8kv" in mods else "int4kv"
    lanes = int(os.environ.get(f"FNX_ACC_LANES_{kv.upper()}", KV_LANES[kv]))
    return {"bits": int(head[3:]), "kv": kv, "lanes": lanes, "ssm32": "ssm32" in mods, "hum": "hum" in mods}


def quant_dir(bits: int) -> str:
    return dp.QUANT if bits == 4 else dp.QUANT.replace("_q4", "_q8")


def prep(bits: int) -> str:
    """Pruned keep-340 plus dense requant at `bits`. INT4 comes from fnx_dp2's own prep (same receipts and markers)."""
    if not (fb.done(dp.prep_marker()) and (fb.MODELS / dp.QUANT / "REQUANT_RECEIPT.json").exists()):
        dp.phase_prep()
    out = quant_dir(bits)
    if bits != 4 and not (fb.MODELS / out / "REQUANT_RECEIPT.json").exists():
        d = fb.OUT / "prep"
        t = time.time()
        rc = fb.run([fb.PY, fb.JOB / "requant_dense.py", fb.MODELS / dp.PRUNED, fb.MODELS / out, "--bits", bits,
                     "--modules", dp.DENSE, "--clip"], log=d / f"requant_{out}.log", check=False, timeout=3600)
        fb.event("requant", keep=dp.KEEP, bits=bits, rc=rc, seconds=round(time.time() - t))
        if not (fb.MODELS / out / "REQUANT_RECEIPT.json").exists():
            raise RuntimeError(f"requant --bits {bits} failed")
    return out


VARIANTS = os.environ.get("FNX_ACC_VARIANTS")  # harness search (Jack 10-24): h_<variants>.json in the bundle


def targets() -> list:
    if PANEL.endswith(".json"):  # a harness-search panel shipped in the bundle (h_panel_rN.json)
        return json.loads((fb.JOB / PANEL).read_text())
    if PANEL == "targets30":
        return json.loads((fb.JOB / "targets30.json").read_text())
    ch = json.loads((fb.JOB / "arc-agi-2_evaluation_challenges.json").read_text())
    if PANEL == "eval120":  # every public eval output (120 tasks, 172 outputs): keeps 48-64 lanes full
        return [[t, i] for t in sorted(ch) for i in range(len(ch[t]["test"]))]
    ids = json.loads((fb.JOB / "arc2_holdout30_task_ids.json").read_text())["task_ids"]
    return [[t, i] for t in ids for i in range(len(ch[t]["test"]))]


def arm(name: str) -> None:
    spec = arm_spec(name)
    bits, lanes = spec["bits"], spec["lanes"]
    d = fb.OUT / f"acc_{name}"
    d.mkdir(exist_ok=True)
    model = prep(bits)
    dp.EXTRA_ENV.update(VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="128", ARC2_FNX_PER_LAYER_EXPERTS="1")
    _, env, extra = dp.cfg("dp2_dp")
    per = -(-lanes // 2)
    sizes = sorted({1, 2, 4, 8, 12, 16} & set(range(1, per + 1)) | {max(1, per - 1), per})
    argv = fb.fnx_server_argv(fb.MODELS / model, dp.PORT, lanes, dp.batch_of("dp2_dp"), dp.LANES_UTIL, sizes,
                              KV_DTYPE[spec["kv"]], extra_args=extra, dp=2, max_len=MAX_LEN)
    server_env = {"VLLM_PLE_CPU_OFFLOAD": "1", "OMP_NUM_THREADS": "4", **env, **dp.EXTRA_ENV}
    if spec["kv"] == "bf16kv":
        server_env.pop("ARC2_FNX_QSA_FP8KV", None)   # bf16 KV in the QSA layers too, as Jack's bf16kv arms
    if spec["ssm32"]:
        argv[argv.index("--mamba-ssm-cache-dtype") + 1] = "float32"
    if spec["hum"]:
        argv[argv.index("--moe-backend") + 1] = "humming"
        nv = dp.nvrtc_env()
        fb.event("nvrtc", arm=name, ok=nv.pop("_NVRTC_OK", None))
        server_env.update(nv)
    ready = fb.start_server(argv, d / "server.log", env_extra=server_env, port=dp.PORT)
    summary = {"arm": name, "panel": PANEL, "model": model, "dense_bits": bits, "kv": KV_DTYPE[spec["kv"]],
               "mamba_ssm": "float32" if spec["ssm32"] else "bfloat16", "moe": "humming" if spec["hum"] else "marlin",
               "lanes": lanes, "graph_sizes_per_engine": sizes,
               "max_model_len": MAX_LEN, "indexer": "fp8" if dp.attn_args() else "bf16", "server_ready_seconds": ready,
               "argv": " ".join(map(str, argv[1:])),
               "extra_env": {k: v for k, v in server_env.items() if k.startswith(("VLLM_", "ARC2_"))}}
    summary.update(fb.server_facts(d / "server.log", d / "server_facts.txt"))
    if not ready:
        fb.stop_server()
        (d / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        fb.mark(f"acc_{name}", ok=False, reason="server")
        return
    fb.smoke(dp.BASE, d / "smoke.json")
    tg = d / "targets.json"
    tg.write_text(json.dumps(targets()) + "\n")
    secs = int(min(MINUTES * 60, fb.left() - 900))
    cmd = [sys.executable, "-u", fb.JOB / "direct_arm.py", "--challenges", fb.JOB / "arc-agi-2_evaluation_challenges.json",
           "--out", d / "client", "--targets", tg, "--base-url", dp.BASE, "--model", "fnx", "--effort", "xhigh",
           "--max-tokens", CAP, "--attempts", 1, "--concurrency", min(CONCURRENCY, lanes), "--seed-base", 20261021,
           "--template", fb.JOB / "arcprize_system_prompt.txt", "--deadline-seconds", secs,
           "--hard-deadline-seconds", secs + 900, "--stream-tokens-per-second", "0.0", "--min-useful-tokens", 49152,
           "--chain-tests", "--context-tokens", CONTEXT, "--save-traces", "--resume"]
    sampler = fb.vllm_metrics.Sampler(dp.BASE, d / "metrics.jsonl")
    sampler.start()
    t0 = time.time()
    fb.event("client_start", arm=name, outputs=len(targets()), deadline_seconds=secs)
    if VARIANTS:  # one client per harness variant, all at once on the same server, same seed and panel
        variants = json.loads((fb.JOB / VARIANTS).read_text())
        procs = []
        for v in variants:
            vc = list(cmd)
            vc[vc.index("--out") + 1] = d / f"v_{v['name']}"
            vc[vc.index("--template") + 1] = fb.JOB / ("h_" + v["template"])
            vc[vc.index("--concurrency") + 1] = len(targets())
            vc += v.get("args", [])
            procs.append(subprocess.Popen(list(map(str, vc)), stdout=open(d / f"client_{v['name']}.log", "a"),
                                          stderr=subprocess.STDOUT, env=fb.ENV_BASE))
        fb.event("variants_start", n=len(variants), outputs=len(targets()))
        for pr in procs:
            try:
                pr.wait(timeout=max(60, secs + 960 - (time.time() - t0)))
            except subprocess.TimeoutExpired:
                pr.kill()
        rc = max(pr.returncode or 0 for pr in procs)
    else:
        with open(d / "client.log", "a") as fh:
            rc = subprocess.run(list(map(str, cmd)), stdout=fh, stderr=subprocess.STDOUT, env=fb.ENV_BASE).returncode
    t1 = time.time()
    sampler.stop()
    summary["server_alive_at_end"] = fb.SERVER.get("p") is not None and fb.SERVER["p"].poll() is None
    fb.stop_server()
    rows = []
    for recs in (d.glob("v_*/records.jsonl") if VARIANTS else [d / "client" / "records.jsonl"]):
        if recs.exists():
            rows += [json.loads(l) for l in recs.read_text().splitlines() if l.strip()]
    summary.update(client_rc=rc, client_seconds=round(t1 - t0), whole_run=fb.vllm_metrics.window(sampler.samples,
                   t0 + 60, t1), records=len(rows),
                   completion_tokens=sum((r.get("usage") or {}).get("completion_tokens") or 0 for r in rows),
                   finish_counts={k: sum(1 for r in rows if r.get("finish") == k) for k in ("stop", "length")},
                   parsed=sum(1 for r in rows if r.get("parsed")))
    (d / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    fb.event("arm_done", arm=name, records=len(rows), parsed=summary["parsed"], finish=summary["finish_counts"],
             gen_tok_s=summary["whole_run"].get("gen_tok_s"), rc=rc)
    fb.mark(f"acc_{name}", ok=bool(rows))


def main():
    fb.event("start", budget=fb.BUDGET, job="fnx_acc_k340", arms=ARMS, panel=PANEL, minutes=MINUTES, lanes=LANES)
    try:
        for name, fn in (("env", fb.phase_env), ("dl", fb.phase_dl)):
            if not fb.done(name):
                fb.event("phase_start", phase=name)
                fn()
                fb.event("phase_end", phase=name)
        dp.phase_entry()
        # FNX_K340_KEEP / FNX_K340_MASK (Jack 10-23): another uneven mask on the same stack, e.g. 320 + keep320_reapsum_tau.json
        dp.set_keep(int(os.environ.get("FNX_K340_KEEP", "340")), os.environ.get("FNX_K340_MASK", "keep340_tau.json"), True)
        for name in ARMS:
            if fb.done(f"acc_{name}"):
                fb.event("skip_done", phase=f"acc_{name}")
                continue
            if fb.left() < 1800:
                fb.event("skip_budget", phase=f"acc_{name}", left=round(fb.left()))
                continue
            t = time.time()
            fb.event("phase_start", phase=f"acc_{name}")
            try:
                arm(name)
            except Exception as exc:  # noqa: BLE001 - the next arm still runs
                fb.event("phase_error", phase=f"acc_{name}", error=repr(exc)[:500])
                fb.stop_server()
            fb.event("phase_end", phase=f"acc_{name}", seconds=round(time.time() - t))
    finally:
        fb.stop_server()
        fb.event("end", seconds=round(time.time() - fb.T_START))


if __name__ == "__main__":
    main()
