#!/usr/bin/env python3
"""Accuracy of Son's INT4 Flash-Next stack on 4x L4 (arc2-jobs box): keep-384 (Jack's prune25 mask), DP2 x TP2 + EP4,
INT4 dense / QSA / HC-up, INT4 KV with the BF16 indexer cache (the corruption-safe footing), served by stock vLLM 0.30
through fnx_dp2's helpers, then our direct client on eval120 at the 64k cap (xhigh, one attempt, chain-tests) for the
rest of the budget.  Question: does this stack hold the GH200 prune25 rate (42-45 solved of the 86 half-panel outputs,
~53/172 at 64k)?  Phases env / dl / prep reuse fnx_dp2 (resumable markers under /kaggle/working); the client resumes
from its own checkpoint (--resume).  Results: /kaggle/working/acc/direct/{records.jsonl,submission.json}, score.json.
Env: FNX_ACC_LANES (30), FNX_ACC_CAP (65536), FNX_ACC_CONTEXT (81920), FNX_ACC_SEED (20261021), BUDGET_SECONDS,
FNX_ACC_CHALLENGES / FNX_ACC_SOLUTIONS (job file names; default the ARC-2 eval set).
"""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/kaggle/input/job")
os.environ.setdefault("FNX_DP2_KEEP", "384")
os.environ.setdefault("FNX_DP2_MASK", "keep384_jack.json")
os.environ.setdefault("FNX_DP2_INDEXER", "bf16")
os.environ.setdefault("FNX_DP2_MODES", "dp")
import fnx_boot as fb  # noqa: E402
import fnx_dp2 as d
import gcs_cache as gc  # noqa: E402

LANES = int(os.environ.get("FNX_ACC_LANES", "30"))
# v2 (10-21): fnxacc-001 on Son's stack as published gave 27/30 'length', 0 solved on the 30 smallest eval120 outputs
# where the GH200 Flash-Next runs (NVFP4/BF16 stacks) gave 28-30 'stop' and 16-18 solved.  Arms isolate the cause:
# the bf16 Mamba/GDN state cache (our 27B needs float32 ssm) and the INT4 KV.  Each arm serves the same prepped model.
# fnxacc-003 (10-21 06:00): float32 state + bf16 KV still gave 10/12 'length', 0 solved -> neither the state dtype
# nor the INT4 KV is the cause; next suspect is the INT4 dense requant (Son: top-20 KL 0.126 vs BF16).  "pruned"
# arms serve the pruned hybrid with its BF16 dense (no requant_dense), everything else as the stock stack.
ARMS = {"ssm32": ("int4_per_token_head", ["--mamba-ssm-cache-dtype", "float32"], None),
        "ssm32_bf16kv": ("auto", ["--mamba-ssm-cache-dtype", "float32"], None),
        "bf16kv": ("auto", [], None),
        "stock": ("int4_per_token_head", [], None),
        "pruned_bf16dense": ("int4_per_token_head", [], "PRUNED"),
        "pruned_bf16dense_bf16kv": ("auto", ["--mamba-ssm-cache-dtype", "float32"], "PRUNED"),
        # INT8 dense (Son: top-20 KL 0.0056 vs BF16, -13.6% speed): the middle ground if INT4 dense is the culprit
        "int8dense_int4kv": ("int4_per_token_head", [], "QUANT8"),
        "int8dense_bf16kv": ("auto", ["--mamba-ssm-cache-dtype", "float32"], "QUANT8"),
        # FP8 (e4m3) QSA main K/V via Son's plugin (ARC2_FNX_QSA_FP8KV=1 is in BASE_ENV; boot-checked 10-16 as fnx104fp8):
        # ~870k KV tokens on L4 TP4 vs 462k with bf16 -> ~20 resident lanes (research note 10-21 22:51). Untested for
        # accuracy before 10-22; INT4 KV cost 6 solves, bf16 is the reference.
        "int8dense_fp8kv": ("fp8_e4m3", ["--mamba-ssm-cache-dtype", "float32"], "QUANT8"),
        # FULL: serve the downloaded checkpoint as is (no prune, no requant): bf16 full models such as
        # bottlecapai/ThinkingCap-Qwen3.8-Flash-Next on a 4x RTX PRO 6000 box (set FNX_ACC_REPO / FNX_ACC_REV).
        "full_bf16_fp8kv": ("fp8_e4m3", ["--mamba-ssm-cache-dtype", "float32"], "FULL"),
        # Qwen's own checkpoint (FNX_ACC_REPO, e.g. Qwen/Qwen3.8-Flash-Next-FP8) with an unquantized (BF16) KV cache:
        # the non-quantized reference bench (Lattice 10-28)
        "full_bf16kv": ("auto", ["--mamba-ssm-cache-dtype", "float32"], "FULL"),
        # MTP speculative decoding (vLLM 0.30 has qwen4_exp_mtp; the pruned dir keeps the mtp.* tensors untouched, all 512
        # MTP experts). SGLang MTP-3 doubled per-lane speed on 10-17 but the box was lane-starved then; with FP8 KV
        # (20 lanes) the two may stack. Set FNX_ACC_SPEC_MULT=3 so CUDA-graph sizes cover lanes x (1 + 2 draft tokens).
        "int8dense_fp8kv_mtp2": ("fp8_e4m3", ["--mamba-ssm-cache-dtype", "float32", "--speculative-config",
                                 '{"method": "qwen4_exp_mtp", "num_speculative_tokens": 2}'], "QUANT8"),
        # vLLM blog 10-21: Humming kernels ship with vLLM >= 0.29 (--moe-backend humming / --linear-backend humming);
        # on SGLang humming int3 experts ran 384 tok/s vs Marlin int4 177 (fnxw3-004). Same accuracy question, faster MoE.
        "bf16dense_bf16kv_hum": ("auto", ["--mamba-ssm-cache-dtype", "float32", "--moe-backend", "humming"], "PRUNED"),
        "int8dense_bf16kv_hum": ("auto", ["--mamba-ssm-cache-dtype", "float32", "--moe-backend", "humming"], "QUANT8"),
        "int8dense_int4kv_hum": ("int4_per_token_head", ["--moe-backend", "humming"], "QUANT8"),
        # FN RL serving checks (10-25, rl_check.py instead of the client): BF16 dense (weight sync copies BF16 tensors), sleep mode,
        # the weight-sync worker extension; VLLM_SERVER_DEV_MODE=1 exposes /sleep, /wake_up and /collective_rpc
        "rlcheck": ("fp8_e4m3", ["--mamba-ssm-cache-dtype", "float32", "--enable-sleep-mode",
                                 "--worker-extension-cls", "arc2_fnx_plugins.weight_sync.ArcWeightSync"], "PRUNED"),
        # FN RL on one box (10-26, keep192 training fix): the rlcheck server, then router_kd/fn_rl.py against it on the same GPU
        # (the server sleeps while the trainer runs); resumable from acc/rltrain/rl after a preemption
        "rltrain": ("fp8_e4m3", ["--mamba-ssm-cache-dtype", "float32", "--enable-sleep-mode",
                                 "--worker-extension-cls", "arc2_fnx_plugins.weight_sync.ArcWeightSync"], "PRUNED")}
ARM_ORDER = [a for a in os.environ.get("FNX_ACC_ARMS", "ssm32,ssm32_bf16kv").split(",") if a]
WINDOW = int(os.environ.get("FNX_ACC_WINDOW", "2700"))
TARGETS = fb.JOB / os.environ.get("FNX_ACC_TARGETS", "targets30.json")  # harness search: h_panel_rN.json
VARIANTS = os.environ.get("FNX_ACC_VARIANTS")  # harness search (Jack 10-24): h_variants_rN.json, one client per variant
CAP = int(os.environ.get("FNX_ACC_CAP", "65536"))
CONTEXT = int(os.environ.get("FNX_ACC_CONTEXT", "81920"))
# FNX_ACC_MAX_LEN: server --max-model-len (fnx_server_argv default 98,304); the repair pilot carries resumed 64k first
# passes plus a 36k repair turn and needs 131,072
MAX_LEN = int(os.environ.get("FNX_ACC_MAX_LEN", "98304"))
SEED = os.environ.get("FNX_ACC_SEED", "20261021")
# difficulty screen (Jack 10-25: SFT/RL pool of moderate puzzles by solve rate): any challenges/solutions pair in the job
CHALLENGES = fb.JOB / os.environ.get("FNX_ACC_CHALLENGES", "eval120_challenges.json")
SOLUTIONS = fb.JOB / os.environ.get("FNX_ACC_SOLUTIONS", "eval_solutions.json")
OUT = fb.OUT / "acc"
HARNESS = os.environ.get("FNX_ACC_HARNESS", "direct_arm.py")  # idea farm (10-28): the r64 farm harness copy
STRIP = set(json.loads(os.environ.get("FNX_ACC_STRIP", "[]")))  # base-client flags dropped for every client (farm: --resume)
NO_RESUME = {"--augment", "--color-perm", "--two-answers", "--joint-tests", "--rule-transfer", "--hint-file", "--repair-on-eos"}


def score(direct: Path) -> dict:
    sol = json.loads(SOLUTIONS.read_text())
    recs = [json.loads(l) for l in (direct / "records.jsonl").read_text().splitlines() if l.strip()] \
        if (direct / "records.jsonl").exists() else []
    sub = json.loads((direct / "submission.json").read_text()) if (direct / "submission.json").exists() else {}
    answered = solved = 0
    for t, outs in sub.items():
        for i, o in enumerate(outs):
            if o.get("attempt_1") == [[0]] and o.get("attempt_2") == [[0]]:
                continue
            answered += 1
            solved += o.get("attempt_1") == sol[t][i] or o.get("attempt_2") == sol[t][i]
    fin = {}
    for r in recs:
        fin[r.get("finish")] = fin.get(r.get("finish"), 0) + 1
    comp = sum((r.get("usage") or {}).get("completion_tokens", 0) or 0 for r in recs)
    return {"records": len(recs), "finish": fin, "answered_outputs": answered, "solved": solved,
            "completion_tokens": comp}


def run_arm(arm):
    kv, arm_extra, model_kind = ARMS[arm]
    model_dir = (fb.MODELS / "hybrid" if model_kind == "FULL" else
                 fb.MODELS / (d.PRUNED if model_kind == "PRUNED" else d.QUANT + "8" if model_kind == "QUANT8" else d.QUANT))
    if model_kind == "QUANT8" and not (model_dir / "REQUANT_RECEIPT.json").exists():
        t = time.time()
        rc = fb.run([fb.PY, fb.JOB / "requant_dense.py", fb.MODELS / d.PRUNED, model_dir, "--bits", 8,
                     "--modules", d.DENSE, "--clip"], log=OUT / f"requant8_{arm}.log", check=False, timeout=3600)
        fb.event("requant8", rc=rc, seconds=round(time.time() - t))
        if not (model_dir / "REQUANT_RECEIPT.json").exists():
            fb.event("arm_server_failed", arm=arm, reason="requant8")
            return
    if model_kind == "QUANT8" and os.environ.get("FNX_GCS_PUSH") == "1" and not (model_dir / gc.MANIFEST).exists():
        if gc.push(d.QUANT + "8", model_dir, event=fb.event):
            (model_dir / gc.MANIFEST).write_text("pushed\n")
    if os.environ.get("FNX_PLE_BF16") == "1":  # PLE precision A/B (25 Oct): BF16 n-gram table instead of the hybrid's FP8
        import ple_bf16_swap as pbs
        if not (model_dir / pbs.MARK).exists():
            t = time.time()
            bf16 = fb.MODELS / "ple_bf16"
            try:
                bidx = pbs.download("Qwen/Qwen3.8-Flash-Next", None, bf16, log=lambda m: fb.event("ple_bf16", note=str(m)[:200]))
                rec = pbs.swap(model_dir, bf16, bidx, log=lambda m: fb.event("ple_bf16", note=str(m)[:200]))
                fb.event("ple_bf16_swapped", seconds=round(time.time() - t), moved=rec["moved"], files=len(rec["bf16_files"]))
            except SystemExit as exc:
                fb.event("arm_server_failed", arm=arm, reason=f"ple_bf16: {exc}")
                return
    out = OUT / arm
    if (out / "score.json").exists():
        fb.event("arm_done_before", arm=arm)
        return
    out.mkdir(parents=True, exist_ok=True)
    tp = int(os.environ.get("FNX_ACC_TP", "0"))  # 0: DP2xTP2+EP4 on 4x L4; 4: TP4+EP4 (the Kaggle fast-load layout); 1: one big GPU
    if tp in (1, 4):
        dp, env, extra = 1, dict(d.BASE_ENV), d.attn_args()
    else:
        dp, env, extra = d.cfg("dp2_dp")
    if os.environ.get("FNX_PLE_BF16") == "1":
        env["ARC2_FNX_PLE_BF16"] = "1"
    per = -(-LANES // dp)
    sizes = sorted({1, 2, 4, 8, 12, per - 2, per - 1, per, per + 1, per + 2})
    mult = int(os.environ.get("FNX_ACC_SPEC_MULT", "1"))  # speculative decoding: tokens per step = lanes x (1 + k)
    if mult > 1:
        sizes = sorted(set(sizes) | {min(x * mult, 512) for x in sizes})
    # TP4 on L4 with INT8 dense: 8192 batched tokens OOMs in vLLM's memory profiling (fnxov-002, marlin_gemm workspace);
    # 4096 is also the Kaggle entry's prefill chunk under bf16 KV
    batch = d.DP2_BATCH if dp > 1 else (4096 if tp == 4 else 8192)
    # fnxacc-020 (humming, INT8 dense, TP4+EP4, L4): weights 13.9 GiB/rank (same as Marlin) but the profiling forward at
    # 4096 batched tokens reached 21.3 GiB allocated -> OOM. Humming's MoE workspace scales with the batched-token
    # count, so FNX_ACC_BATCH lets an arm trade prefill chunk size for fit (1024 / 2048 on L4).
    batch = int(os.environ.get("FNX_ACC_BATCH", batch))
    # FNX_ACC_SERVER_ARGS: JSON list of extra vLLM flags, e.g. the repair pilot's tool parser and a --reasoning-config
    # whose reasoning_end_str (Qwen's stop sentence + </think>) is forced when a request's thinking_token_budget runs out
    server_args = [str(x) for x in json.loads(os.environ.get("FNX_ACC_SERVER_ARGS", "[]"))]
    # FNX_ACC_REASONING_CONFIG=1: the Kaggle stacks' config (fb.REASONING_CONFIG) on every arm of the box; off by default
    reasoning = os.environ.get("FNX_ACC_REASONING_CONFIG") == "1"
    if reasoning and "--reasoning-config" in arm_extra + server_args:
        sys.exit("FNX_ACC_REASONING_CONFIG=1 and a --reasoning-config in FNX_ACC_SERVER_ARGS / the arm: pick one")
    argv = fb.fnx_server_argv(model_dir, d.PORT, LANES, batch, d.LANES_UTIL, sizes, kv,
                              extra_args=extra + arm_extra + server_args, dp=dp, max_len=MAX_LEN,
                              reasoning_config=reasoning)
    argv = [str(x) for x in argv]
    if "--moe-backend" in arm_extra:  # the arm's backend replaces fnx_server_argv's hardcoded marlin
        i = argv.index("--moe-backend")
        del argv[i:i + 2]
    if model_kind == "FULL":  # unquantized experts: no Marlin (vLLM picks its bf16 MoE kernel), no quantized-HC plugin
        if "--moe-backend" in argv:
            i = argv.index("--moe-backend")
            del argv[i:i + 2]
        env.pop("ARC2_FNX_QUANT_HC", None)
        if kv == "auto":  # BF16 KV: the FP8 QSA main-KV plugin must stay off
            env.pop("ARC2_FNX_QSA_FP8KV", None)
    if "mtp" in arm and "--moe-backend" in argv:
        # fnxacc-032: the MTP draft layer's experts are the checkpoint's untouched bf16 tensors; a global
        # --moe-backend marlin aborts with "not supported for unquantized MoE". Let vLLM choose per layer
        # (Marlin for the INT4 main experts, its bf16 kernel for the draft).
        i = argv.index("--moe-backend")
        del argv[i:i + 2]
    if tp == 1:  # fnx_server_argv hardcodes TP4 for dp=1; one GPU serves the whole model (no expert parallelism)
        argv = [str(x) for x in argv]
        argv[argv.index("--tensor-parallel-size") + 1] = "1"
        argv.remove("--enable-expert-parallel")
        # fnxacc-007 on the RTX PRO 6000 (sm120): the warmup's FlashInfer sampler raised "FlashInfer requires GPUs with
        # sm75 or higher" (the bundled flashinfer does not know sm120). Keep FlashInfer out of the sampler there.
        d.EXTRA_ENV["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    server_env = {"VLLM_PLE_CPU_OFFLOAD": "1", "OMP_NUM_THREADS": "4", **env, **d.EXTRA_ENV}
    if arm in ("rlcheck", "rltrain"):
        server_env["VLLM_SERVER_DEV_MODE"] = "1"
    if arm == "rltrain":   # leave room for the trainer's CUDA context + LoRA/optimizer when the server wakes
        argv[argv.index("--gpu-memory-utilization") + 1] = os.environ.get("FNX_RL_UTIL", "0.85")
        if os.environ.get("FNX_RL_PLE_REGISTER") == "1":   # exact-size PLE pinning (needs FNX_BOOT_FNX_LOAD=1): ~17 GB host RAM at TP1
            server_env["ARC2_FNX_PLE_REGISTER"] = "1"
    if "--moe-backend" in arm_extra and "humming" in arm_extra:
        # fnxacc-0010: humming's NVRTC JIT died with "failed to open libnvrtc-builtins.so.13.0" in the plain
        # vllm==0.30.0 venv. humming-kernels[cu13] pulls the nvrtc runtime (+builtins); put every pip CUDA lib dir on
        # the loader path for the server processes.
        site = subprocess.run([str(fb.PY), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                              capture_output=True, text=True, check=True).stdout.strip()
        marker = Path(site) / ".humming_cu13_installed"
        if not marker.exists():
            rc = fb.run([sys.executable, "-m", "uv", "pip", "install", "--python", fb.PY, "humming-kernels[cu13]"],
                        log=OUT / "pip_humming_cu13.log", check=False, timeout=1800)
            fb.event("humming_cu13_install", rc=rc)
            if rc == 0:
                marker.write_text("ok")
        libdirs = sorted(str(p) for p in Path(site).glob("nvidia/*/lib")) + sorted(str(p) for p in Path(site).glob("nvidia/cu13/lib"))
        server_env["LD_LIBRARY_PATH"] = ":".join(libdirs + [os.environ.get("LD_LIBRARY_PATH", "")])
        fb.event("humming_env", libdirs=len(libdirs))
    if model_kind == "PRUNED":  # no requantized HC-up to serve; the QSA KV plugin stays only for the INT4 KV cache
        server_env.pop("ARC2_FNX_QUANT_HC", None)
        if kv == "auto":
            server_env.pop("ARC2_FNX_QSA_FP8KV", None)
    fb.facts(out, "before")
    ready = fb.start_server(argv, out / "server.log", env_extra=server_env, port=d.PORT)
    summary = {"arm": arm, "kv": kv, "arm_extra": arm_extra, "model": str(model_dir), "argv": " ".join(map(str, argv[1:])), "server_ready_seconds": ready,
               "lanes": LANES, "cap": CAP, "indexer": "bf16" if not d.attn_args() else "fp8"}
    if not ready:
        (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        fb.event("arm_server_failed", arm=arm)
        fb.stop_server()
        return
    summary.update(fb.server_facts(out / "server.log", out / "server_facts.txt"))
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    if arm == "rltrain":
        rl = out / "rl"
        rl.mkdir(exist_ok=True)
        e = os.environ.get
        # FNX_RL_INIT (10-27, GH200 -> box handoff): a mounted dir with adapter_step{k}/ (adapter + optimizer + groups) and
        # rl_log.jsonl from an earlier run; copied in once, so fn_rl resumes at step k (a box restart resumes from rl/ itself)
        init = Path(e("FNX_RL_INIT", ""))
        if e("FNX_RL_INIT") and init.is_dir() and not any(rl.glob("adapter_step*")):
            import shutil
            shutil.copytree(init, rl, dirs_exist_ok=True)
            fb.event("rl_init", src=str(init), steps=sorted(x.name for x in rl.glob("adapter_step*")))
        tenv = {**fb.ENV_BASE, "PYTHONPATH": str(fb.JOB / "src"), "PYTHONDONTWRITEBYTECODE": "1", "FLA_FLASH_QLA": "0",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HUB_OFFLINE": "1"}
        cmd = [fb.PY, "-u", "-m", "scripts.router_kd.fn_rl", "--config", fb.MODELS / "hybrid", "--dense", fb.MODELS / "hybrid",
               "--experts", "dense", "--device", "cuda", "--no-vision", "--kernels", "torch_segmented", "--mask", fb.JOB / d.MASK,
               "--server", d.BASE, "--challenges", CHALLENGES, "--solutions", fb.JOB / "eval_solutions.json",
               "--outputs", fb.JOB / e("FNX_RL_POOL", "rl_pool.json"),
               "--extra-challenges", fb.JOB / e("FNX_RL_XCH", "synth_challenges.json"),
               "--extra-solutions", fb.JOB / e("FNX_RL_XSOL", "synth_solutions.json"),
               "--holdout", fb.JOB / e("FNX_RL_HOLDOUT", "holdout.json"), "--template", fb.JOB / "arcprize_system_prompt.txt",
               "--direct-arm", fb.JOB / "direct_arm.py", "--out", rl, "--steps", e("FNX_RL_STEPS", "8"),
               "--save-every", e("FNX_RL_SAVE", "8"), "--keep-adapters", e("FNX_RL_KEEP", "2"), "--tasks-per-step", e("FNX_RL_TPS", "6"), "--n", "8",
               "--max-tokens", "65536", "--pg-tokens", "headtail", "--pg-max-tokens", e("FNX_RL_PGMAX", "16384"),
               "--len-soft-start", "49152", "--len-penalty", "0.5", "--reward-mode", e("FNX_RL_REWARD", "correct_len"),
               "--train-groups", e("FNX_RL_GROUPS", "mixed"), "--early-stop-step", "0", "--max-window", "16384",
               "--lr", e("FNX_RL_LR", "1e-5"), "--sync-path", out / "sync" / "merged.safetensors",
               "--sampler", e("FNX_RL_SAMPLER", "uniform"), "--zero-var-cooldown", e("FNX_RL_COOLDOWN", "0")]
        if e("FNX_RL_BASERATES"):   # per-output base screen for the weighted sampler + paired readout
            cmd += ["--base-rates", fb.JOB / e("FNX_RL_BASERATES")]
        if e("FNX_RL_STOP_CT"):     # hard stop at a US Central wall time (the GH200 day / box budget), checked by the timeout below
            import datetime as dt
            from zoneinfo import ZoneInfo
            hh, mm = map(int, e("FNX_RL_STOP_CT").split(":"))
            now = dt.datetime.now(ZoneInfo("America/Chicago"))
            at = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
            stop = (at + dt.timedelta(days=1 if at < now else 0)).timestamp()
        fb.event("rl_train_start", steps=e("FNX_RL_STEPS", "8"))
        limit = max(600, fb.left() - 900)
        if e("FNX_RL_STOP_CT"):
            limit = max(600, min(limit, stop - time.time()))
        prune_stop = None
        if e("FNX_RL_KEEP_MERGED"):   # merged_step{k} is 5 GB each: keep the last N in /kaggle/working (snapshots, download)
            import threading
            prune_stop = threading.Event()
            keep = int(e("FNX_RL_KEEP_MERGED"))

            def prune_merged():
                while not prune_stop.wait(300):
                    for old in sorted(rl.glob("merged_step*.safetensors"), key=lambda x: int(x.stem[len("merged_step"):]))[:-keep]:
                        old.unlink(missing_ok=True)
            threading.Thread(target=prune_merged, daemon=True).start()
        # host-RAM trace (fnxrl192-002: the vLLM worker died silently at the first weight sync; OOM kill is the suspect)
        import threading
        mem_stop = threading.Event()

        def cg(name):
            try:
                return Path("/sys/fs/cgroup", name).read_text().strip().replace("\n", "; ")
            except OSError:
                return ""

        def mem_trace():
            with open(out / "mem.tsv", "a") as fh:
                fh.write(f"# memory.max {cg('memory.max')}\n")
                while not mem_stop.wait(30):
                    info = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
                    fh.write(f"{time.strftime('%H:%M:%S')}\tavail_gib {int(info['MemAvailable'].split()[0]) / 2**20:.1f}"
                             f"\tcgroup_gib {int(cg('memory.current') or 0) / 2**30:.1f}\n")
                    fh.flush()
        threading.Thread(target=mem_trace, daemon=True).start()
        rc = fb.run(cmd, log=out / "fn_rl.log", env=tenv, check=False, timeout=limit)
        mem_stop.set()
        fb.event("rl_mem", memory_max=cg("memory.max"), memory_peak=cg("memory.peak"), memory_events=cg("memory.events"))
        if prune_stop:
            prune_stop.set()
        steps = (rl / "rl_log.jsonl").read_text().splitlines() if (rl / "rl_log.jsonl").exists() else []
        fb.event("rl_train", rc=rc, steps=len(steps), last=json.loads(steps[-1]) if steps else None)
        if rc == 0:
            (out / "score.json").write_text(json.dumps({"rl_train_rc": rc, "steps": len(steps)}) + "\n")
        fb.stop_server()
        return
    if arm == "rlcheck":
        fb.event("rl_check_start")
        rc = fb.run([fb.PY, "-u", fb.JOB / "rl_check.py", "--base", d.BASE, "--hybrid", fb.MODELS / "hybrid", "--mask", fb.JOB / d.MASK,
                     "--src", fb.JOB / "src", "--challenges", CHALLENGES, "--template", fb.JOB / "arcprize_system_prompt.txt",
                     "--out", out, "--tasks", os.environ["FNX_RLCHECK_TASKS"]] + (["--tolerant"] if os.environ.get("FNX_RLCHECK_TOLERANT") == "1" else []),  # RL-pool tasks only: never holdout28
                    log=out / "rl_check.log", check=False, timeout=7200)
        res = json.loads((out / "rl_check.json").read_text()) if (out / "rl_check.json").exists() else {}
        fb.event("rl_check", rc=rc, passed=res.get("pass"), seconds=res.get("seconds"))
        (out / "score.json").write_text(json.dumps({"rl_check_rc": rc}) + "\n")
        fb.stop_server()
        return
    if os.environ.get("FNX_ACC_REPAIR") == "1":
        run_repair(out)
        fb.stop_server()
        return
    direct = out / "direct"
    direct.mkdir(exist_ok=True)
    window = max(600, min(WINDOW, int(fb.left() - 300)))
    cmd = [sys.executable, "-u", str(fb.JOB / HARNESS), "--challenges", str(CHALLENGES),
           "--targets", str(TARGETS), "--out", str(direct), "--base-url", d.BASE, "--model", "fnx", "--effort", "xhigh",
           "--max-tokens", str(CAP), "--attempts", "1", "--concurrency", str(LANES), "--chain-tests",
           "--context-tokens", str(CONTEXT), "--seed-base", SEED, "--template", str(fb.JOB / "arcprize_system_prompt.txt"),
           "--deadline-seconds", str(window), "--resume", "--save-traces"]
    # FNX_ACC_THINK_BUDGET: vLLM thinking_token_budget (nudge at 80%, hard </think> at 100%); the 60s-band "commit at ~49k"
    # in its soft form is 61440 with the 65,536 cap (10-21 recipe validation)
    if os.environ.get("FNX_ACC_THINK_BUDGET"):
        cmd += ["--thinking-budget", os.environ["FNX_ACC_THINK_BUDGET"]]
    # FNX_ACC_TAIL=1: the entry's client (second-guess follow-up + tail pass) so the panel measures what retries of
    # capped outputs and empty second slots add once the queue drains (tail records carry "tail": true, "filled")
    if os.environ.get("FNX_ACC_TAIL") == "1":
        cmd += ["--second-guess", "--second-guess-max-tokens", "16384", "--tail-pass", "--tail-max-tries", "2",
                "--hard-deadline-seconds", str(window), "--tail-tokens-per-second",
                os.environ.get("FNX_ACC_TAIL_TPS", "18"), "--tail-priority", os.environ.get("FNX_ACC_TAIL_PRIORITY", "basic")]
        if os.environ.get("FNX_ACC_TAIL_RESUME") == "1":  # capped outputs continue their reasoning on the first tail try
            cmd += ["--tail-resume"]
    cmd = [c for c in cmd if c not in STRIP]
    # FNX_ACC_CLIENT_ARGS: JSON list of extra client flags for the queued (non-variants) run, e.g. the hedge stop in a
    # timed solves-per-hour test (Jack 10-24: solves per hour is the lever; freed time goes to the second pass)
    cmd += [str(x) for x in json.loads(os.environ.get("FNX_ACC_CLIENT_ARGS", "[]"))]
    fb.event("client_start", arm=arm, window=window, thinking_budget=os.environ.get("FNX_ACC_THINK_BUDGET"))
    if VARIANTS:  # every variant's client at once on this server: same panel, cap and seed; outputs under direct/v_<name>
        cmds = []
        for v in json.loads((fb.JOB / VARIANTS).read_text()):
            vc = list(cmd)
            vc[vc.index("--out") + 1] = str(direct / f"v_{v['name']}")
            vc[vc.index("--template") + 1] = str(fb.JOB / ("h_" + v["template"]))
            vc[vc.index("--concurrency") + 1] = str(len(json.loads(TARGETS.read_text())))
            if v.get("harness"):  # per-variant client script (idea farm 10-28: arc2_loop.py coding loop)
                vc[2] = str(fb.JOB / v["harness"])
            va = [str(x) for x in v.get("args", [])]
            if NO_RESUME & set(va) or ("--attempts" in va and va[va.index("--attempts") + 1] != "1"):
                if "--resume" in vc:  # FNX_ACC_STRIP may already have dropped it (farm-v1r crash 10-28)
                    vc.remove("--resume")  # direct_arm refuses --resume with these (hv-r1b lost 2 of 3 variants to it, 10-25)
            if {"--joint-tests", "--rule-transfer"} & set(va) and "--chain-tests" in vc:
                vc.remove("--chain-tests")  # chain mode takes precedence in direct_arm and would silently override them
            cmds.append(vc + va)
        runner = ("import json, subprocess, sys\ncmds = json.loads(sys.argv[1])\n"
                  "ps = [subprocess.Popen(c) for c in cmds]\nsys.exit(max(p.wait() for p in ps))\n")
        fb.event("variants_start", n=len(cmds))
        client = subprocess.Popen([sys.executable, "-c", runner, json.dumps(cmds)], stdout=open(direct / "direct.log", "a"),
                                  stderr=subprocess.STDOUT, start_new_session=True)
    else:
        client = subprocess.Popen(cmd, stdout=open(direct / "direct.log", "a"), stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
    with open(out / "metrics.jsonl", "a") as fh:
        while client.poll() is None and time.time() - t0 < window + 120:
            try:
                m = fb.vllm_metrics.scrape(d.BASE)
                row = {"t": round(time.time() - t0), **{k: m.get(k) for k in (
                    "vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:generation_tokens_total",
                    "vllm:prompt_tokens_total", "vllm:kv_cache_usage_perc", "vllm:num_preemptions_total")}}
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                if row["t"] % 600 < 60:
                    fb.event("progress", arm=arm, t=row["t"], running=row["vllm:num_requests_running"], **score(direct))
            except Exception as exc:  # noqa: BLE001
                fh.write(json.dumps({"t": round(time.time() - t0), "error": repr(exc)[:200]}) + "\n")
            time.sleep(30)
    if client.poll() is None:
        os.killpg(client.pid, signal.SIGTERM)
        time.sleep(10)
    rows = [json.loads(l) for l in (out / "metrics.jsonl").read_text().splitlines() if l.strip() and "error" not in l]
    s = score(direct)
    s["arm"] = arm
    if len(rows) > 2:
        a, b = rows[len(rows) // 2], rows[-1]
        if b["t"] > a["t"] and a.get("vllm:generation_tokens_total") is not None:
            s["gen_tok_per_s_second_half"] = round((b["vllm:generation_tokens_total"] - a["vllm:generation_tokens_total"]) / (b["t"] - a["t"]), 1)
        s["running_max"] = max((r.get("vllm:num_requests_running") or 0) for r in rows)
        s["preemptions"] = rows[-1].get("vllm:num_preemptions_total")
    s["client_seconds"] = round(time.time() - t0)
    (out / "score.json").write_text(json.dumps(s, indent=1) + "\n")
    fb.event("score", **s)
    fb.stop_server()


def run_repair(out: Path) -> None:
    """FN conversation repair pilot (10-25, scripts/arc3style_repair.py; doc docs/experiments/arc3style_repair_3090_20261025.md).
    First turns come from a timed FN eval run (repair_traces.json.gz, repair_panel.json from arc3style_repair_panel_fnx.py).
    Arm P continues the same conversation with the reasoning kept: a no-think transform(grid) turn, executed on the
    training inputs; on a failing pair one xhigh repair turn with the executed diffs. Arm I then replays each P repair
    request with every reasoning block removed (isolated repair, the 20:50 research dive). Score last, host side."""
    import gzip
    rep = out / "repair"
    src = fb.TMP / "repair_src"
    (src / "traces").mkdir(parents=True, exist_ok=True)
    rep.mkdir(parents=True, exist_ok=True)
    for k, tr in json.load(gzip.open(fb.JOB / "repair_traces.json.gz", "rt")).items():
        with gzip.open(src / "traces" / f"{k}_a1.json.gz", "wt") as fh:
            json.dump(tr, fh)
    env = dict(fb.ENV_BASE, ARC3STYLE_SANDBOX=os.environ.get("ARC3STYLE_SANDBOX", "seccomp"), ARC3STYLE_CONTEXT=str(MAX_LEN))
    common = ["--panel", fb.JOB / "repair_panel.json", "--challenges", CHALLENGES, "--base-url", d.BASE, "--model", "fnx",
              "--concurrency", os.environ.get("FNX_ACC_REPAIR_CONC", "8")]
    tool = [sys.executable, "-u", fb.JOB / "arc3style_repair.py"]
    mode = os.environ.get("FNX_ACC_REPAIR_MODE", "nothink")
    if os.environ.get("FNX_ACC_REPAIR_MODECHECK") == "1":
        # research dive 2026-10-26 00:50: FN's no-think code turn is degenerate; pick budget / tool / prefill on 10 tasks
        t = time.time()
        fb.run(tool + ["modecheck", "--traces", fb.JOB / "repair_traces.json.gz", "--selection", fb.JOB / "panel_selection.json",
                       "--out", rep / "modecheck", "--challenges", CHALLENGES, "--base-url", d.BASE, "--model", "fnx",
                       "--modes", os.environ.get("FNX_ACC_REPAIR_MODES", "budget,tool,prefill"), "--concurrency", "10"],
               log=rep / "modecheck.log", check=False, env=env, timeout=3600)
        mc = json.loads((rep / "modecheck" / "modecheck.json").read_text()) if (rep / "modecheck" / "modecheck.json").exists() else {}
        fb.event("repair_modecheck", chosen=mc.get("chosen"), summary=mc.get("summary"), seconds=round(time.time() - t))
        if not mc.get("chosen"):
            fb.event("repair_closed", reason="no code-turn mode reached the parsable bar")
            (out / "score.json").write_text(json.dumps({"repair": True, "modecheck": mc}) + "\n")
            return
        mode = mc["chosen"]
    for arm, args in (("P", ["run", "--source", src, "--arm", "P", "--out", rep / "arm_P", "--code-mode", mode]),
                      ("I", ["isolated", "--from-arm", rep / "arm_P", "--out", rep / "arm_I"])):
        left = int(fb.left() - 420)
        if left < 600:
            fb.event("repair_skip", arm=arm, left=left)
            continue
        t = time.time()
        rc = fb.run(tool + args + common, log=rep / f"arm_{arm}.log", check=False, env=env, timeout=left)
        n = sum(1 for _ in open(rep / f"arm_{arm}" / "records.jsonl")) if (rep / f"arm_{arm}" / "records.jsonl").exists() else 0
        fb.event("repair_arm", arm=arm, rc=rc, records=n, seconds=round(time.time() - t))
    fb.run(tool + ["score", "--out", rep / "arm_P", rep / "arm_I", "--paired-p", rep / "arm_P", "--paired-i", rep / "arm_I",
                   "--solutions", SOLUTIONS], log=rep / "SCORE.txt", check=False, env=env, timeout=600)
    fb.event("repair_score", text=(rep / "SCORE.txt").read_text()[-1500:] if (rep / "SCORE.txt").exists() else "")
    (out / "score.json").write_text(json.dumps({"repair": True}) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fb.event("start", job="fnx_acc", keep=d.KEEP, mask=d.MASK, lanes=LANES, cap=CAP, indexer=os.environ["FNX_DP2_INDEXER"],
             budget=fb.BUDGET)
    if not fb.done("env"):
        fb.event("phase_start", phase="env")
        fb.phase_env()
        fb.event("phase_end", phase="env")
    d.phase_entry()
    # FNX_ACC_KEEP / FNX_ACC_MASK: a harder prune (e.g. 320 + keep320_arc2.json; dev40 10-15: prune25 22/40, prune37.5
    # 19/40) frees expert memory for KV → more resident lanes on L4; the GCS cache is keyed by the model dir name.
    # FNX_ACC_UNEVEN=1: per-layer kept counts (equal-tau masks, e.g. keep384_reapsum_tau.json; ARC2_FNX_PER_LAYER_EXPERTS plugin)
    uneven = os.environ.get("FNX_ACC_UNEVEN") == "1"
    d.set_keep(int(os.environ.get("FNX_ACC_KEEP", "384")), os.environ.get("FNX_ACC_MASK", "keep384_jack.json"), uneven)
    if uneven:
        d.EXTRA_ENV["ARC2_FNX_PER_LAYER_EXPERTS"] = "1"
    if os.environ.get("FNX_ACC_DENSE_OVERLAY"):  # merged SFT dense weights (router_kd/sft.py; make_job.py --routers NAME=PATH ships it)
        d.set_dense_overlay(os.environ["FNX_ACC_DENSE_OVERLAY"])
    # FNX_ACC_SERVER_ENV: JSON dict of extra server env (idea farm 10-28: Son's r64 skip-4 experts)
    d.EXTRA_ENV.update(json.loads(os.environ.get("FNX_ACC_SERVER_ENV", "{}")))
    if os.environ.get("FNX_ACC_ROUTERS"):  # KD-trained routers for FNX_ACC_MASK (router_kd/train.py export, make_job.py --routers)
        d.set_routers(os.environ["FNX_ACC_ROUTERS"])
    # GCS model cache (Jack's bucket, FNX_GCS_BUCKET): a US box fetches the finished INT8-dense model directory in a
    # few minutes instead of hybrid download (7-8 min) + prune + requant; a miss (or a European zone) falls back.
    if os.environ.get("FNX_ACC_REPO"):  # a different checkpoint (e.g. a bf16 full fine-tune) in place of the hybrid
        fb.HYBRID_REPO = os.environ["FNX_ACC_REPO"]
        fb.HYBRID_REV = os.environ.get("FNX_ACC_REV") or None
        fb.HYBRID_FILES = [f for f in fb.HYBRID_FILES if f not in ("hybrid_sources.json", "SHA256SUMS")]
        fb.event("repo_override", repo=fb.HYBRID_REPO, rev=fb.HYBRID_REV)
    full_only = all(a[2] == "FULL" for a in (ARMS[x] for x in ARM_ORDER))
    fb.event("gcs_probe", **gc.probe())
    q8 = fb.MODELS / (d.QUANT + "8")
    cached = (not full_only) and all(a[2] == "QUANT8" for a in (ARMS[x] for x in ARM_ORDER)) and gc.fetch(d.QUANT + "8", q8, event=fb.event)
    if not cached:
        if not fb.done("dl"):
            fb.event("phase_start", phase="dl")
            fb.phase_dl()
            fb.event("phase_end", phase="dl")
        if not full_only and not (fb.done(d.prep_marker()) and (fb.MODELS / d.QUANT / "REQUANT_RECEIPT.json").exists()):
            fb.event("phase_start", phase="prep")
            d.phase_prep()
            fb.event("phase_end", phase="prep")
    d.EXTRA_ENV["VLLM_SPARSE_INDEXER_MAX_LOGITS_MB"] = os.environ.get("FNX_DP2_INDEXER_MB", "128")
    for arm in ARM_ORDER:
        if fb.left() < 900:
            fb.event("skip_budget", arm=arm, left=round(fb.left()))
            break
        run_arm(arm)
    fb.stop_server()
    fb.event("end", seconds=round(time.time() - fb.T_START))


if __name__ == "__main__":
    try:
        main()
    finally:
        fb.stop_server()
