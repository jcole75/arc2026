#!/usr/bin/env python3
"""C26 notebook controller: NVARC 38.61 cells, then pruned Flash-Next (keep-384, Jack's prune25 mask) on stock
vLLM 0.30 through Son's INT4 stack and fast-load path (flashnext_vllm/jobs/fnx_kaggle_load: offline venv tar parts,
fnx_overlay loader over the public W4A16 + FP8-PLE hybrid, compile-cache pack; 192 s to a served completion on
Kaggle, 19-Oct).  The C25 controller is reused unchanged for the watchdog, the one permitted restart, the bank/merge
and the acceptance journal; only environment preparation, the server launch, the metrics source and the client
flags (follow-up gate) differ.  Import and CPU contracts never initialize CUDA.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from pathlib import Path

import c24_sglang_canary as c24
import c25_flashnext_runtime as c25

ORIGINAL_CLIENT_COMMAND = c25.client_command
ORIGINAL_VALIDATE = c25.validate_settings
ORIGINAL_METRICS = c24.metrics
SERVING = {"served_model_name": "fnx", "server_port": 8043}  # fixed by fnx_boot.fnx_server_argv / kaggle_fast.PORT
ACTIVE = {"vllm": False}  # set while a C26 controller runs: C25's helpers then read vLLM metrics


def validate_settings(cfg):
    if cfg["llm"] != "flashnext-vllm":
        raise ValueError("C26 requires llm == flashnext-vllm")
    for key in ("llm_streams", "max_context", "batched_tokens", "server_startup_seconds", "direct_max_tokens"):
        if type(cfg[key]) is not int or cfg[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if cfg["max_context"] < cfg["direct_max_tokens"] + 16384:
        raise ValueError("max_context must fit the first-turn cap plus prompt headroom")
    if cfg["batched_tokens"] > cfg["max_context"]:
        raise ValueError("batched_tokens cannot exceed max_context")
    if cfg["indexer_kv_dtype"] not in {"bf16", "fp8"}:
        raise ValueError("indexer_kv_dtype must be bf16 (corruption-safe with INT4 KV) or fp8")
    if cfg["kv_cache_dtype"] not in {"auto", "fp8_e4m3", "int4_per_token_head"}:
        raise ValueError("kv_cache_dtype must be auto (bf16 KV), fp8_e4m3 (QSA FP8 main KV: 20 lanes on L4, 10-22) or int4_per_token_head")
    if cfg["moe_backend"] not in {"marlin", "humming"}:
        raise ValueError("moe_backend must be marlin or humming")
    if cfg.get("ssm_state_dtype", "float32") not in {"float32", "bfloat16"}:
        raise ValueError("ssm_state_dtype must be float32 (every accurate 10-21 panel arm) or bfloat16")
    for key in ("token_stall_minutes", "poll_seconds", "gpu_release_timeout_seconds", "gpu_memory_utilization"):
        v = cfg[key]
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or v <= 0:
            raise ValueError(f"{key} must be positive and finite")
    if not 0 < cfg["gpu_memory_utilization"] < 1:
        raise ValueError("gpu_memory_utilization must be between zero and one")
    if cfg["direct_attempts"] != 1:
        raise ValueError("C26 requires one first answer per output")
    if cfg["direct_reasoning_effort"] != "xhigh" or not cfg["direct_second_guess"] or not cfg["direct_chain_tests"]:
        raise ValueError("C26 requires xhigh, chain-tests and second guess")
    if cfg["direct_slot_policy"] != "direct_first":
        raise ValueError("C26 requires LLM-first / NVARC-top slot priority")
    if type(cfg["direct_followup_gate"]) is not bool:
        raise ValueError("direct_followup_gate must be a boolean")
    for key, value in SERVING.items():
        if cfg[key] != value:
            raise ValueError(f"{key} is fixed to {value!r} by the fast-load path")


def client_command(py, bundle, panel, direct, cfg, hidden, now, deadline):
    """C25's client, plus the follow-up gate: skip 27B/LLM follow-ups the direct_first merge would discard."""
    argv = ORIGINAL_CLIENT_COMMAND(py, bundle, panel, direct, cfg, hidden, now, deadline)
    if cfg["direct_followup_gate"]:
        argv += ["--nvarc-submission", "/kaggle/working/nvarc_submission.json"]
    if cfg.get("timed_visible_seconds") and "--no-think" in argv:
        # timed TEST build: C25's visible path disables thinking for the short canary panel; the timed run must think
        # like the hidden run (10-22 eval-set run on markbarney had --no-think: median 9.6k tokens, +3 solves)
        argv.remove("--no-think")
        argv += ["--min-useful-tokens", str(cfg.get("direct_min_useful_tokens", 49152))]
    if cfg.get("direct_tail_pass"):  # Jack 10-22: never leave clock open; tail attempts run to the hard deadline
        argv += ["--tail-pass", "--tail-max-tries", "2", "--tail-tokens-per-second",
                 str(cfg.get("direct_tail_tokens_per_second", 18.0)), "--tail-priority", cfg.get("direct_tail_priority", "tiered")]
        if cfg.get("direct_tail_resume"):  # Son 10-22: capped outputs continue their own reasoning (+3/30 on FN INT8)
            argv += ["--tail-resume", "--tail-resume-total", str(cfg.get("direct_tail_resume_total", 100000))]
        if cfg.get("direct_tail_branch"):  # Jack 10-23: second answers branch from the first reasoning minus its tail
            argv += ["--tail-branch", str(int(cfg["direct_tail_branch"]))]
    return argv


def metrics(mtp_steps=0):
    """vLLM's Prometheus series in the shape C25's watchdog reads (tokens = generated tokens, all ranks summed)."""
    raw = c24.request("/metrics").decode()
    names = dict(tokens="vllm:generation_tokens_total", prompt_tokens="vllm:prompt_tokens_total",
                 running="vllm:num_requests_running", queued="vllm:num_requests_waiting",
                 kv_usage="vllm:kv_cache_usage_perc", preemptions="vllm:num_preemptions_total")
    out = {k: 0.0 for k in names}
    found = set()
    for line in raw.splitlines():
        m = re.match(r"([\w:]+)(?:\{[^}]*\})?\s+(\S+)", line)
        if not m:
            continue
        for key, series in names.items():
            if m[1] == series:
                v = float(m[2])
                if math.isfinite(v):
                    out[key] += v
                    found.add(key)
    if "tokens" not in found:
        raise ValueError("vllm:generation_tokens_total missing from /metrics")
    return dict(unix=time.time(), **out), raw


def _validate_dispatch(cfg):
    return validate_settings(cfg) if cfg.get("llm") == "flashnext-vllm" else ORIGINAL_VALIDATE(cfg)


def _client_dispatch(py, bundle, panel, direct, cfg, hidden, now, deadline):
    fn = client_command if cfg.get("llm") == "flashnext-vllm" else ORIGINAL_CLIENT_COMMAND
    return fn(py, bundle, panel, direct, cfg, hidden, now, deadline)


def _metrics_dispatch(mtp_steps=0):
    return metrics(mtp_steps) if ACTIVE["vllm"] else ORIGINAL_METRICS(mtp_steps)


# C25's controller resolves these from its module at call time; the dispatchers keep C25 (SGLang) behaviour intact.
c25.validate_settings = _validate_dispatch
c25.client_command = _client_dispatch
c24.metrics = _metrics_dispatch


def restore_cache(kf, cache_dir: Path) -> dict:
    """The compile-cache pack as kaggle_fast expects it (boot_cache_pack.tar), or as a Kaggle *dataset* serves it:
    Kaggle unpacks uploaded archives, so the pack arrives as the directory boot_cache_pack/<vllm|triton|...>."""
    import shutil
    if (cache_dir / "boot_cache_pack.tar").is_file():
        return kf.extract_cache(cache_dir)
    unpacked = cache_dir / "boot_cache_pack"
    if not unpacked.is_dir():
        return {"skipped": "no boot_cache_pack.tar or boot_cache_pack/ directory"}
    t = time.time()
    (kf.TMP / "cache").mkdir(parents=True, exist_ok=True)
    n = 0
    for sub in sorted(p for p in unpacked.iterdir() if p.is_dir()):
        shutil.copytree(sub, kf.TMP / "cache" / sub.name, dirs_exist_ok=True)
        n += sum(1 for _ in sub.rglob("*"))
    return {"unpacked_dir": True, "entries": n, "seconds": round(time.time() - t, 1)}


def find_bundle():
    hits = sorted(p.parent for p in Path("/kaggle/input").rglob("kaggle_fast.py"))
    if len(hits) != 1:
        raise ValueError(f"attach exactly one fast-load bundle dataset (found {hits})")
    return hits[0]


class Controller(c25.Controller):
    def prepare(self):
        before = c25.stack_identity()
        c25.atomic_json(self.work / "NVARC_STACK_BEFORE.json", before)
        receipt = json.loads((self.working / "nvarc_primary_process_receipt.json").read_text())
        if (receipt.get("status") != "success" or receipt.get("process_returncode") != 0
                or receipt.get("starter_returncode") != 0):
            raise RuntimeError("NVARC has not finished successfully; refusing the Flash-Next environment")
        c25.require_free_gpus(self.work, self.cfg, self.deadline)
        setup_started = time.time()
        setup_end = min(self.deadline - 60, setup_started + self.cfg["server_startup_seconds"])
        fnx = self.sg / "fnx"
        fnx.mkdir(exist_ok=True)
        os.environ.update(TMP_DIR="/tmp/arc2", OUT_DIR=str(fnx))
        bundle = find_bundle()
        saved_path = list(sys.path)  # the helpers below add the bundle to sys.path; the NVARC stack check compares it
        sys.path.insert(0, str(bundle))
        import kaggle_fast as kf  # the fast-load helpers; its OUT is the directory set above

        self.kf = kf
        inputs = kf.locate()
        for k in ("hybrid", "overlay", "venv", "bundle"):
            if k not in inputs:
                raise ValueError(f"missing fast-load input: {k}")
        self.event("fastload_inputs", **{k: str(v) for k, v in inputs.items()})
        parts = sorted(inputs["venv"].glob("venv-*-of-*.tar"))
        if not parts:
            raise ValueError("venv tar parts missing")
        vp = kf.Prefetch([(str(q), 0, q.stat().st_size) for q in parts], 192, chunk=16 << 20)
        vp.run()
        self.event("venv_cached", gb=round(vp.bytes / 1e9, 2), seconds=round(vp.t_end - vp.t_start, 1))
        self.prefetch = kf.Prefetch(kf.prefetch_ranges(inputs["overlay"], inputs["hybrid"]), kf.STREAMS)
        self.prefetch.start()
        self.event("venv_extracted", **kf.extract_venv(inputs["venv"]))
        os.environ["JOB_DIR"] = str(bundle)
        os.environ.setdefault("ARC2_FNX_PARALLEL_SPAWN", "1")
        kf.libcuda_link_dir()
        import fnx_boot as fb  # after JOB_DIR / OUT_DIR / TMP_DIR: every cache under /tmp/arc2/cache

        self.fb = fb
        sys.path[:] = saved_path  # imported modules stay bound; only the parent's import path is restored
        self.event("wheels", installed=kf.install_wheels(bundle, fb.PY))
        if "cache" in inputs:
            self.event("cache_restored", **restore_cache(kf, inputs["cache"]))
        kf.model_dir(inputs["overlay"], inputs["hybrid"])
        self.py = str(fb.PY)
        env = dict(fb.ENV_BASE, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                   VLLM_PLE_CPU_OFFLOAD="1", OMP_NUM_THREADS="4", ARC2_FNX_LOAD_DIAG="1", ARC2_FNX_QSA_FP8KV="1",
                   ARC2_FNX_QUANT_HC="1", ARC2_FNX_PARALLEL_SPAWN="1", VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="128",
                   PYTHONPATH=str(Path(__file__).parent), PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1",
                   TZ="America/Chicago")
        env.pop("PYTHONHOME", None)
        # Humming's NVRTC JIT needs the venv's CUDA libs (nvrtc + builtins from humming-kernels[cu13]) on the loader path
        site = Path(str(fb.PY)).parents[1] / "lib"
        libdirs = sorted(str(p) for p in site.glob("python3*/site-packages/nvidia/*/lib"))
        if libdirs:
            env["LD_LIBRARY_PATH"] = ":".join(libdirs + [env.get("LD_LIBRARY_PATH", "")]).rstrip(":")
        self.env = env
        after = c25.stack_identity()
        c25.atomic_json(self.work / "NVARC_STACK_AFTER.json", dict(unchanged=before == after, before=before, after=after,
                        primary_finished_before_install=True, isolated_python=self.py))
        if before != after:
            raise RuntimeError("the Flash-Next environment changed the parent NVARC stack")
        c25.atomic_json(self.work / "SETTINGS.json", self.cfg)
        self.state["setup_seconds_before_load"] = time.time() - setup_started
        return setup_end

    def server_argv(self):
        cfg, fb, kf = self.cfg, self.fb, self.kf
        sizes = [g for g in (1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64) if g <= cfg["llm_streams"] + 4]
        extra = ["--load-format", "fnx_overlay"]
        if cfg["indexer_kv_dtype"] == "fp8":
            extra += ["--attention-config", json.dumps({"indexer_kv_dtype": "fp8"})]
        argv = fb.fnx_server_argv(kf.MODEL_DIR, cfg["server_port"], cfg["llm_streams"], cfg["batched_tokens"],
                                  cfg["gpu_memory_utilization"], sizes, cfg["kv_cache_dtype"], extra_args=extra,
                                  max_len=cfg["max_context"])
        argv = [str(x) for x in argv]
        if cfg["moe_backend"] != "marlin":  # fnx_server_argv hardcodes --moe-backend marlin
            argv[argv.index("--moe-backend") + 1] = cfg["moe_backend"]
        # fnx_server_argv hardcodes a bf16 GDN/Mamba state cache; the 10-21 accuracy panel (INT8 dense, bf16 KV) was
        # measured with float32 state in every arm, so the entry serves what was tested (Ronen's 10-21 canary ran bf16).
        argv[argv.index("--mamba-ssm-cache-dtype") + 1] = cfg.get("ssm_state_dtype", "float32")
        return argv

    def start_server(self, load_deadline):
        c25.require_free_gpus(self.work, self.cfg, load_deadline)
        argv = self.server_argv()
        log = self.sg / f"server-{self.watch.restarts}.log"
        c25.atomic_json(self.sg / f"launch-{self.watch.restarts}.json", dict(argv=argv, unix=time.time(),
            recipe=f"fnx_kaggle_load: stock vLLM 0.30, fnx_overlay keep-384 ({self.cfg.get('dense_bits', 'INT4')} dense), "
                   f"KV {self.cfg['kv_cache_dtype']}, {self.cfg.get('ssm_state_dtype', 'float32')} state, {self.cfg['indexer_kv_dtype']} indexer, MoE {self.cfg['moe_backend']}, "
                   "TP4 EP4, PLE host offload"))
        self.server = self.spawn(argv, log, self.env)
        while time.time() < load_deadline:
            self.capture_children()
            if self.server.poll() is not None:
                raise RuntimeError("server_died_during_load")
            if self.kf.health():
                break
            time.sleep(min(2, max(0, load_deadline - time.time())))
        else:
            raise TimeoutError("server_startup_deadline")
        smoke = json.loads(c24.request("/v1/chat/completions", dict(model=self.cfg["served_model_name"],
            messages=[{"role": "user", "content": "Reply with the single word OK."}], max_tokens=16, temperature=0,
            chat_template_kwargs={"enable_thinking": False}),
            timeout=max(.1, min(120, self.deadline - time.time()))))
        c25.atomic_json(self.sg / f"smoke-{self.watch.restarts}.json", smoke)
        c25.atomic_json(self.sg / f"server-phases-{self.watch.restarts}.json", self.kf.server_phases(log))
        pf = getattr(self, "prefetch", None)
        if pf is not None and pf.t_end:
            self.event("prefetch_done", gb=round(pf.bytes / 1e9, 1), seconds=round(pf.t_end - pf.t_start, 1))
        self.watch.last_progress = time.time()
        self.watch.tokens = metrics()[0]["tokens"]
        self.event("server_ready", restarts=self.watch.restarts)


def run(cfg, info, bundle, working=Path('/kaggle/working')):
    ACTIVE["vllm"] = True
    try:
        return Controller(cfg, info, bundle, working).run()
    finally:
        ACTIVE["vllm"] = False
