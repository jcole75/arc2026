#!/usr/bin/env python3
"""C25 notebook controller. Import and CPU contracts never initialize CUDA.

The isolated worker reuses C24's pinned installer, pruning and actual-dispatch
observers. All child processes belong to this notebook and have PID identities.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import site
import subprocess
import sys
import threading
import time

import c24_sglang_canary as c24
import c24_sglang_prune as prune

# direct_arm --server-lost-seconds: the client exits with this status once a request error is followed by that long
# without a /health answer (it then hands its tail try back instead of spending it on a dead server)
SERVER_LOST_SECONDS, SERVER_LOST_EXIT = 30, 3


def atomic_json(path, value):
    c24.save(path, value)


def clean_environment():
    env = dict(os.environ)
    env.pop("PYTHONHOME", None)
    # Kaggle's Unsloth utility contains incompatible compiled extensions.
    env.update(PYTHONPATH=str(Path(__file__).parent), PYTHONNOUSERSITE="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_HUB_DISABLE_IMPLICIT_TOKEN="1", PYTHONUNBUFFERED="1",
               TZ="America/Chicago")
    return env


def validate_settings(cfg):
    for key in ("llm_streams", "max_context", "batched_tokens", "server_startup_seconds"):
        if type(cfg[key]) is not int or cfg[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if cfg["max_context"] < 102400 + 2048:
        raise ValueError("max_context must fit the 102400 first-turn cap plus prompt headroom")
    if cfg["batched_tokens"] > cfg["max_context"]:
        raise ValueError("batched_tokens cannot exceed max_context")
    if cfg["kv_dtype"] not in {"fp8_e4m3", "bf16"}:
        raise ValueError("kv_dtype must be fp8_e4m3 or bf16")
    for key in ("token_stall_minutes", "poll_seconds", "gpu_release_timeout_seconds"):
        if not isinstance(cfg[key], (int, float)) or isinstance(cfg[key], bool) or not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"{key} must be positive and finite")
    if not 0 < cfg["mem_fraction_static"] < 1:
        raise ValueError("mem_fraction_static must be between zero and one")
    if cfg["direct_max_tokens"] != 102400 or cfg["direct_attempts"] != 1:
        raise ValueError("C25 requires one 102400-cap first answer")
    if cfg["direct_reasoning_effort"] != "xhigh" or not cfg["direct_second_guess"] or not cfg["direct_chain_tests"]:
        raise ValueError("C25 requires xhigh, chain-tests and second guess")
    if cfg["direct_slot_policy"] != "direct_first":
        raise ValueError("C25 requires LLM-first / NVARC-top slot priority")
    mask = cfg["prune_mask"].encode()
    if hashlib.sha256(mask).hexdigest() != cfg["prune_mask_sha256"]:
        raise ValueError("prune_mask differs from its explicit frozen SHA256")


def server_command(py, view, cfg):
    """Use C24's exact serving recipe, with only explicit SETTINGS substitutions."""
    validate_settings(cfg)
    argv = c24.server_command(view, cfg["llm_streams"])
    argv[0] = str(py)
    values = {"--served-model-name": cfg["served_model_name"], "--port": cfg["server_port"],
              "--context-length": cfg["max_context"], "--chunked-prefill-size": cfg["batched_tokens"],
              "--max-prefill-tokens": cfg["batched_tokens"], "--kv-cache-dtype": cfg["kv_dtype"],
              "--mem-fraction-static": cfg["mem_fraction_static"]}
    for flag, value in values.items():
        argv[argv.index(flag) + 1] = str(value)
    return argv + ["--reasoning-parser", "qwen3", "--sampling-defaults", "model"]


def stack_identity():
    """Read identity without importing Unsloth (which patches Torch on import)."""
    result = {"python": sys.executable, "sys_path": list(sys.path), "packages": {}}
    for name in ("torch", "unsloth", "transformers", "triton"):
        try:
            dist = importlib.metadata.distribution(name)
            path = Path(dist.locate_file(name + "/__init__.py")).resolve()
            result["packages"][name] = dict(version=dist.version, path=str(path),
                sha256=c24.sha(path) if path.is_file() else None)
        except importlib.metadata.PackageNotFoundError:
            result["packages"][name] = None
    return result


def gpu_rows(raw):
    rows = []
    for line in raw.splitlines():
        fields = [s.strip() for s in line.split(",")]
        if len(fields) != 5:
            raise ValueError("invalid GPU free-memory inventory")
        index, name, total, used, free = fields
        rows.append(dict(index=int(index), name=name, total_mib=int(total),
                         used_mib=int(used), free_mib=int(free)))
    if {r["index"] for r in rows} != set(range(4)) or len(rows) != 4 or any("L4" not in r["name"] for r in rows):
        raise ValueError("handoff requires all four physical L4 GPUs")
    return rows


def require_free_gpus(work, cfg, deadline):
    """Never kill an unowned process. Fail before SGLang if primary memory remains."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    end = min(deadline, time.time() + cfg["gpu_release_timeout_seconds"])
    last = None
    while time.time() < end:
        p = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,memory.free",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True,
                           timeout=max(.1, min(5, end - time.time())), check=True)
        last = gpu_rows(p.stdout)
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=max(.1, min(5, end-time.time())), check=True)
        compute_apps = [line.strip() for line in apps.stdout.splitlines() if line.strip()]
        passed = not compute_apps and all(r["used_mib"] <= cfg["gpu_max_used_mib_before_launch"] and
                     r["free_mib"] >= r["total_mib"] - cfg["gpu_max_used_mib_before_launch"] for r in last)
        atomic_json(work / "GPU_HANDOFF.json", dict(passed=passed, rows=last, unix=time.time(),
            max_used_mib=cfg["gpu_max_used_mib_before_launch"], all_four_checked=True,
            compute_applications=compute_apps, no_compute_processes=not compute_apps))
        if passed:
            return last
        time.sleep(min(1, max(0, end - time.time())))
    raise RuntimeError(f"NVARC/previous server did not release all four GPUs: {last}")


def valid_grid(g):
    return (isinstance(g, list) and 0 < len(g) <= 30 and all(isinstance(row, list) and
            len(row) == len(g[0]) and 0 < len(row) <= 30 and all(type(v) is int and 0 <= v <= 9 for v in row) for row in g))


def valid_submission(sub, challenges):
    return (isinstance(sub, dict) and set(sub) == set(challenges) and all(
        isinstance(sub[t], list) and len(sub[t]) == len(task["test"]) and all(
            isinstance(row, dict) and set(row) == {"attempt_1", "attempt_2"} and
            all(valid_grid(g) for g in row.values()) for row in sub[t]) for t, task in challenges.items()))


def merge_bank(primary, direct, challenges):
    """Keep two distinct valid grids in the frozen slot order, including holes."""
    merged = json.loads(json.dumps(primary))
    for t, rows in primary.items():
        for j, row in enumerate(rows):
            drows = direct.get(t, []) if isinstance(direct, dict) else []
            d = drows[j] if isinstance(drows, list) and j < len(drows) and isinstance(drows[j], dict) else {}
            ordered = []
            # Preserve the identity of each slot when the first answer is absent.
            for g in (d.get("attempt_1"), row["attempt_1"], d.get("attempt_2"), row["attempt_2"]):
                if valid_grid(g) and g != [[0]] and g not in ordered:
                    ordered.append(g)
            if d and any(valid_grid(g) and g != [[0]] for g in d.values()):
                merged[t][j] = {key: ordered[i] if i < len(ordered) else [[0]]
                                for i, key in enumerate(("attempt_1", "attempt_2"))}
    if not valid_submission(merged, challenges):
        raise ValueError("LLM merge changed submission shape or emitted an invalid grid")
    return merged


def load_records(path):
    rows = []
    if Path(path).is_file():
        lines = Path(path).read_text().splitlines()
        for index, line in enumerate(lines):
            try:
                rows.append(json.loads(line))
            except ValueError:
                # A killed writer may leave only its final append incomplete.
                if index != len(lines) - 1:
                    raise
    return rows


class TokenWatchdog:
    """Only native decode-token progress refreshes the stall timer."""
    def __init__(self, now, minutes):
        self.last_progress = now
        self.tokens = None
        self.stall_seconds = 60 * minutes
        self.restarts = 0

    def reason(self, now, alive, tokens):
        if not alive:
            return "server_died"
        if tokens is not None:
            if self.tokens is not None and tokens < self.tokens:
                return "decode_counter_reset"
            if self.tokens is not None and tokens > self.tokens:
                self.last_progress = now
            self.tokens = tokens
        if now - self.last_progress >= self.stall_seconds:
            return "no_generated_tokens"
        return None

    def restart(self, now):
        if self.restarts >= 1:
            raise RuntimeError("one server restart exhausted")
        self.restarts += 1
        self.last_progress, self.tokens = now, None


def client_command(py, bundle, panel, direct, cfg, hidden, now, deadline):
    visible_reserve = 300
    return [str(py), "-u", str(bundle / "scripts/direct_arm.py"),
        "--challenges", str(panel), "--out", str(direct), "--targets", str(direct / "targets.json"),
        "--base-url", f"http://127.0.0.1:{cfg['server_port']}", "--model", cfg["served_model_name"],
        "--effort", cfg["direct_reasoning_effort"] if hidden else cfg["direct_visible_reasoning_effort"],
        "--max-tokens", str(cfg["direct_max_tokens"] if hidden else cfg["direct_visible_max_tokens"]),
        "--attempts", "1", "--concurrency", str(cfg["llm_streams"]), "--seed-base", "20261013",
        "--template", str(bundle / "scripts/arcprize_system_prompt.txt"),
        "--deadline-seconds", str(max(1, int(deadline - now - (cfg["direct_launch_reserve_seconds"] if hidden else visible_reserve)))),
        "--hard-deadline-seconds", str(max(1, int(deadline - now - 60))),
        "--stream-tokens-per-second", str(cfg["direct_stream_tokens_per_second"]),
        "--min-useful-tokens", str(cfg["direct_min_useful_tokens"] if hidden else 1024),
        "--chain-tests", "--context-tokens", str(cfg["max_context"]),
        "--second-guess", "--second-guess-max-tokens", "16384", "--save-traces", "--resume",
        "--server-lost-seconds", str(SERVER_LOST_SECONDS), *([] if hidden else ["--no-think"])]


def worker_prepare(config, directory, deadline):
    """Executed only inside the isolated venv, after the NVARC process gate."""
    cfg = json.loads(Path(config).read_text())
    validate_settings(cfg)
    c24.WORK = Path(directory)
    env = c24.environment()
    env.update(C24_WORK=directory, C24_PRUNE_MASK=str(c24.WORK / "prune-mask.json"),
               C24_PRUNE_SHA256=cfg["prune_mask_sha256"])
    os.environ.update(env)
    root = Path(site.getsitepackages()[0]) / "sglang"
    if importlib.metadata.version("sglang") != "0.5.21":
        raise ValueError("stock SGLang 0.5.21 required")
    edits = [(root / "srt/models/qwen4_exp.py", prune.patch_model),
             (root / "srt/layers/attention/qwen_sparse_attn_backend.py", c24.patch_qsa),
             (root / "srt/layers/quantization/modelopt_quant.py", c24.patch_moe)]
    receipts = {}
    for path, patch in edits:
        patched = patch(path.read_text())
        if cfg["kv_dtype"] == "bf16" and patch is c24.patch_qsa:
            # Observation only; the stock QSA allocation/math path is unchanged.
            patched = patched.replace("k_buffer.dtype == v_buffer.dtype == torch.float8_e4m3fn",
                                      "k_buffer.dtype == v_buffer.dtype == torch.bfloat16")
            patched = patched.replace("kv='fp8_e4m3'", "kv='bf16'")
        path.write_text(patched)
        receipts[str(path.relative_to(root))] = c24.sha(path)
    atomic_json(c24.WORK / "source-patches.json", receipts)
    c24.run_cmd([sys.executable, str(Path(c24.__file__)), "--probe"], deadline,
                c24.WORK / "device-probe.log", env)
    plan = prune.load_plan(env["C24_PRUNE_MASK"], cfg["prune_mask_sha256"])
    bases = [p.parent for p in Path("/kaggle/input").rglob("config.json") if c24.sha(p) == prune.CONFIG_SHA]
    if len(bases) != 1:
        raise ValueError("attach exactly one frozen RadixArk model")
    view = c24.WORK / "checkpoint-view"
    receipt = prune.checkpoint_view(bases[0], view, plan)
    generation = view / "generation_config.json"
    if not generation.is_file():
        raise ValueError("checkpoint generation_config.json is required for model sampling defaults")
    receipt["generation_config"] = json.loads(generation.read_text())
    atomic_json(c24.WORK / "checkpoint-receipt.json", receipt)
    # Persist only compiler/cache/offline paths, never inherited credentials.
    allowed = {"CUDA_HOME", "CUDA_PATH", "TORCH_CUDA_ARCH_LIST", "PATH", "LD_LIBRARY_PATH", "HF_HOME",
               "HF_HUB_CACHE", "HF_DATASETS_CACHE", "TRANSFORMERS_CACHE", "TORCH_HOME", "WANDB_DIR",
               "KAGGLEHUB_CACHE", "SGLANG_CACHE_DIR", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH", "PYTHONPATH",
               "OMP_NUM_THREADS", "TOKENIZERS_PARALLELISM", "SGLANG_ENABLE_JIT_DEEPGEMM"}
    atomic_json(c24.WORK / "server-env.json", {k: env[k] for k in allowed})


class Controller:
    def __init__(self, cfg, info, bundle, working):
        validate_settings(cfg)
        self.cfg, self.info, self.bundle, self.working = cfg, info, Path(bundle), Path(working)
        self.work = self.working / cfg["run_id"]
        self.work.mkdir(parents=True, exist_ok=True)
        self.sg = self.work / "sglang"
        self.sg.mkdir(exist_ok=True)
        c24.WORK, c24.PORT = self.sg, cfg["server_port"]
        clock = json.loads((self.working / "nvarc_opencode_clock.json").read_text())
        self.started, self.hidden = float(clock["start"]), not info.get("enabled")
        limit = cfg["hidden_max_seconds"] if self.hidden else min(cfg["visible_max_seconds"], info["max_seconds"])
        reserve = cfg["hidden_archive_reserve_seconds"] if self.hidden else cfg["visible_archive_reserve_seconds"]
        self.deadline = min(float(clock["hard_stop"]), self.started + limit) - reserve
        self.server = self.runner = None
        self.stop = threading.Event()
        self.state = dict(schema="c25-nvarc38-flashnext-sglang-v1", status="starting", phases={},
                          query_labels_read=False, started_unix=self.started, deadline=self.deadline)
        self.watch = TokenWatchdog(time.time(), cfg["token_stall_minutes"])
        self.client_respawns = 0

    def event(self, kind, **values):
        c24.append(self.work / "WATCHDOG.jsonl", dict(kind=kind, unix=time.time(),
            ct=time.strftime("%Y-%m-%dT%H:%M:%S%z"), **values))

    def halt(self, process):
        if process is not None:
            c24.stop_group(process.pid, c24.identity(process.pid))
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                raise RuntimeError("owned child did not exit after SIGKILL")

    def capture_children(self):
        # Keep identities while the leader is alive, so a later leader crash
        # cannot strand its GPU workers after they are reparented to init.
        path = self.sg / "owned.json"
        with c24.LOCK:
            entries = json.loads(path.read_text()) if path.exists() else []
            seen = {(row["pid"], row["start"]) for row in entries}
            for process in (self.server, self.runner):
                if process is not None and process.poll() is None:
                    for pid, start in c24.descendants(process.pid):
                        if (pid, start) not in seen:
                            entries.append(dict(pid=pid, start=start))
                            seen.add((pid, start))
            atomic_json(path, entries)

    def hard_watchdog(self):
        while not self.stop.wait(max(.01, min(2, self.deadline - time.time()))):
            if time.time() >= self.deadline:
                self.event("global_deadline")
                c24.cleanup_owned()
                return

    def spawn(self, argv, log, env):
        with Path(log).open("a") as f:
            return c24.register(subprocess.Popen(argv, stdout=f, stderr=subprocess.STDOUT,
                env=env, start_new_session=True))

    def prepare(self):
        before = stack_identity()
        atomic_json(self.work / "NVARC_STACK_BEFORE.json", before)
        receipt = json.loads((self.working / "nvarc_primary_process_receipt.json").read_text())
        if (receipt.get("status") != "success" or receipt.get("process_returncode") != 0
                or receipt.get("starter_returncode") != 0):
            raise RuntimeError("NVARC has not finished successfully; refusing SGLang installation")
        require_free_gpus(self.work, self.cfg, self.deadline)
        self.env = clean_environment()
        self.env.update(C24_WORK=str(self.sg), C24_WHEELHOUSE_SHA256=self.cfg["wheel_manifest_sha256"],
                        C24_PRUNE_MASK=str(self.sg / "prune-mask.json"), C24_PRUNE_SHA256=self.cfg["prune_mask_sha256"])
        (self.sg / "prune-mask.json").write_text(self.cfg["prune_mask"])
        prune.load_plan(self.sg / "prune-mask.json", self.cfg["prune_mask_sha256"])
        setup_started = time.time()
        setup_end = min(self.deadline - 60, setup_started + self.cfg["server_startup_seconds"])
        c24.SETUP_SECONDS = max(1, setup_end - setup_started)
        # C24's installer inherits PYTHONPATH; sanitize it for *all* install steps.
        original = dict(os.environ)
        try:
            os.environ.clear()
            os.environ.update(self.env)
            self.py = c24.prepare_environment(setup_started)
        finally:
            os.environ.clear()
            os.environ.update(original)
        after = stack_identity()
        atomic_json(self.work / "NVARC_STACK_AFTER.json", dict(unchanged=before == after, before=before, after=after,
                    primary_finished_before_install=True, isolated_python=self.py))
        if before != after:
            raise RuntimeError("SGLang installation changed the parent NVARC stack")
        config = self.work / "SETTINGS.json"
        atomic_json(config, self.cfg)
        c24.run_cmd([self.py, __file__, "--worker-prepare", str(config), "--directory", str(self.sg),
                    "--deadline", str(setup_end)], setup_end, self.sg / "prepare.log", self.env)
        self.env.update(json.loads((self.sg / "server-env.json").read_text()))
        self.state["setup_seconds_before_load"] = time.time() - setup_started
        return setup_end

    def start_server(self, load_deadline):
        require_free_gpus(self.work, self.cfg, load_deadline)
        argv = server_command(self.py, self.sg / "checkpoint-view", self.cfg)
        log = self.sg / f"server-{self.watch.restarts}.log"
        atomic_json(self.sg / f"launch-{self.watch.restarts}.json", dict(argv=argv, unix=time.time(),
            recipe="C24 stock0.5.21 FA2 prune-load TP4 EP4 MTP0 host-FP8-PLE vision-off"))
        self.server = self.spawn(argv, log, self.env)
        while time.time() < load_deadline:
            self.capture_children()
            if self.server.poll() is not None:
                raise RuntimeError("server_died_during_load")
            try:
                info = json.loads(c24.request("/get_server_info", timeout=min(3, max(.1, load_deadline-time.time()))))
                c24.request("/health_generate", timeout=3)
                break
            except Exception:
                time.sleep(min(2, max(0, load_deadline - time.time())))
        else:
            raise TimeoutError("server_startup_deadline")
        atomic_json(self.sg / f"server-info-{self.watch.restarts}.json", info)
        smoke = json.loads(c24.request("/generate", dict(text="Explain why 1 + 1 = 2.",
            sampling_params=dict(max_new_tokens=8, ignore_eos=True, temperature=0)),
            timeout=max(.1, min(45, self.deadline-time.time()))))
        atomic_json(self.sg / f"smoke-{self.watch.restarts}.json", smoke)
        native = log.read_text(errors="replace")
        receipts = {}
        for marker in ("C24_PRUNE_LOADED ", "C24_QSA_FA2 ", "C24_QSA_BUFFERS ", "C24_MOE_MARLIN "):
            rows = [json.loads(x) for x in re.findall(re.escape(marker) + r"(\{[^\n]*\})", native)]
            if len({row["pid"] for row in rows}) != 4:
                raise ValueError(f"missing four-rank backend receipt: {marker}")
            receipts[marker.strip()] = rows
        receipts["C26_MARLIN_REPACK"] = c24.repack_receipts(native)
        atomic_json(self.sg / f"backend-receipts-{self.watch.restarts}.json", receipts)
        self.watch.last_progress = time.time()
        self.watch.tokens = c24.metrics()[0]["tokens"]
        self.event("server_ready", restarts=self.watch.restarts)

    def restart_reserve(self):
        return self.cfg["direct_launch_reserve_seconds"] if self.hidden else 180

    def can_restart(self):
        return self.watch.restarts < 1 and self.deadline - time.time() > self.restart_reserve()

    def server_healthy(self):
        """The server process lives and /health answers 200 within SERVER_LOST_SECONDS (vLLM answers 503 once its
        engine is dead and closes the port soon after); a single slow answer is not read as a death."""
        end = time.time() + SERVER_LOST_SECONDS
        while self.server is not None and self.server.poll() is None:
            try:
                c24.request("/health", timeout=10)
                return True
            except Exception:
                if time.time() >= end:
                    return False
                self.stop.wait(min(5, max(.01, end - time.time())))
        return False

    def restart_server(self, reason):
        self.event("restart_requested", reason=reason, completed_records=len(load_records(self.direct / "records.jsonl")),
                   previous_restarts=self.watch.restarts)
        self.bank()
        self.halt(self.runner)
        self.bank()
        self.halt(self.server)
        c24.cleanup_owned()
        self.runner = self.server = None
        if self.watch.restarts >= 1:
            raise RuntimeError("server failed after its one permitted restart")
        if self.deadline - time.time() <= self.restart_reserve():
            raise TimeoutError("insufficient residual clock for a server restart")
        self.watch.restart(time.time())
        self.start_server(min(self.deadline - 60, time.time() + self.cfg["server_startup_seconds"]))
        self.event("restart_complete", reason=reason, restarts=self.watch.restarts,
                   resume_checkpoint=str(self.direct / "resume-state.json"))

    def bank(self):
        # Authoritative resume snapshot is published before the public bank.
        checkpoint = self.direct / "resume-state.json"
        path = checkpoint if checkpoint.is_file() else self.direct / "submission.json"
        if path.is_file():
            obj = json.loads(path.read_text())
            direct = obj["submission"] if path == checkpoint else obj
            merged = merge_bank(self.primary, direct, self.challenges)
            atomic_json(self.working / "submission.json", merged)

    def run(self):
        self.direct = self.work / "direct"
        self.direct.mkdir(exist_ok=True)
        # The unchanged acceptance cell selects its eight direct checks by this
        # journal's presence, including when installation or startup fails.
        (self.direct / "records.jsonl").touch(exist_ok=True)
        try:
            self.primary = json.loads((self.working / "nvarc_submission.json").read_text())
            challenge_path = (Path(self.info["challenge_path"]) if not self.hidden else next(
                p for p in (Path('/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_test_challenges.json'),
                            Path('/kaggle/input/arc-prize-2026-arc-agi-2/arc-agi_test_challenges.json')) if p.is_file()))
            raw = json.loads(challenge_path.read_text())
            self.challenges = {t: {"train": task["train"], "test": [{"input": q["input"]} for q in task["test"]]}
                               for t, task in raw.items()}
            if not valid_submission(self.primary, self.challenges):
                raise ValueError("NVARC handoff is not a complete valid submission")
            if json.loads((self.working / "submission.json").read_text()) != self.primary:
                raise ValueError("root bank differs from the audited NVARC handoff")
            panel = self.work / "input-only-challenges.json"
            atomic_json(panel, self.challenges)
            # Same priority for every task: the existing client sorts whole task
            # chains by serialized input size. No confidence/solution ordering.
            atomic_json(self.direct / "targets.json", [[t, j, 0] for t, task in self.challenges.items()
                                                        for j in range(len(task["test"]))])
            reserve = 180 if not self.hidden else 4200
            if self.deadline - time.time() < reserve:
                self.state["status"] = "insufficient_residual_time_before_server_start"
                return self.state
            timer = threading.Thread(target=self.hard_watchdog, daemon=True, name="c25-hard-deadline")
            timer.start()
            setup_end = self.prepare()
            try:
                self.start_server(setup_end)
            except (RuntimeError, TimeoutError) as exc:
                self.restart_server(str(exc))
            while time.time() < self.deadline:
                if self.runner is None:
                    argv = client_command(self.py, self.bundle, panel, self.direct, self.cfg, self.hidden,
                                          time.time(), self.deadline)
                    self.runner = self.spawn(argv, self.direct / "direct.log", self.env)
                    self.event("client_started", argv=argv, restarts=self.watch.restarts)
                self.bank()
                self.capture_children()
                try:
                    sample, _ = c24.metrics()
                    c24.append(self.work / "TOKEN_PROGRESS.jsonl", sample)
                    tokens = sample["tokens"]
                except Exception as exc:
                    self.event("metrics_unavailable", error=str(exc)[:200])
                    tokens = None
                reason = self.watch.reason(time.time(), self.server.poll() is None, tokens)
                if reason:
                    self.restart_server(reason)
                    continue
                if self.runner.poll() is not None:
                    code = self.runner.returncode
                    retry_client = code == SERVER_LOST_EXIT and self.client_respawns < 1
                    healthy = self.server_healthy() if self.can_restart() or retry_client else None
                    if healthy is False and self.can_restart():
                        # 27-Oct a8 box run: a GPU fault killed the engine while the API process lingered, the client
                        # failed every request (its whole tail on refused connections) and exited 0 within seconds,
                        # before the decode-stall check could fire: 3 h of clock unused. The one restart applies here
                        # too; the respawned client resumes from its checkpoint and journal.
                        self.event("client_exit_server_unhealthy", returncode=code)
                        self.restart_server("client_exit_server_unhealthy")
                        continue
                    if healthy and retry_client:
                        # the client lost the server, which answers again: the same server, a resumed client
                        self.client_respawns += 1
                        self.event("client_respawn", returncode=code, respawns=self.client_respawns)
                        self.runner = None
                        continue
                    self.state["phases"]["competition"] = dict(returncode=self.runner.returncode, restarts=self.watch.restarts)
                    self.state["status"] = "competition_predictions_banked" if self.runner.returncode == 0 else "competition_phase_incomplete"
                    break
                self.stop.wait(min(self.cfg["poll_seconds"], max(.01, self.deadline-time.time())))
            else:
                self.state["status"] = "budget_censored"
        except BaseException as exc:
            self.state.update(status="error", error=f"{type(exc).__name__}: {exc}")
            self.event("controller_error", error=self.state["error"])
        finally:
            self.stop.set()
            c24.cleanup_owned()
            if hasattr(self, "primary") and hasattr(self, "challenges") and valid_submission(self.primary, self.challenges):
                self.bank()
                if not valid_submission(json.loads((self.working / "submission.json").read_text()), self.challenges):
                    atomic_json(self.working / "submission.json", self.primary)
            rows = load_records(self.direct / "records.jsonl")
            # A killed client can leave an incomplete final append. Normalize
            # it after children stop so the original acceptance reader can run.
            journal = self.direct / "records.jsonl"
            temporary = journal.with_name(journal.name + ".tmp")
            temporary.write_text("".join(json.dumps(row) + "\n" for row in rows))
            temporary.replace(journal)
            self.state.update(finished_unix=time.time(), elapsed_seconds=time.time()-self.started,
                server_restarts=self.watch.restarts, requests=len(rows), parsed=sum(r.get("parsed") is True for r in rows),
                completion_tokens=sum((r.get("usage") or {}).get("completion_tokens", 0) or 0 for r in rows))
            atomic_json(self.work / "FINAL_RECEIPT.json", self.state)
            print(json.dumps(self.state, indent=2), flush=True)
        return self.state


def run(cfg, info, bundle, working=Path('/kaggle/working')):
    return Controller(cfg, info, bundle, working).run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-prepare", type=Path, required=True)
    parser.add_argument("--directory", required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    worker_prepare(args.worker_prepare, args.directory, args.deadline)
