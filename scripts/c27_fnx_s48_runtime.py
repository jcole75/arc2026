"""C27: NVARC 38.61 + Flash-Next stack48 (Son, 22-Oct): C26's controller and fast-load path with our measured
Flash-Next serving config instead of Jack's keep-384 TP4.

The serving launch and env come from the bundle dataset's s48_config.py (the eval120 arm int8-skip4-fuse-lmh8-hcd-
embed-mix: keep340_tau, INT8 dense / lm_head / HC down, skip-4 fused refill, DP2 x TP2 + EP4, 48 lanes, INT4 KV,
774 tok/s steady and 16.7 solved/h on eval120), the same module the overlay build notebook booted and packed caches
with. Everything else is C26: NVARC first, venv / overlay / cache fast load, the client, the follow-up gate, the
merge and the clocks.
Visible runs only (visible_speed_minutes > 0): after the unchanged four-task acceptance client, the same server
runs a full-lane speed check on the public evaluation tasks (hidden-mode client flags, no NVARC gate) until the
visible deadline, logging vLLM metrics (fnx_s48_speedcheck.py). It writes only under <run_id>/speed/; the
submission bank never sees it. The hidden rerun never runs it.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import c26_flashnext_vllm_runtime as c26

c25 = c26.c25
_C26_CLIENT = c26._client_dispatch
EVAL_ROOTS = (Path("/kaggle/input/competitions/arc-prize-2026-arc-agi-2"), Path("/kaggle/input/arc-prize-2026-arc-agi-2"))


def _speed_inputs(direct: Path):
    """Input-only public evaluation challenges + targets for the speed check, and the solutions path (scoring)."""
    root = next((r for r in EVAL_ROOTS if (r / "arc-agi_evaluation_challenges.json").is_file()), None)
    if root is None:
        return None
    raw = json.loads((root / "arc-agi_evaluation_challenges.json").read_text())
    speed = direct.parent / "speed"
    speed.mkdir(exist_ok=True)
    panel = speed / "input-only-challenges.json"
    c25.atomic_json(panel, {t: {"train": task["train"], "test": [{"input": q["input"]} for q in task["test"]]}
                            for t, task in raw.items()})
    c25.atomic_json(speed / "targets.json", [[t, j, 0] for t, task in raw.items() for j in range(len(task["test"]))])
    sol = root / "arc-agi_evaluation_solutions.json"
    return panel, speed, (sol if sol.is_file() else None)


def scheduler_args(cfg) -> list[str]:
    """Son, 23-Oct: keep playing each puzzle until it has an answer, then second tries shortest first. direct_arm's
    --adaptive-cap (cut at the soft cap only while fresh puzzles wait, else think on in place with the answer forced
    before the context limit), --long-lanes (how many may run past the soft cap at once), --tail-priority finish and
    --tail-force-tokens (a resumed output answers at its limit). C26 adds --tail-pass / --tail-resume / --tail-priority
    from the same cfg; a later --tail-max-tries overrides C26's 2."""
    if not cfg.get("direct_adaptive_cap"):
        return []
    return ["--adaptive-cap", str(cfg["direct_adaptive_cap"]),
            "--adaptive-answer-tokens", str(cfg.get("direct_adaptive_answer_tokens", 4096)),
            "--long-lanes", str(cfg.get("direct_long_lanes", 0)),
            "--tail-force-tokens", str(cfg.get("direct_tail_force_tokens", 2048)),
            "--tail-max-tries", str(cfg.get("direct_tail_max_tries", 2))]


def with_template(argv: list[str], bundle, cfg) -> list[str]:
    """cfg direct_template (relative to the inline bundle) replaces the client's --template: e.g. the minimal prompt
    of Jack's 24-Oct harness rounds (scripts/fnx_prompt_minimal.txt: -15 to -19% thinking tokens, solves >= the ARC
    Prize prompt in rounds 1-3)."""
    if cfg.get("direct_template") and "--template" in argv:
        argv[argv.index("--template") + 1] = str(Path(bundle) / cfg["direct_template"])
    return argv


TAIL_FLAGS = {"--tail-pass": 0, "--tail-resume": 0, "--tail-max-tries": 1, "--tail-tokens-per-second": 1,
              "--tail-priority": 1, "--tail-resume-total": 1, "--tail-branch": 1, "--tail-min-tokens": 1}


def without_tail(argv: list[str]) -> list[str]:
    """The client argv minus the tail pass (flag -> number of values it takes)."""
    out, i = [], 0
    while i < len(argv):
        if argv[i] in TAIL_FLAGS:
            i += 1 + TAIL_FLAGS[argv[i]]
            continue
        out.append(argv[i])
        i += 1
    return out


def client_command(py, bundle, panel, direct, cfg, hidden, now, deadline):
    argv = with_template(_C26_CLIENT(py, bundle, panel, direct, cfg, hidden, now, deadline), bundle, cfg)
    if not hidden and cfg.get("visible_tail") is False:
        # Son, 24-Oct: a shorter rehearsal. The public panel checks first answers and follow-ups; the tail's resumes
        # and reruns on four tasks took ~15 of a 33-minute rehearsal and are covered by the eval boxes
        argv = without_tail(argv)
    if hidden:
        argv += scheduler_args(cfg)
    if hidden or not cfg.get("visible_speed_minutes"):
        return argv
    inputs = _speed_inputs(Path(direct))
    if inputs is None:
        return argv
    speed_panel, speed_dir, sol = inputs
    speed = with_template(_C26_CLIENT(py, bundle, speed_panel, speed_dir, cfg, True, now, deadline), bundle, cfg) \
        + scheduler_args(cfg)
    for flag in ("--nvarc-submission",):  # public tasks: no NVARC handoff to gate on
        if flag in speed:
            i = speed.index(flag)
            del speed[i:i + 2]
    i = speed.index("--concurrency")
    speed[i + 1] = str(cfg["llm_streams"] + 1)  # lanes + 1, so the lanes never drain
    wrapper = Path(bundle) / "scripts" / "fnx_s48_speedcheck.py"
    return [py, str(wrapper), "--acceptance", json.dumps(argv), "--speed", json.dumps(speed),
            "--deadline-unix", str(deadline - 600), "--minutes", str(cfg["visible_speed_minutes"]),
            "--out", str(speed_dir), "--base-url", f"http://127.0.0.1:{cfg['server_port']}"] + (
        ["--solutions", str(sol)] if sol else [])


c25.client_command = client_command


def _ple_files(hybrid: Path) -> set:
    """Shard files holding only PLE table rows (the loader reads them last)."""
    wmap = json.loads((hybrid / "model.safetensors.index.json").read_text())["weight_map"]
    by = {}
    for name, f in wmap.items():
        by.setdefault(f, []).append("ngram_embedding.shard_" in name)
    return {f for f, flags in by.items() if all(flags)}


# Host-memory fix for this machine, not a serving knob: the PLE table page-locked at its exact size (arc2_fnx_load
# ple_pin.py): 4 x 25.6 GB = 102 GB for DP2 x TP2 instead of torch's power-of-two 4 x 32 GiB = 137 GB (v3, 22-Oct:
# an engine died 3.5 min into the load under the 185.8 GB container limit)
LOAD_ENV = {"ARC2_FNX_PLE_REGISTER": "1"}
# server log lines that mean the engine is gone while the API server lingers (v3: 23 min from the first to its exit)
FATAL_LOAD = ("Engine core initialization failed", "[shutdown] Executor:", "EngineCore failed to start",
              "died unexpectedly", "WorkerProc initialization failed")


def _cgroup_memory() -> dict:
    """Container memory now (GB): current (anon + page cache + kernel), anon (incl. pinned host memory), file."""
    out = {}
    for p in ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
        try:
            out["current"] = round(int(Path(p).read_text()) / 1e9, 1)
            break
        except (OSError, ValueError):
            pass
    for p in ("/sys/fs/cgroup/memory.stat", "/sys/fs/cgroup/memory/memory.stat"):
        try:
            stat = dict(l.split() for l in Path(p).read_text().splitlines() if len(l.split()) == 2)
        except (OSError, ValueError):
            continue
        for k, name in (("anon", "anon"), ("rss", "anon"), ("file", "file"), ("cache", "file"), ("shmem", "shmem"),
                        ("unevictable", "unevictable")):
            if k in stat and name not in out:
                out[name] = round(int(stat[k]) / 1e9, 1)
        break
    return out


class HostMemory:
    """Samples the container's memory every `every` s into a jsonl; peak() gives the maxima since the last reset."""

    def __init__(self, path: Path, every: float = 5.0):
        import threading

        self.path, self.every, self.peaks, self.stop = path, every, {}, threading.Event()
        threading.Thread(target=self._run, daemon=True, name="c27-host-memory").start()

    def _run(self):
        with open(self.path, "a") as fh:
            while not self.stop.is_set():
                s = _cgroup_memory()
                for k, v in s.items():
                    self.peaks[k] = max(self.peaks.get(k, 0), v)
                fh.write(json.dumps({"unix": round(time.time(), 1), **s}) + "\n")
                fh.flush()
                self.stop.wait(self.every)

    def peak(self, reset: bool = False) -> dict:
        out = dict(self.peaks)
        if reset:
            self.peaks = {}
        return out


class Controller(c26.Controller):
    def spawn(self, argv, log, env):
        """C25's spawn, plus, while the server loads, a log watch: on an engine-death line the server's process group
        gets SIGTERM, so C26's load loop sees the death at once and the one restart can still run."""
        import os
        import signal
        import threading

        proc = super().spawn(argv, log, env)
        if not getattr(self, "_loading", False):
            return proc

        def watch():
            with open(log, "rb") as fh:
                while getattr(self, "_loading", False) and proc.poll() is None:
                    line = fh.readline()
                    if not line:
                        time.sleep(1)
                        continue
                    text = line.decode("utf-8", "replace")
                    hit = next((m for m in FATAL_LOAD if m in text), None)
                    if hit:
                        self.event("fatal_log_line", marker=hit, line=text.strip()[:300])
                        time.sleep(5)  # let the dying engine write its traceback
                        # v4: the API server sat out SIGTERM in vLLM's 600 s engine-startup wait; SIGKILL after 15 s
                        for sig, wait in ((signal.SIGTERM, 15), (signal.SIGKILL, 0)):
                            try:
                                os.killpg(proc.pid, sig)
                            except OSError:
                                return
                            for _ in range(wait):
                                if proc.poll() is not None:
                                    return
                                time.sleep(1)
                        return

        threading.Thread(target=watch, daemon=True, name="c27-load-watch").start()
        return proc

    def start_server(self, load_deadline):
        if not hasattr(self, "mem"):
            self.mem = HostMemory(self.sg / "host-memory.jsonl")
        self.mem.peak(reset=True)
        self._loading = True
        t = time.time()
        try:
            super().start_server(load_deadline)
        finally:
            self._loading = False
            self.event("load_host_memory_peak_gb", restarts=self.watch.restarts, seconds=round(time.time() - t),
                       limit_gb=self.host_memory().get("memory.max"), **self.mem.peak())

    def prepare(self):
        """C26's prepare, plus a path without the overlay input: the stack48 checkpoint is then built here from the
        mounted hybrid with the bundle's prune_experts.py + requant_dense.py (the code the measured runs used) and
        served by vLLM's stock loader. With the overlay build's output attached, C26's fast path runs unchanged."""
        import os
        import subprocess

        before = c25.stack_identity()
        c25.atomic_json(self.work / "NVARC_STACK_BEFORE.json", before)
        if not self.cfg.get("fnx_only"):  # fnx_only (Son, 24-Oct): no NVARC in the entry, nothing to wait for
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
        bundle = c26.find_bundle()
        saved_path = list(sys.path)
        sys.path.insert(0, str(bundle))
        import kaggle_fast as kf
        import s48_config

        self.kf, self.s48 = kf, s48_config
        inputs = kf.locate()
        for k in ("hybrid", "venv", "bundle"):
            if k not in inputs:
                raise ValueError(f"missing fast-load input: {k}")
        self.overlay = "overlay" in inputs
        self.event("fastload_inputs", has_overlay=self.overlay, **{k: str(v) for k, v in inputs.items()})
        parts = sorted(inputs["venv"].glob("venv-*-of-*.tar"))
        if not parts:
            raise ValueError("venv tar parts missing")
        vp = kf.Prefetch([(str(q), 0, q.stat().st_size) for q in parts], 192, chunk=16 << 20)
        vp.run()
        self.event("venv_cached", gb=round(vp.bytes / 1e9, 2), seconds=round(vp.t_end - vp.t_start, 1))
        hybrid = inputs["hybrid"]
        if self.overlay:
            ranges = kf.prefetch_ranges(inputs["overlay"], hybrid)
        else:  # the dense and expert shards first (the pruner reads them), PLE after
            ple = _ple_files(hybrid)
            shards = sorted(hybrid.glob("*.safetensors"), key=lambda f: f.name in ple)
            ranges = [(str(f), 0, f.stat().st_size) for f in shards]
        self.prefetch = kf.Prefetch(ranges, kf.STREAMS)
        self.prefetch.start()
        self.event("venv_extracted", **kf.extract_venv(inputs["venv"]))
        os.environ["JOB_DIR"] = str(bundle)
        os.environ.setdefault("ARC2_FNX_PARALLEL_SPAWN", "1")
        kf.libcuda_link_dir()
        import fnx_boot as fb

        self.fb = fb
        sys.path[:] = saved_path
        self.event("wheels", installed=kf.install_wheels(bundle, fb.PY))
        if "cache" in inputs:
            self.event("cache_restored", **c26.restore_cache(kf, inputs["cache"]))
        if self.overlay:
            kf.model_dir(inputs["overlay"], hybrid)
        else:
            self.materialize(fb, kf, bundle, hybrid)
        self.py = str(fb.PY)
        env = dict(fb.ENV_BASE, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                   ARC2_FNX_PARALLEL_SPAWN="1", PYTHONPATH=str(Path(__file__).parent), PYTHONNOUSERSITE="1",
                   PYTHONUNBUFFERED="1", TZ="America/Chicago", **LOAD_ENV, **s48_config.server_env(bundle))
        env.pop("PYTHONHOME", None)
        site = Path(str(fb.PY)).parents[1] / "lib"  # as C26: the venv's CUDA libs on the loader path
        libdirs = sorted(str(p) for p in site.glob("python3*/site-packages/nvidia/*/lib"))
        if libdirs:
            env["LD_LIBRARY_PATH"] = ":".join(libdirs + [env.get("LD_LIBRARY_PATH", "")]).rstrip(":")
        self.env = env
        self.event("s48_config", overlay=self.overlay, env=s48_config.server_env(bundle), load_env=LOAD_ENV,
                   argv=s48_config.server_argv(self.py, kf.MODEL_DIR, self.cfg["server_port"], overlay=self.overlay))
        after = c25.stack_identity()
        c25.atomic_json(self.work / "NVARC_STACK_AFTER.json", dict(unchanged=before == after, before=before, after=after,
                        primary_finished_before_install=True, isolated_python=self.py))
        if before != after:
            raise RuntimeError("the Flash-Next environment changed the parent NVARC stack")
        c25.atomic_json(self.work / "SETTINGS.json", self.cfg)
        self.state["setup_seconds_before_load"] = time.time() - setup_started
        return setup_end

    def materialize(self, fb, kf, bundle: Path, hybrid: Path):
        """keep340_tau + INT8 requant into /tmp, linked at kaggle_fast.MODEL_DIR (the stock loader reads it)."""
        import subprocess

        pruned, quant = fb.MODELS / "k340tau", fb.MODELS / "k340tau_q8lmhcd"
        log = self.sg / "materialize.log"
        t = time.time()
        pf = getattr(self, "prefetch", None)
        if pf is not None:  # v1 (22-Oct): the single-threaded pruner racing the prefetch for gcsfuse took 65 min
            pf.join()
            self.event("prefetch_done", gb=round(pf.bytes / 1e9, 1), seconds=round(time.time() - t, 1))
        # v1: the notebook's PYTHONPATH shadowed the venv's torch; run the venv like C26 runs the server
        env = dict(fb.ENV_BASE, PYTHONPATH="", PYTHONNOUSERSITE="1")
        env.pop("PYTHONHOME", None)
        if not (quant / "REQUANT_RECEIPT.json").exists():
            if not (pruned / "PRUNE_RECEIPT.json").exists():
                subprocess.run([sys.executable, str(bundle / "prune_experts.py"), str(hybrid), str(bundle / self.s48.MASK),
                                str(pruned), "--allow-uneven"], check=True, stdout=open(log, "a"), stderr=subprocess.STDOUT)
            self.event("pruned", seconds=round(time.time() - t))
            subprocess.run([str(fb.PY), str(bundle / "requant_dense.py"), str(pruned), str(quant), "--bits", "8",
                            "--modules", self.s48.REQUANT_MODULES, "--clip"], check=True, stdout=open(log, "a"),
                           stderr=subprocess.STDOUT, env=env)
        link = kf.MODEL_DIR
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink() or link.is_file():
            link.unlink()
        elif link.exists():
            import shutil

            shutil.rmtree(link)
        link.symlink_to(quant, target_is_directory=True)
        self.event("materialized", seconds=round(time.time() - t), model=str(quant))

    def host_memory(self) -> dict:
        """RAM, /dev/shm and the container's memory limit: two DP engines each pin a PLE replica (~51 GB) on the host."""
        import shutil

        facts = {}
        try:
            facts["shm_free_gb"] = round(shutil.disk_usage("/dev/shm").free / 1e9, 1)
            facts["shm_total_gb"] = round(shutil.disk_usage("/dev/shm").total / 1e9, 1)
        except OSError as exc:
            facts["shm_error"] = repr(exc)[:120]
        for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes",
                  "/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
            try:
                v = Path(p).read_text().strip()
                facts[Path(p).name] = round(int(v) / 1e9, 1) if v.isdigit() else v
            except OSError:
                pass
        try:
            mem = dict(l.split(":", 1) for l in Path("/proc/meminfo").read_text().splitlines())
            for k in ("MemTotal", "MemAvailable", "Shmem", "Cached"):
                facts[k + "_gb"] = round(int(mem[k].split()[0]) / 1e6, 1)
        except (OSError, KeyError, ValueError):
            pass
        return facts

    def server_argv(self):
        argv = self.s48.server_argv(self.py, self.kf.MODEL_DIR, self.cfg["server_port"], overlay=self.overlay)
        mem = self.host_memory()
        engram = getattr(self.s48, "KAGGLE_ENGRAM", None)
        if engram is not None:
            # v6 (22-Oct): one shared PLE copy from the first boot (s48_config.KAGGLE_ENGRAM: v4/v5 measured 6.8 vs 21
            # min to ready); a restart keeps it and pins it the stock way, the layout v4's restart served with
            argv[argv.index("--engram-config") + 1] = json.dumps(engram)
            if self.watch.restarts >= 1:
                for k in LOAD_ENV:
                    self.env.pop(k, None)
            self.event("ple_sharing", engram=engram, restarts=self.watch.restarts,
                       exact_pinning=all(k in self.env for k in LOAD_ENV), **mem)
            return argv
        if self.watch.restarts >= 1:
            # Son, 22-Oct: if the second engine runs out of host memory, one shared PLE copy (same values). Through
            # /dev/shm when it holds the table (no per-step cost) and the stock loader serves; vLLM refuses
            # dp_shared_memory with --load-format fnx_overlay (v3), so the overlay path shards it across all four ranks.
            shm = not self.overlay and mem.get("shm_free_gb", 0) >= 60
            mode = "dp_shared_memory" if shm else "embedding_across_dp"
            argv[argv.index("--engram-config") + 1] = json.dumps({"cpu_offload": True, mode: True})
            # the fallback pins the one copy the stock way (4 x 16 GiB, rounded, = 69 GB), so it does not depend on
            # the exact-size pinning that v4 adds
            for k in LOAD_ENV:
                self.env.pop(k, None)
            self.event("ple_sharing", mode=mode, **mem)
        else:
            self.event("host_memory", **mem)
        return argv


def run(cfg, info, bundle, working=Path('/kaggle/working')):
    c26.ACTIVE["vllm"] = True
    try:
        return Controller(cfg, info, bundle, working).run()
    finally:
        c26.ACTIVE["vllm"] = False
