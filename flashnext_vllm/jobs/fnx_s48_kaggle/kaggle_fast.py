#!/usr/bin/env python3
"""Kaggle 4x L4: Flash-Next keep-384 (Jack's prune25) on our INT4 stack, from notebook start to a served smoke
completion as fast as the inputs allow, with a phase table. Lossless: the same weights byte for byte (fnx_overlay
manifest, checked on the box) and the same serving argv as the speed thread's "full" config.

Inputs found under /kaggle/input by marker file:
  hybrid    model.safetensors.index.json of the public W4A16 + FP8-PLE hybrid (read in place, never copied)
  overlay   fnx_overlay.json (+ overlay-*.safetensors: the INT4-requantized dense, config, tokenizer)
  venv      venv_manifest.json + venv-NN-of-MM.tar (kaggle_venv_build.py output: offline vLLM 0.30)
  cache     cache_manifest.json + boot_cache_pack.tar (compile caches from an earlier run of this script), optional
  bundle    this script, fnx_boot.py and the plugin wheels
What runs, overlapped:
  t=0  the venv tar parts into the page cache with 128 streams (it is on the critical path)
  then prefetch: FNX_PREFETCH_STREAMS (128) parallel 64 MB reads of exactly the byte ranges the 4 ranks will load (dense and
       experts first, PLE last) into the page cache (gcsfuse: ~70 MB/s per stream, ~3 GB/s at 128 streams; the
       page cache survives the loader's re-open)
  then venv: the tar parts extracted in parallel to /tmp/arc2/venv; plugin wheels unzipped into it; caches restored
  then vLLM (fnx_boot.fnx_server_argv, --load-format fnx_overlay), ready poll every 0.5 s, smoke
FNX_MODE=cold additionally runs a short deep-prompt workload (lazy Triton JITs) and saves every compile cache as
/kaggle/working/cache/boot_cache_pack.tar for the next run. Results: /kaggle/working/fnx/phases.json.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

T0 = time.time()
MODE = os.environ.get("FNX_MODE", "warm")
STREAMS = int(os.environ.get("FNX_PREFETCH_STREAMS", "128"))
CHUNK = 64 << 20
TMP = Path(os.environ.setdefault("TMP_DIR", "/tmp/arc2"))
OUT = Path(os.environ.setdefault("OUT_DIR", "/kaggle/working/fnx"))
MODEL_DIR = TMP / "models" / "k384"  # the same path on the box and in every run: compile caches key on it
CACHE_DIRS = ("vllm", "triton", "inductor", "flashinfer", "nv", "xdg", "humming")
PORT = 8043
BASE = f"http://127.0.0.1:{PORT}"
EVENTS = []
OUT.mkdir(parents=True, exist_ok=True)


def now():
    return round(time.time() - T0, 2)


def event(kind, **kw):
    row = {"t": now(), "event": kind, **kw}
    EVENTS.append(row)
    print(json.dumps(row), flush=True)
    with open(OUT / "kaggle_events.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")


def container_age():
    try:
        hz = os.sysconf("SC_CLK_TCK")
        start = int(Path("/proc/1/stat").read_text().split(")")[1].split()[19])
        return round(float(Path("/proc/uptime").read_text().split()[0]) - start / hz, 1)
    except Exception:  # noqa: BLE001
        return None


def locate() -> dict:
    """Marker files at most 5 levels under /kaggle/input (datasets, notebook outputs, models)."""
    want = {"hybrid": "model.safetensors.index.json", "overlay": "fnx_overlay.json", "venv": "venv_manifest.json",
            "cache": "cache_manifest.json", "bundle": "kaggle_fast.py"}
    found = {}
    stack = [(Path("/kaggle/input"), 0)]
    while stack:
        d, depth = stack.pop()
        try:
            names = os.listdir(d)
        except OSError:
            continue
        for k, marker in want.items():
            hint = os.environ.get("FNX_CACHE_HINT") if k == "cache" else None
            if marker in names and k not in found and (not hint or hint in str(d)):
                if k == "hybrid" and ("fnx_overlay.json" in names or "fnx_mtp_draft.json" in names):
                    continue  # an overlay dir, or the MTP drafter (its own model.safetensors.index.json)
                found[k] = d
        if depth < 5:
            stack += [(d / n, depth + 1) for n in names if not n.endswith((".safetensors", ".tar", ".json", ".py"))
                      and (d / n).is_dir()]
    return found


# ---------------------------------------------------------------- prefetch
class Prefetch(threading.Thread):
    """Read byte ranges with many parallel sequential streams, discarding the data (page cache warm-up)."""

    def __init__(self, ranges, streams, chunk=CHUNK):
        super().__init__(daemon=True)
        self.jobs = []
        for path, off, n in ranges:
            pos = 0
            while pos < n:
                k = min(chunk, n - pos)
                self.jobs.append((path, off + pos, k))
                pos += k
        self.streams, self.bytes, self.lock = streams, 0, threading.Lock()
        self.total = sum(j[2] for j in self.jobs)
        self.t_start = self.t_end = None

    def run(self):
        self.t_start = time.time()
        it = iter(self.jobs)

        def work():
            buf = bytearray(16 << 20)
            mv = memoryview(buf)
            while True:
                with self.lock:
                    j = next(it, None)
                if j is None:
                    return
                path, off, n = j
                try:
                    with open(path, "rb", buffering=0) as fh:
                        fh.seek(off)
                        got = 0
                        while got < n:
                            k = fh.readinto(mv[: min(len(buf), n - got)])
                            if not k:
                                break
                            got += k
                except OSError:
                    got = 0
                with self.lock:
                    self.bytes += got

        ths = [threading.Thread(target=work, daemon=True) for _ in range(self.streams)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        self.t_end = time.time()


def prefetch_ranges(overlay: Path, hybrid: Path, ple: bool = False) -> list:
    """Every byte range any rank's loader reads, merged per file (through holes up to 16 MB): dense + experts, and
    the PLE rows only if `ple` (by default the ranks read those straight into their pinned tables at load time: the
    pinned allocation, ~67 GB of the 186 GB cgroup, would evict them from the page cache first)."""
    man = json.loads((overlay / "fnx_overlay.json").read_text())
    roots = {"hybrid": hybrid, "overlay": overlay}
    skip = re.compile(os.environ.get("ARC2_FNX_OVERLAY_SKIP", r"^model\.visual\."))
    main, ple_r = [], []
    for t in man["tensors"]:
        if skip.search(t["name"]):
            continue
        dst = ple_r if "ngram_embedding.shard_" in t["name"] else main
        dst += [(str(roots[s] / f), off, n) for s, f, off, n in t["pieces"]]

    def merge(rs):
        rs.sort()
        out = []
        for p, off, n in rs:
            if out and out[-1][0] == p and off <= out[-1][1] + out[-1][2] + (16 << 20):
                out[-1][2] = max(out[-1][2], off + n - out[-1][1])
            else:
                out.append([p, off, n])
        return [tuple(r) for r in out]

    return merge(main) + (merge(ple_r) if ple else [])


# ---------------------------------------------------------------- env
def extract_venv(venv_dir: Path) -> dict:
    """Part 00 (every directory entry + its files) first, then the other parts in parallel; a part that fails
    (stderr printed) is extracted once more on its own."""
    parts = sorted(venv_dir.glob("venv-*-of-*.tar"))
    t = time.time()

    def untar(group):
        procs = [(p, subprocess.Popen(["tar", "-xf", str(p), "-C", "/"], stderr=subprocess.PIPE, text=True))
                 for p in group]
        bad = []
        for p, proc in procs:
            err = proc.communicate()[1]
            if proc.returncode:
                print(f"tar {p.name} rc={proc.returncode}: {err[-800:]}", flush=True)
                bad.append(p)
        return bad

    bad = untar(parts[:1]) + untar(parts[1:])
    for p in parts:  # extracted: their page cache is dead weight under the 186 GB cgroup limit
        try:
            fd = os.open(p, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        except OSError:
            pass
    retried = [p.name for p in bad]
    bad = [p for p in bad if untar([p])]
    if bad:
        raise SystemExit(f"venv extract failed: {[p.name for p in bad]}")
    return {"parts": len(parts), "gb": round(sum(p.stat().st_size for p in parts) / 1e9, 2),
            "seconds": round(time.time() - t, 1), "retried": retried}


def install_wheels(bundle: Path, py: Path) -> list:
    site = subprocess.run([str(py), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                          capture_output=True, text=True, check=True).stdout.strip()
    got = []
    for whl in sorted(bundle.glob("arc2_fnx_*.whl")):
        with zipfile.ZipFile(whl) as z:  # a pure-python wheel is a zip of the site-packages tree
            z.extractall(site)
        got.append(whl.name)
    return got


def extract_cache(cache_dir: Path) -> dict:
    t = time.time()
    with tarfile.open(cache_dir / "boot_cache_pack.tar") as tf:
        tf.extractall(TMP / "cache")
    return {"mb": round((cache_dir / "boot_cache_pack.tar").stat().st_size / 1e6, 1), "seconds": round(time.time() - t, 1)}


def model_dir(overlay: Path, hybrid: Path):
    shutil.rmtree(MODEL_DIR, ignore_errors=True)
    MODEL_DIR.mkdir(parents=True)
    for f in overlay.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors"):
            shutil.copy2(f, MODEL_DIR / f.name)
    (MODEL_DIR / "fnx_overlay_roots.json").write_text(json.dumps({"hybrid": str(hybrid), "overlay": str(overlay)}))


def libcuda_link_dir() -> str | None:
    """FlashInfer JIT-links its sampler with -lcuda; Kaggle exposes only libcuda.so.1 (the box has libcuda.so).
    Point the link-time search path at the toolkit's stub, or at a libcuda.so symlink to the real driver library."""
    stub = Path("/usr/local/cuda/lib64/stubs/libcuda.so")
    d = TMP / "lib"
    d.mkdir(parents=True, exist_ok=True)
    target = None
    if stub.exists():
        target = stub
    else:  # the driver library the container runtime mounts (Kaggle: /usr/local/nvidia/lib64)
        dirs = [x for x in os.environ.get("LD_LIBRARY_PATH", "").split(":") if x] + [
            "/usr/local/nvidia/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/local/cuda/compat"]
        cands = [Path(x) / "libcuda.so.1" for x in dirs if (Path(x) / "libcuda.so.1").exists()]
        target = cands[0] if cands else None
    if target is None:
        return None
    link = d / "libcuda.so"
    if not link.exists():
        link.symlink_to(target)
    os.environ["LIBRARY_PATH"] = f"{d}:{os.environ['LIBRARY_PATH']}" if os.environ.get("LIBRARY_PATH") else str(d)
    return str(target)


class MemSampler(threading.Thread):
    """RAM and cgroup memory every 2 s (mem.jsonl); oom_kill counts say whether the kernel killed anything."""

    def __init__(self):
        super().__init__(daemon=True)
        self.stop, self.peak = threading.Event(), {}

    @staticmethod
    def read():
        row = {"t": now()}
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            if k in ("MemAvailable", "Cached", "Mlocked", "Shmem", "Dirty"):
                row[k + "_gb"] = round(int(v.split()[0]) / 1e6, 1)
        for f in ("memory.current", "memory.max"):
            try:
                v = Path("/sys/fs/cgroup", f).read_text().strip()
                row[f] = v if v == "max" else round(int(v) / 1e9, 1)
            except OSError:
                pass
        try:
            ev = dict(line.split() for line in Path("/sys/fs/cgroup/memory.events").read_text().splitlines())
            row["oom_kill"] = int(ev.get("oom_kill", 0))
        except OSError:
            pass
        return row

    def run(self):
        with open(OUT / "mem.jsonl", "a") as fh:
            while not self.stop.is_set():
                r = self.read()
                fh.write(json.dumps(r) + chr(10))
                fh.flush()
                for k, v in r.items():
                    if isinstance(v, (int, float)) and k != "t":
                        self.peak[k] = min(self.peak.get(k, v), v) if "Avail" in k else max(self.peak.get(k, v), v)
                self.stop.wait(2.0)


# ---------------------------------------------------------------- server
def health() -> bool:
    try:
        with urllib.request.urlopen(BASE + "/health", timeout=2) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


LOG_PATTERNS = {
    "weights_s": r"Loading weights took ([\d.]+) seconds",
    "model_load_s": r"Model loading took [\d.]+ GiB memory and ([\d.]+) seconds",
    "torch_compile_s": r"torch\.compile takes ([\d.]+) s in total",
    "compile_cache_load_s": r"Directly load the compiled graph\(s\).*?took ([\d.]+) s",
    "graph_capture_s": r"Graph capturing finished in ([\d.]+) secs",
    "init_engine_s": r"init engine \(profile, create kv cache, warmup model\) took ([\d.]+) s",
    "flashinfer_jit": r"(?i)(flashinfer.*(jit|compil|build)[^\n]{0,80})",
}


def server_phases(log: Path) -> dict:
    text = log.read_text(errors="replace")
    out = {}
    for k, rx in LOG_PATTERNS.items():
        hits = re.findall(rx, text)
        if hits:
            out[k] = [h if isinstance(h, str) else h[0] for h in hits][:4]
    marks = []
    for line in text.splitlines():
        if "ARC2_FNX_LOAD " in line:
            try:
                m = json.loads(line.split("ARC2_FNX_LOAD ", 1)[1])
                m["t_rel"] = round(m["t"] - T0, 1)
                marks.append(m)
            except ValueError:
                pass
    out["load_markers"] = marks
    out["triton_jit_during_inference"] = len(re.findall(r"Triton kernel JIT compilation during inference", text))
    return out


def post_json(path, body, timeout=600):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main():
    event("start", mode=MODE, container_age_s=container_age(), pid=os.getpid())
    gpus = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
    if gpus.count("L4") != 4:
        raise SystemExit("expected 4x L4, got:\n" + gpus)
    mem = MemSampler()
    mem.start()
    inputs = locate()
    event("located", **{k: str(v) for k, v in inputs.items()})
    for k in ("hybrid", "overlay", "venv", "bundle"):
        if k not in inputs:
            raise SystemExit(f"missing input: {k}")
    hybrid, overlay, bundle = inputs["hybrid"], inputs["overlay"], inputs["bundle"]
    # the venv is on the critical path: its tar parts first with every stream (page cache), then the weights
    parts = sorted(inputs["venv"].glob("venv-*-of-*.tar"))
    vp = Prefetch([(str(q), 0, q.stat().st_size) for q in parts], 192, chunk=16 << 20)
    vp.run()
    event("venv_cached", gb=round(vp.bytes / 1e9, 2), seconds=round(vp.t_end - vp.t_start, 1))
    ranges = prefetch_ranges(overlay, hybrid, ple=os.environ.get("FNX_PREFETCH_PLE") == "1")
    pf = Prefetch(ranges, STREAMS)
    pf.start()
    event("prefetch_started", gb=round(pf.total / 1e9, 1), streams=STREAMS)
    v = extract_venv(inputs["venv"])
    event("venv_ready", **v)
    os.environ["JOB_DIR"] = str(bundle)
    event("libcuda", target=libcuda_link_dir())
    # vLLM's CLI uses spawn (fork is refused anyway: CUDA is initialized in the API server); each spawned worker
    # re-imports vLLM (~10 s) and spawn's blocking pipe write makes the 4 workers start one after another
    os.environ.setdefault("ARC2_FNX_PARALLEL_SPAWN", "1")
    sys.path.insert(0, str(bundle))
    import fnx_boot as fb  # after JOB_DIR / OUT_DIR / TMP_DIR: its ENV_BASE puts every cache under TMP/cache

    event("wheels", installed=install_wheels(bundle, fb.PY))
    if "cache" in inputs and MODE != "cold":
        event("cache_restored", **extract_cache(inputs["cache"]))
    model_dir(overlay, hybrid)
    event("model_dir_ready", path=str(MODEL_DIR))
    sizes = [g for g in (1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64)]  # fnx_lanes.graphs(64)
    argv = fb.fnx_server_argv(MODEL_DIR, PORT, 64, 8192, 0.96, sizes, "int4_per_token_head",
                              extra_args=["--attention-config", json.dumps({"indexer_kv_dtype": "fp8"}),
                                          "--load-format", "fnx_overlay"])
    env = dict(fb.ENV_BASE, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_PLE_CPU_OFFLOAD="1",
               OMP_NUM_THREADS="4", ARC2_FNX_LOAD_DIAG="1", ARC2_FNX_QSA_FP8KV="1", ARC2_FNX_QUANT_HC="1")
    for k in ("ARC2_FNX_PLE_DEFER", "ARC2_FNX_LOAD_THREADS", "ARC2_FNX_LOAD_INFLIGHT_GB", "ARC2_FNX_PLE_DIRECT",
              "ARC2_FNX_PARAM_HASHES", "ARC2_FNX_STARTUP_TRACE", "ARC2_FNX_PARALLEL_SPAWN"):  # hashes: per-rank weight sha256s, compared with the box's stock load
        if os.environ.get(k):
            env[k] = os.environ[k]
    log = OUT / "server.log"
    proc = subprocess.Popen(list(map(str, argv)), stdout=open(log, "a"), stderr=subprocess.STDOUT, env=env,
                            start_new_session=True)
    event("server_launched", argv=" ".join(map(str, argv[1:]))[:1200])
    ready = False
    while time.time() - T0 < float(os.environ.get("FNX_READY_TIMEOUT", "2400")):
        if proc.poll() is not None:
            event("server_died", code=proc.returncode, tail=log.read_text(errors="replace").splitlines()[-30:])
            break
        if health():
            ready = True
            break
        if pf.t_end and not getattr(pf, "_logged", False):
            pf._logged = True
            event("prefetch_done", gb=round(pf.bytes / 1e9, 1), seconds=round(pf.t_end - pf.t_start, 1),
                  gb_per_s=round(pf.bytes / 1e9 / max(pf.t_end - pf.t_start, 1e-3), 2))
        time.sleep(0.5)
    if ready:
        event("server_ready")
        t = time.time()
        try:
            r = post_json("/v1/completions", {"model": "fnx", "prompt": "The capital of France is", "max_tokens": 16,
                                              "temperature": 0})
            event("smoke_done", seconds=round(time.time() - t, 2), completion=r["choices"][0]["text"][:80])
        except Exception as exc:  # noqa: BLE001
            event("smoke_failed", error=repr(exc)[:300])
        fb.smoke(BASE, OUT / "smoke.json")  # + the chat check (17 * 23 with reasoning), after the clock stops
    if pf.t_end and not getattr(pf, "_logged", False):
        event("prefetch_done", gb=round(pf.bytes / 1e9, 1), seconds=round(pf.t_end - pf.t_start, 1))
    event("memory", **mem.peak, now=mem.read())
    phases = {"mode": MODE, "ready": ready, "events": EVENTS, "server": server_phases(log),
              "free_gb": subprocess.run(["free", "-g"], capture_output=True, text=True).stdout}
    (OUT / "phases.json").write_text(json.dumps(phases, indent=1) + "\n")
    if ready and MODE == "cold":  # lazily compiled kernels (prefill, conv, gating) into the cache before packing
        code = ("import json, sys, pathlib\nsys.path.insert(0, %r)\nimport depth_load\n"
                "p = depth_load.build_prompts(pathlib.Path(%r), pathlib.Path(%r), 6, 16000)\n"
                "json.dump(p, open(%r, 'w'))\n") % (str(bundle), str(bundle / "arc-agi-2_training_challenges.json"),
                                                     str(MODEL_DIR), str(TMP / "jit_prompts.json"))
        subprocess.run([str(fb.PY), "-c", code], check=False)
        import depth_load

        t = time.time()
        depth_load.run_level(BASE, "fnx", json.loads((TMP / "jit_prompts.json").read_text()), 6, 300, 256,
                             OUT / "jit_workload.jsonl", once=True)
        event("jit_workload", seconds=round(time.time() - t, 1), triton_jit=server_phases(log)["triton_jit_during_inference"])
    try:
        os.killpg(proc.pid, 2)
        proc.wait(timeout=90)
    except Exception:  # noqa: BLE001
        os.killpg(proc.pid, 9)
    if MODE == "cold":
        dst = Path("/kaggle/working/cache")
        dst.mkdir(parents=True, exist_ok=True)
        with tarfile.open(dst / "boot_cache_pack.tar", "w") as tf:
            for sub in CACHE_DIRS:
                if (TMP / "cache" / sub).exists():
                    tf.add(TMP / "cache" / sub, arcname=sub)
        sizes = {s: round(sum(f.stat().st_size for f in (TMP / "cache" / s).rglob("*") if f.is_file()) / 1e6, 1)
                 for s in CACHE_DIRS if (TMP / "cache" / s).exists()}
        (dst / "cache_manifest.json").write_text(json.dumps({"dirs_mb": sizes, "model_dir": str(MODEL_DIR),
                                                             "argv": " ".join(map(str, argv[1:]))}, indent=1) + "\n")
        event("cache_packed", mb=round((dst / "boot_cache_pack.tar").stat().st_size / 1e6, 1), dirs_mb=sizes)
    event("end")


if __name__ == "__main__":
    main()
