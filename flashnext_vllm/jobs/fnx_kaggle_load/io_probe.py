#!/usr/bin/env python3
"""Kaggle 4x L4 I/O probe: how fast /kaggle/input (gcsfuse) delivers a large attached dataset.

Runs as the single cell of a short notebook (make_kaggle_load.py probe). Prints one JSON line per measurement and
writes /kaggle/working/io_probe.json. The dataset is cut into 64 MB chunks handed out from one queue, so no test
reads a byte another test read (every read is cold):
  s<N>   N parallel streams for a fixed window, each stream one open + sequential 16 MB reads of one chunk
  reopen a chunk read cold earlier, read again through a new open (does the page cache survive a re-open?)
plus container facts (time since container start, CPUs, RAM, /dev/shm, mounts) and /tmp + /dev/shm write rates.
Env: PROBE_DATASET (default the public W4A16 + FP8-PLE hybrid), PROBE_WINDOW_S (default 12).
"""
import json
import os
import queue
import subprocess
import threading
import time
from pathlib import Path

T0 = time.time()
OUT = Path("/kaggle/working")
RESULTS = {}
CHUNK = 64 << 20
BUF = 16 << 20


def emit(key, **kw):
    RESULTS[key] = kw
    print(json.dumps({"t": round(time.time() - T0, 1), "probe": key, **kw}), flush=True)
    (OUT / "io_probe.json").write_text(json.dumps(RESULTS, indent=1) + "\n")


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        return repr(exc)


def facts():
    boot = None
    try:  # container start = start time of PID 1
        hz = os.sysconf("SC_CLK_TCK")
        start_ticks = int(Path("/proc/1/stat").read_text().split(")")[1].split()[19])
        uptime = float(Path("/proc/uptime").read_text().split()[0])
        boot = round(uptime - start_ticks / hz, 1)
    except Exception:  # noqa: BLE001
        pass
    emit("facts", seconds_since_container_start=boot, nproc=os.cpu_count(), free=sh("free -g"),
         meminfo=sh("grep -E 'MemTotal|MemAvailable|Shmem|HugePages_Total|Dirty' /proc/meminfo"),
         df=sh("df -h / /tmp /dev/shm /kaggle/working /kaggle/input 2>&1"),
         mounts=sh("mount | grep -E 'kaggle|shm|/tmp' | head -20"), gpus=sh("nvidia-smi -L"),
         cpu=sh("lscpu | grep -E 'Model name|^CPU\\(s\\)|Thread|NUMA node\\(s\\)'"), python=sh("python3 -V; which python3"),
         pkgs=sh("python3 -m pip list 2>/dev/null | grep -i -E '^(torch|vllm|triton|uv|flashinfer|transformers) '"),
         tools=sh("for t in zstd pigz lz4 pv aria2c; do printf '%s=' $t; command -v $t || echo none; done"),
         ulimit=sh("ulimit -n; ulimit -l"), inputs=sh("ls /kaggle/input /kaggle/input/* 2>&1 | head -20"),
         dirty=sh("sysctl vm.dirty_ratio vm.dirty_background_ratio 2>&1"), kernel=sh("uname -r"))


def find_dataset() -> Path:
    want = os.environ.get("PROBE_DATASET", "qwen3-8-flash-next-w4a16-fp8ple-albucino")
    hits = sorted(Path("/kaggle/input").rglob("model.safetensors.index.json"))
    hits = [h for h in hits if want in str(h)] or hits
    if not hits:
        raise SystemExit("no checkpoint under /kaggle/input")
    return hits[0].parent


def read_range(path, off, n, stop=None):
    buf = bytearray(BUF)
    mv = memoryview(buf)
    got = 0
    with open(path, "rb", buffering=0) as fh:
        fh.seek(off)
        while got < n and not (stop and stop.is_set()):
            k = fh.readinto(mv[: min(BUF, n - got)])
            if not k:
                break
            got += k
    return got


def window(q, streams, seconds, label, done_chunks):
    """N streams pull fresh chunks for `seconds`; returns GB/s over the window (in-flight chunks are finished)."""
    lock, counter = threading.Lock(), [0]
    stop = threading.Event()

    def worker():
        while not stop.is_set():
            try:
                p, off, n = q.get_nowait()
            except queue.Empty:
                return
            got = read_range(p, off, n)
            with lock:
                counter[0] += got
                done_chunks.append((p, off, n))

    t = time.time()
    ths = [threading.Thread(target=worker, daemon=True) for _ in range(streams)]
    for th in ths:
        th.start()
    time.sleep(seconds)
    stop.set()
    for th in ths:
        th.join()
    dt = time.time() - t
    emit(label, streams=streams, gb=round(counter[0] / 1e9, 2), seconds=round(dt, 1),
         gb_per_s=round(counter[0] / dt / 1e9, 3), chunks_left=q.qsize())


def write_rate(path, gb, fsync):
    t = time.time()
    flag = "conv=fsync" if fsync else ""
    out = sh(f"dd if=/dev/zero of={path} bs=16M count={gb * 64} {flag} 2>&1 | tail -1")
    dt = time.time() - t
    sh(f"rm -f {path}")
    return {"gb": gb, "fsync": fsync, "seconds": round(dt, 1), "gb_per_s": round(gb * 1.073741824 / dt, 3), "dd": out}


def main():
    facts()
    ckpt = find_dataset()
    files = sorted(ckpt.glob("*.safetensors"), key=lambda p: p.name)
    emit("dataset", path=str(ckpt), files=len(files), gb=round(sum(f.stat().st_size for f in files) / 1e9, 1),
         first_ls_seconds=round(time.time() - T0, 1))
    q = queue.Queue()
    chunks = [(f, o, min(CHUNK, f.stat().st_size - o)) for f in files for o in range(0, f.stat().st_size, CHUNK)]
    # interleave files so every window spreads over many files (as a per-rank loader would)
    chunks.sort(key=lambda c: (c[1], c[0].name))
    for c in chunks:
        q.put(c)
    done = []
    win = float(os.environ.get("PROBE_WINDOW_S", "12"))
    for n in (1, 4, 16, 32, 64, 128, 192):
        if q.empty():
            break
        window(q, n, win if n > 1 else 2 * win, f"s{n}", done)
    if done:
        p, off, n = done[len(done) // 2]
        t = time.time()
        got = read_range(p, off, n)
        dt = time.time() - t
        emit("reopen", gb=round(got / 1e9, 3), seconds=round(dt, 2), gb_per_s=round(got / dt / 1e9, 3))
        # 8 earlier chunks at once through new opens
        sel = done[-8:]
        t = time.time()
        ths = [threading.Thread(target=read_range, args=c) for c in sel]
        for th in ths:
            th.start()
        for th in ths:
            th.join()
        dt = time.time() - t
        emit("reopen8", gb=round(sum(c[2] for c in sel) / 1e9, 3), seconds=round(dt, 2),
             gb_per_s=round(sum(c[2] for c in sel) / dt / 1e9, 3))
    emit("free_after_reads", free=sh("free -g"))
    emit("writes", tmp_nofsync=write_rate("/tmp/io_probe_w.bin", 8, False), tmp_fsync=write_rate("/tmp/io_probe_w.bin", 8, True),
         shm=write_rate("/dev/shm/io_probe_w.bin", 4, False))
    emit("done", seconds=round(time.time() - T0, 1))


if __name__ == "__main__":
    main()
