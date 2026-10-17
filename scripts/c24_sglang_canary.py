#!/usr/bin/env python3
"""C24 self-contained runtime. Embedded verbatim; never executed locally on GPU.

First notebook cell writes placeholder output and starts --watchdog. All clocks
include installation/loading. Native decode counters, not text chunks, measure
aggregate throughput. Per-request completion counters measure individual streams.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import http.client
import importlib.metadata
import fcntl
import json
import math
import os
from pathlib import Path
import platform
import re
import signal
import shutil
import statistics
import subprocess
import sys
import threading
import time
import traceback

WORK = Path(os.environ.get("C24_WORK", "/kaggle/working/c24"))
PORT = 8024
PHASE_SECONDS = 1200
TOTAL_SECONDS = 9000  # Retain the bounded 70-minute setup/load allowance.
SETUP_SECONDS = 6000
DEPTH = 59000
CONTEXT = 98304
OUTPUT_CAP = 32768
STOCK_SHA = "ac300998eb6b1afcb2971b31317b66ef12891003bdf9d1a5c7e34f9d4e3dcf0d"
QSA_SHA = "feea3aa2c1f099ef42fd4ac833e2ca13f0566ab68ab078a2886880b02ef22cf8"
MODELOPT_SHA = "46c384bc0c13622927570abfb28d4536dc1bb214fe91abec70522f8e36831ea3"
MARLIN_FP4_SHA = "a9011b5af7f8c9d25755d2ea4125e9fbdad06b862138be3ca27c85fc2f8a8e08"
LOCK = threading.RLock()
_C26_MODEL = None


def memory_budget(experts, total_bytes=23659151360, reserve_gib=2.75):
    """C26 meta-verified resident tensors; measured total, assumed runtime reserve.

    Fixed nonexpert bytes include the shared 64 MiB FP32 RoPE cache; router,
    per-expert/global input scales and 48 L4 Marlin workspaces are separate.
    All three masks and four ranks are checked by c26_sglang_memory_audit.py.
    """
    if experts not in (448, 384, 320, 256) or total_bytes <= 0 or reserve_gib < 0:
        raise ValueError("unsupported C26 memory budget")
    weights = (3565142170 + 48 * experts * 3 * 2560 * 640 * 9 // (4 * 16)
               + experts * (48 * 2560 * 2 + 624) + 48 * 58 * 4 * 4)
    state = 32 * 2**20
    target = math.floor(total_bytes * .97)
    pool = max(0, target - weights - math.ceil(reserve_gib * 2**30))
    unit = 59008 * 6912 + state
    resident = pool // unit
    return dict(experts=experts, experts_per_rank=experts // 4, visible_bytes=total_bytes,
        final_tensor_bytes=weights, allocation_target_bytes=target, reserve_gib=reserve_gib,
        cache_and_state_bytes=pool, growing_bytes_per_token_rank=6912,
        state_allowance_bytes_per_stream=state, page_rounded_depth=59008,
        configured_request_slots=resident, operational_resident_59k=resident,
        stream_bytes_at_59k=unit, measured=False,
        classification="C26 exact meta tensor storage; assumed runtime/state reserve; no device fit measurement")


def model_memory_receipt(model, stage):
    """Record real registered/derived storage before/after loading and repacking."""
    import torch
    import weakref
    global _C26_MODEL
    _C26_MODEL = weakref.ref(model)
    seen, rows = {}, []
    for module_name, module in model.named_modules(remove_duplicate=False):
        for kind, registry in (("parameter", module._parameters), ("buffer", module._buffers),
                               ("tensor_attribute", vars(module))):
            for local, tensor in registry.items():
                if not isinstance(tensor, torch.Tensor):
                    continue
                name = (module_name + "." if module_name else "") + local
                storage = tensor.untyped_storage()
                key = storage._cdata
                first = key not in seen
                if first:
                    seen[key] = name
                rows.append(dict(name=name, kind=kind, shape=list(tensor.shape), dtype=str(tensor.dtype),
                    device=str(tensor.device), logical_bytes=tensor.numel() * tensor.element_size(),
                    storage_owner=seen[key], unique_storage_bytes=storage.nbytes() if first else 0))
    total = sum(r["unique_storage_bytes"] for r in rows if r["device"].startswith("cuda"))
    obj = dict(pid=os.getpid(), stage=stage, gpu_tensor_bytes=total,
        allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
        global_peak_allocated=torch.cuda.max_memory_allocated(), tensors=rows)
    save(Path(os.environ["C24_WORK"]) / f"memory-{stage}-{os.getpid()}.json", obj)
    print("C26_MODEL_MEMORY " + json.dumps({k: v for k, v in obj.items() if k != "tensors"}), flush=True)


def repack_receipts(native):
    rows = [json.loads(x) for x in re.findall(r"C26_MARLIN_REPACK (\{[^\n]*\})", native)]
    pids = {r["pid"] for r in rows}
    if len(pids) != 4:
        raise ValueError("need C26 repack receipts on all four ranks")
    for pid in pids:
        rank_rows = [r for r in rows if r["pid"] == pid]
        layers = {int(re.search(r"layers\.(\d+)\.mlp\.experts$", r["layer"])[1]) for r in rank_rows}
        if layers != set(range(48)) or len(rank_rows) != 48:
            raise ValueError("need exactly 48 C26 repacked layers on each rank")
        if any(r["storage_reused"] != dict(w13_weight=True, w13_scale=True, w2_weight=True, w2_scale=True)
               or r["weight_dtype"] != "torch.int32" or r["scale_dtype"] != "torch.float8_e4m3fn" for r in rank_rows):
            raise ValueError("C26 storage reuse or final NVFP4 encoding changed")
    return rows


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with LOCK:
        temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        temp.replace(path)


def append(path, value):
    with LOCK, Path(path).open("a") as f:
        f.write(json.dumps(value, allow_nan=False) + "\n")


def event(kind, **kwargs):
    obj = dict(unix=time.time(), ct=time.strftime("%Y-%m-%dT%H:%M:%S%z"), kind=kind, **kwargs)
    append(WORK / "events.jsonl", obj)
    print(json.dumps(obj), flush=True)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def identity(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def register(proc):
    path = WORK / "owned.json"
    with LOCK, (WORK / "owned.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        owned = json.loads(path.read_text()) if path.exists() else []
        owned.append(dict(pid=proc.pid, start=identity(proc.pid)))
        save(path, owned)
    return proc


def descendants(pid):
    result = []
    try:
        children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
    except OSError:
        return result
    for item in children:
        child = int(item)
        try:
            stat = Path(f"/proc/{child}/stat").read_text().rsplit(")", 1)[1].split()
            if int(stat[1]) != pid:
                continue
            result.extend(descendants(child))
            result.append((child, stat[19]))
        except (OSError, IndexError):
            continue
    return result


def stop_group(pid, start):
    if start is None or identity(pid) != start:
        return
    children = descendants(pid)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        # Include an owned worker that created its own session/process group.
        for child, child_start in children:
            if identity(child) == child_start:
                try:
                    os.kill(child, sig)
                except ProcessLookupError:
                    pass
        if identity(pid) == start:
            try:
                os.killpg(pid, sig)
            except ProcessLookupError:
                pass
        if sig == signal.SIGTERM:
            time.sleep(2)


def cleanup_owned():
    path = WORK / "owned.json"
    entries = json.loads(path.read_text()) if path.exists() else []
    targets, roots = {}, []
    for item in entries:
        pid, start = item["pid"], item["start"]
        if pid == os.getpid() or start is None or identity(pid) != start:
            continue
        roots.append((pid, start))
        targets.update(descendants(pid))
        targets[pid] = start
    # A single grace period keeps the hard wall cap independent of process count.
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid, start in targets.items():
            if identity(pid) == start:
                try:
                    os.kill(pid, sig)
                except ProcessLookupError:
                    pass
        for pid, start in roots:
            if identity(pid) == start:
                try:
                    os.killpg(pid, sig)
                except ProcessLookupError:
                    pass
        if targets and sig == signal.SIGTERM:
            time.sleep(2)


def watchdog(deadline):
    while time.time() < deadline and not (WORK / "DONE").exists():
        time.sleep(min(1, max(.01, deadline - time.time())))
    if (WORK / "DONE").exists():
        return
    save(WORK / "timeout.json", dict(fired=time.time(), deadline=deadline, total_cap_seconds=TOTAL_SECONDS))
    cleanup_owned()


def telemetry(deadline):
    """Read-only hardware/host samples during install, load and timed arms."""
    while time.time() < deadline and not (WORK / "DONE").exists():
        row = dict(unix=time.time())
        try:
            row["gpu_csv"] = subprocess.run(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total,memory.used,utilization.gpu,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
            row["host_meminfo"] = {k: int(v.split()[0]) * 1024 for k, v in
                (line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
                if k in ("MemTotal", "MemAvailable", "Cached", "SwapFree")}
            for name in ("memory.current", "memory.peak", "memory.max"):
                f = Path("/sys/fs/cgroup") / name
                if f.exists():
                    row["cgroup_" + name] = f.read_text().strip()
            append(WORK / "resources.jsonl", row)
        except Exception as exc:
            append(WORK / "resources.jsonl", dict(unix=time.time(), error=str(exc)))
        time.sleep(min(15, max(.01, deadline - time.time())))


def run_cmd(args, deadline, log, env=None):
    if deadline <= time.time():
        raise TimeoutError("setup deadline exhausted")
    with Path(log).open("a") as f:
        f.write(json.dumps(args) + "\n")
        proc = register(subprocess.Popen(args, stdout=f, stderr=subprocess.STDOUT,
                                        env=env, start_new_session=True))
        try:
            code = proc.wait(timeout=max(1, deadline - time.time()))
            if code:
                raise RuntimeError(f"command failed ({code}); see {log}")
        finally:
            if proc.poll() is None:
                stop_group(proc.pid, identity(proc.pid))


def request(path, body=None, timeout=6):
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    try:
        conn.request("POST" if body is not None else "GET", path,
                     body=json.dumps(body) if body is not None else None,
                     headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        data = r.read()
        if r.status != 200:
            raise RuntimeError(f"{path} HTTP {r.status}: {data[:160]!r}")
        return data
    finally:
        conn.close()


def parse_metrics(raw, mtp_steps=0):
    """TP4/DP1 emits one scheduler series. Reject duplicate-rank inflation."""
    series = {}
    for line in raw.splitlines():
        m = re.fullmatch(r'(sglang:[\w:]+)(?:\{(.*)\})?\s+(\S+)(?:\s+\d+)?', line)
        if not m:
            continue
        labels = dict(re.findall(r'(\w+)="([^"\\]*(?:\\.[^"\\]*)*)"', m[2] or ""))
        if labels.get("priority", "") or labels.get("mode", "decode") != "decode":
            continue
        v = float(m[3])
        if math.isfinite(v):
            series.setdefault(m[1], []).append((labels, v))
    names = dict(tokens="realtime_tokens_total", running="num_running_reqs", queued="num_queue_reqs",
                 retractions="num_retracted_requests_total", kv_usage="full_token_usage",
                 bottleneck_usage="token_usage", kv_used="kv_used_tokens", kv_free="kv_available_tokens",
                 mamba_used="mamba_used_tokens", decode_sum_seq_lens="decode_sum_seq_lens")
    out, missing = {}, []
    for key, suffix in names.items():
        rows = series.get("sglang:" + suffix, [])
        if not rows and suffix != "realtime_tokens_total":
            # 10-17: SGLang only exports some series (e.g. num_retracted_requests_total) after the first event.
            missing.append(suffix)
            out[key] = 0.0
            continue
        if len(rows) != 1:
            raise ValueError(f"need one DP1 native series for {suffix}, got {rows}")
        out[key] = rows[0][1]
    if mtp_steps:
        for key in ("spec_accept_length", "spec_accept_rate"):
            rows = series.get("sglang:" + key, [])
            if len(rows) > 1:
                raise ValueError(f"need one DP1 native series for {key}, got {rows}")
            # Speculative gauges also appear lazily. Missing is not acceptance=0.
            out[key] = rows[0][1] if rows else None
    return out


def metrics(mtp_steps=0):
    raw = request("/metrics").decode()
    return dict(unix=time.time(), **parse_metrics(raw, mtp_steps)), raw


def wheelhouse(root):
    candidates = list(Path(root).rglob("c24-wheelhouse-manifest.json"))
    if len(candidates) != 1:
        raise RuntimeError("attach exactly the prepared C24 offline wheelhouse dataset")
    base = candidates[0].parent
    expected_manifest = os.environ.get("C24_WHEELHOUSE_SHA256", "")
    if not re.fullmatch(r"[0-9a-f]{64}", expected_manifest) or sha(candidates[0]) != expected_manifest:
        raise ValueError("wheelhouse manifest differs from the notebook's frozen digest")
    m = json.loads(candidates[0].read_text())
    if m.get("status") != "cpu-validated-device-unverified" or m.get("cuda") != "13.0":
        raise ValueError("wheelhouse is not complete for the C24 CUDA13.0 lane")
    if m["python"] != f"{sys.version_info.major}.{sys.version_info.minor}":
        raise ValueError("wheelhouse Python ABI mismatch")
    if tuple(map(int, platform.libc_ver()[1].split("."))) < tuple(map(int, m["minimum_glibc"].split("."))):
        raise ValueError("Kaggle glibc is older than the actual packaged binaries")
    expected = m["files"]
    found = {p.name for p in (base / "wheels").glob("*.whl")}
    if found != set(expected):
        raise ValueError("wheelhouse file set differs from manifest")
    for name, info in expected.items():
        p = base / "wheels" / name
        if p.stat().st_size != info["bytes"] or sha(p) != info["sha256"]:
            raise ValueError(f"corrupt wheel: {name}")
    stock = next(v for k, v in expected.items() if k.startswith("sglang-0.5.21-"))
    if stock["sha256"] != STOCK_SHA:
        raise ValueError("stock SGLang wheel identity changed")
    save(WORK / "wheelhouse-receipt.json", dict(manifest_sha256=sha(candidates[0]), **m))
    return base


def prefetch_weights():
    """10-17: cold Kaggle model mounts read ~1-2 min per shard serially (63 min observed); warm loads take ~9 min.
    Read every safetensors shard once, 16 in parallel, into the page cache while pip installs."""
    shards = sorted(str(p) for p in Path("/kaggle/input").rglob("*.safetensors"))
    log = open(WORK / "prefetch.log", "w")
    proc = subprocess.Popen(["xargs", "-0", "-P", "16", "-n", "1", "sh", "-c", 'cat "$0" > /dev/null'],
                            stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    proc.stdin.write("\0".join(shards).encode()); proc.stdin.close()
    save(WORK / "prefetch.json", dict(shards=len(shards), started=time.time(), pid=proc.pid))
    return proc


def prepare_environment(started):
    # No user/site package mutation; install into a fresh owned environment.
    deadline = started + SETUP_SECONDS
    prefetch_weights()
    inventory = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
        "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10, check=True).stdout
    rows = [r.split(",") for r in inventory.splitlines() if r.strip()]
    if len(rows) != 4 or any("L4" not in r[0] for r in rows):
        raise ValueError("this canary requires four physical NVIDIA L4 GPUs")
    if any(tuple(map(int, r[1].strip().split("."))) < (580, 65, 6) for r in rows):
        raise ValueError("CUDA13.0 wheelhouse requires driver 580.65.06 or newer")
    if sys.platform != "linux" or platform.machine() != "x86_64" or shutil.which("g++") is None:
        raise ValueError("Linux x86_64 plus a host C++ compiler is required for stock JIT")
    if shutil.disk_usage(WORK).free < 16 * 2**30:
        raise ValueError("need 16 GiB free for the isolated environment and JIT/output space")
    save(WORK / "image-preflight.json", dict(gpu_csv=inventory, python=sys.version,
         libc=platform.libc_ver(), machine=platform.machine(), gxx=shutil.which("g++"),
         free_work_bytes=shutil.disk_usage(WORK).free))
    wh = wheelhouse("/kaggle/input")
    envdir = Path("/tmp/c24-env")  # 10-16: keep the ~9 GB venv out of /kaggle/working (output paging/rate limits)
    run_cmd([sys.executable, "-m", "venv", "--without-pip", str(envdir)], deadline, WORK / "install.log")  # Kaggle: ensurepip fails in venvs
    py = str(envdir / "bin/python")
    run_cmd([sys.executable, "-m", "pip", "--python", py, "install", "--no-index", "--no-deps", "--require-hashes",
             "--find-links", str(wh / "wheels"), "-r", str(wh / "requirements-offline.lock")],
            deadline, WORK / "install.log")
    # FA2 and FA4 share a namespace. Restore FA2's __init__ after the general install.
    fa2 = list((wh / "wheels").glob("flash_attn-2.*.whl"))
    if len(fa2) != 1:
        raise ValueError("an exact Torch2.13/SM89 FA2 wheel is required")
    run_cmd([sys.executable, "-m", "pip", "--python", py, "install", "--no-index", "--no-deps", "--force-reinstall", str(fa2[0])],
            deadline, WORK / "install.log")
    run_cmd([sys.executable, "-m", "pip", "--python", py, "check"], deadline, WORK / "install.log")
    # 10-16: SGLang JIT kernels link with -lcudart etc.; pip CUDA wheels ship only versioned sonames
    # (libcudart.so.13), so add the unversioned dev symlinks next to them.
    links = []
    for lib_dir in envdir.glob("lib/python3*/site-packages/nvidia/**/lib"):
        if not lib_dir.is_dir():
            continue
        lib64 = lib_dir.parent / "lib64"  # the JIT links with -L<pkg>/lib64
        lib64.mkdir(exist_ok=True)
        for so in sorted(lib_dir.glob("lib*.so.*")):
            stem = so.name.split(".so.")[0] + ".so"
            for plain, target in ((lib_dir / stem, so.name), (lib64 / stem, str(so.resolve()))):
                if not plain.exists() and not plain.is_symlink():
                    plain.symlink_to(target)
                    links.append(str(plain))
    save(WORK / "dev-symlinks.json", dict(links=links))
    return py


def patch_qsa(source):
    if hashlib.sha256(source.encode()).hexdigest() != QSA_SHA:
        raise ValueError("QSA source differs from the audited stock wheel")
    anchor = "        from flash_attn import flash_attn_varlen_func\n\n        return flash_attn_varlen_func\n"
    if source.count(anchor) != 1:
        raise ValueError("QSA FA2 dispatch anchor changed")
    receipt = (
        "        # C24: observe the real per-worker QSA dispatch, fail closed on FA4.\n"
        "        import json as _json\n"
        "        import os as _os\n"
        "        assert flash_attn_varlen_func.__module__ == 'flash_attn.flash_attn_interface'\n"
        "        assert torch.cuda.get_device_capability() == (8, 9)\n"
        "        print('C24_QSA_FA2 ' + _json.dumps(dict(pid=_os.getpid(), device=torch.cuda.current_device(), "
        "module=flash_attn_varlen_func.__module__, kv='fp8_e4m3', head_dim=256)), flush=True)\n"
    )
    result = source.replace(anchor, "        from flash_attn import flash_attn_varlen_func\n\n" + receipt +
                            "        return flash_attn_varlen_func\n")
    # This observer sees actual allocated buffers, rather than echoing a CLI flag.
    anchor = "        flash_attn_varlen_func = _resolve_flash_attn_varlen_func()\n"
    if result.count(anchor) != 1:
        raise ValueError("QSA packed decode anchor changed")
    observation = (
        "        assert k_buffer.dtype == v_buffer.dtype == torch.float8_e4m3fn\n"
        "        assert packed_k.dtype == packed_v.dtype == q.dtype == torch.bfloat16\n"
        "        if not getattr(self, '_c24_observed_cache', False):\n"
        "            import json as _json\n"
        "            import os as _os\n"
        "            print('C24_QSA_BUFFERS ' + _json.dumps(dict(pid=_os.getpid(), device=torch.cuda.current_device(), "
        "stored=str(k_buffer.dtype), packed=str(packed_k.dtype), "
        "shape=list(k_buffer.shape))), flush=True)\n"
        "            self._c24_observed_cache = True\n"
    )
    result = result.replace(anchor, observation + anchor)
    compile(result, "c24-qsa-observed.py", "exec")
    return result


def patch_moe(source):
    """Pin the stock source; omit unused scales and bound Marlin load scratch."""
    if hashlib.sha256(source.encode()).hexdigest() != MODELOPT_SHA:
        raise ValueError("ModelOpt source differs from the audited stock wheel")
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ModelOptNvFp4FusedMoEMethod")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "get_marlin_quant_info")
    lines = source.splitlines(keepends=True)
    at = fn.body[1].lineno - 1  # preserve the method docstring
    snippet = (
        "        if not getattr(self, '_c24_observed_marlin', False):\n"
        "            import json as _json\n"
        "            import os as _os\n"
        "            assert layer.w13_weight.dtype == layer.w2_weight.dtype == torch.int32\n"
        "            assert layer.w13_weight.shape[0] in (112, 96, 80, 64)\n"
        "            print('C24_MOE_MARLIN ' + _json.dumps(dict(pid=_os.getpid(), "
        "device=torch.cuda.current_device(), w13_shape=list(layer.w13_weight.shape), "
        "w2_shape=list(layer.w2_weight.shape), packed_dtype=str(layer.w13_weight.dtype), "
        "scale_dtype=str(layer.w13_weight_scale.dtype))), flush=True)\n"
        "            self._c24_observed_marlin = True\n"
    )
    lines[at:at] = snippet.splitlines(keepends=True)
    result = "".join(lines)
    # The stock constructor otherwise allocates these swizzled FP8 copies even
    # though Marlin never reads them (1.318359375 GiB/rank at prune25).
    anchor = "            or get_moe_runner_backend().is_flashinfer_megamoe()\n        ):\n"
    if result.count(anchor) != 2:
        raise ValueError("NVFP4 constructor scale allocation anchors changed")
    result = result.replace(anchor, anchor.replace("        ):\n",
        "            or get_moe_runner_backend().is_marlin()\n        ):\n"))
    anchor = "            prepare_moe_nvfp4_layer_for_marlin(layer)\n"
    if result.count(anchor) != 1:
        raise ValueError("NVFP4 Marlin preparation anchor changed")
    result = result.replace(anchor,
        "            from c24_sglang_canary import repack_nvfp4_moe_in_place\n"
        "            repack_nvfp4_moe_in_place(layer)\n")
    compile(result, "c24-marlin-observed.py", "exec")
    return result


def repack_nvfp4_moe_in_place(layer):
    """Stock 0.5.21 math/kernel, one expert of scratch, existing output storage.

    Only the frozen Flash-Next gated TP4+EP4 geometry is supported. Each CUDA
    repack reads a contiguous transpose of ONE expert. Its result is copied into
    that expert's old storage before proceeding; no unread expert is overwritten.
    The loader's staging context may retain original Tensor objects, but those
    alias the reused storage instead of keeping a second layer allocation alive.
    """
    import torch
    from sglang.srt.layers.quantization import marlin_utils_fp4 as fp4

    if sha(fp4.__file__) != MARLIN_FP4_SHA:
        raise ValueError("Marlin FP4 source differs from the audited stock wheel")
    if getattr(layer, "_c26_marlin_repacked", False):
        raise ValueError("NVFP4 Marlin weights have already been repacked")
    experts = layer.w13_weight.shape[0]
    hidden, intermediate = 2560, 640
    dtype = layer.params_dtype
    if (layer.quant_config.group_size != 16 or not layer.moe_runner_config.is_gated
            or layer.intermediate_size_per_partition != intermediate
            or experts not in (112, 96, 80, 64)
            or dtype not in (torch.float16, torch.bfloat16)
            or any(getattr(layer, name, None) is not None for name in ("w13_bias", "w2_bias"))):
        raise ValueError("C26 requires gated Flash-Next NVFP4, TP4+EP4, without MoE bias")
    device = layer.w13_weight.device
    geometry = (("w13", intermediate * 2, hidden), ("w2", hidden, intermediate))
    for prefix, n, k in geometry:
        weight, scale = getattr(layer, prefix + "_weight"), getattr(layer, prefix + "_weight_scale")
        if (weight.dtype != torch.uint8 or scale.dtype != torch.float8_e4m3fn
                or tuple(weight.shape) != (experts, n, k // 2)
                or tuple(scale.shape) != (experts, n, k // 16)
                or not weight.is_contiguous() or not scale.is_contiguous()
                or weight.device != device or scale.device != device):
            raise ValueError("unexpected loader-format NVFP4 weight/scale layout")
    del weight, scale
    before = torch.cuda.memory_allocated(device) if device.type == "cuda" else None
    # Also release copies made by an unpatched constructor, e.g. in a CPU check.
    for prefix, _, _ in geometry:
        stale = prefix + "_blockscale_swizzled"
        if hasattr(layer, stale):
            delattr(layer, stale)
    layer.workspace = fp4.marlin_make_workspace(device, 4)
    perm = torch.empty(0, dtype=torch.int, device=device)
    storage_reused = {}
    for prefix, n, k in geometry:
        weight = getattr(layer, prefix + "_weight").data
        # gptq_marlin_repack's exact INT32 output shape; same number of bytes.
        output = weight.view(torch.int32).view(experts, k // 16, n * 2)
        storage_reused[prefix + "_weight"] = output.untyped_storage()._cdata == weight.untyped_storage()._cdata
        for i in range(experts):
            qweight = weight[i].view(torch.int32).T.contiguous()
            packed = fp4.gptq_marlin_repack(b_q_weight=qweight, perm=perm,
                size_k=k, size_n=n, num_bits=4)
            output[i].copy_(packed)
            del qweight, packed
        setattr(layer, prefix + "_weight", torch.nn.Parameter(output, requires_grad=False))
        del weight, output

        scales = getattr(layer, prefix + "_weight_scale").data
        # nvfp4_marlin_process_scales returns encoded E4M3 bytes, NOT BF16.
        output = scales.view(experts, k // 16, n)
        storage_reused[prefix + "_scale"] = output.untyped_storage()._cdata == scales.untyped_storage()._cdata
        for i in range(experts):
            scale = scales[i].to(dtype).T.contiguous()
            scale = fp4.marlin_permute_scales(s=scale, size_k=k, size_n=n, group_size=16)
            processed = fp4.nvfp4_marlin_process_scales(scale)
            if processed.dtype != output.dtype or processed.shape != output[i].shape:
                raise ValueError("stock Marlin changed its final NVFP4 scale encoding")
            output[i].copy_(processed)
            del scale, processed
        setattr(layer, prefix + "_weight_scale", torch.nn.Parameter(output, requires_grad=False))
        del scales, output
        name = prefix + "_weight_scale_2"
        global_scale = fp4.nvfp4_marlin_process_global_scale(getattr(layer, name).data.to(dtype))
        setattr(layer, name, torch.nn.Parameter(global_scale, requires_grad=False))
        del global_scale
    layer._c26_marlin_repacked = True
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print("C26_MARLIN_REPACK " + json.dumps(dict(pid=os.getpid(), layer=getattr(layer, "layer_name", ""),
        experts=experts, device=str(device), storage_reused=storage_reused, stock_marlin_sha256=MARLIN_FP4_SHA,
        weight_dtype=str(layer.w13_weight.dtype), scale_dtype=str(layer.w13_weight_scale.dtype),
        allocated_before=before, allocated_after=(torch.cuda.memory_allocated(device) if device.type == "cuda" else None),
        reserved_after=(torch.cuda.memory_reserved(device) if device.type == "cuda" else None))), flush=True)
    if device.type == "cuda" and getattr(layer, "layer_name", "").endswith("layers.47.mlp.experts"):
        if _C26_MODEL is None or _C26_MODEL() is None:
            raise ValueError("C26 model memory observer was not installed")
        model_memory_receipt(_C26_MODEL(), "repacked")


def environment():
    import site
    env = dict(os.environ)
    site_root = Path(site.getsitepackages()[0])
    nv = site_root / "nvidia/cu13"
    if not (nv / "bin/nvcc").is_file():
        raise ValueError("offline CUDA13 NVCC/JIT toolkit absent")
    libs = [str(p) for p in (site_root / "nvidia").rglob("lib") if p.is_dir()]
    # 10-17: FlashInfer/SGLang JIT link with -lcuda; the Kaggle image only has the driver's libcuda.so.1.
    driver_dir = Path("/tmp/c24-cache/driverlib")
    driver_dir.mkdir(parents=True, exist_ok=True)
    if not (driver_dir / "libcuda.so").exists():
        found = None
        try:
            out = subprocess.run(["ldconfig", "-p"], capture_output=True, text=True, timeout=20).stdout
            found = next((l.split("=>")[-1].strip() for l in out.splitlines() if l.strip().startswith("libcuda.so.1 ") and "x86-64" in l), None)
        except Exception:
            pass
        for cand in ([found] if found else []) + ["/usr/lib/x86_64-linux-gnu/libcuda.so.1", "/usr/local/nvidia/lib64/libcuda.so.1",
                                                  "/usr/lib64/libcuda.so.1", "/usr/local/cuda/compat/libcuda.so.1"]:
            if cand and Path(cand).exists():
                (driver_dir / "libcuda.so").symlink_to(cand)
                break
    link_dirs = [str(driver_dir)] + [d for d in libs] + [str(Path(d).parent / "lib64") for d in libs]
    env["LIBRARY_PATH"] = ":".join(link_dirs + [env.get("LIBRARY_PATH", "")])
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
               CUDA_HOME=str(nv), CUDA_PATH=str(nv), TORCH_CUDA_ARCH_LIST="8.9",
               PATH=str(Path(sys.executable).parent) + ":" + str(nv / "bin") + ":" + env.get("PATH", ""),
               LD_LIBRARY_PATH=":".join(libs + [str(site_root / "torch/lib"), env.get("LD_LIBRARY_PATH", "")]),
               HF_HOME=str(Path("/tmp/c24-cache") / "hf"), HF_HUB_CACHE=str(Path("/tmp/c24-cache") / "hf/hub"),
               HF_DATASETS_CACHE=str(Path("/tmp/c24-cache") / "datasets"), TRANSFORMERS_CACHE=str(Path("/tmp/c24-cache") / "transformers"),
               TORCH_HOME=str(Path("/tmp/c24-cache") / "torch"), WANDB_DIR=str(Path("/tmp/c24-cache") / "wandb"),
               KAGGLEHUB_CACHE=str(Path("/tmp/c24-cache") / "kagglehub"),
               SGLANG_CACHE_DIR=str(Path("/tmp/c24-cache") / "sglang"), TRITON_CACHE_DIR=str(Path("/tmp/c24-cache") / "triton"),
               CUDA_CACHE_PATH=str(Path("/tmp/c24-cache") / "cuda"), PYTHONPATH=str(Path(__file__).parent),
               OMP_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false", SGLANG_ENABLE_JIT_DEEPGEMM="0")
    return env


def device_probe():
    """Runs ONLY on Kaggle when the owner runs the built notebook."""
    import torch
    import flash_attn
    from sglang.srt.layers.attention.qwen_sparse_attn_backend import _resolve_flash_attn_varlen_func
    if torch.cuda.device_count() != 4:
        raise ValueError("four physical L4 GPUs required")
    gpus = []
    for i in range(4):
        p = torch.cuda.get_device_properties(i)
        if (p.major, p.minor) != (8, 9) or "L4" not in p.name:
            raise ValueError(f"unexpected device {i}: {p}")
        if p.total_memory < 22000 * 2**20:  # 10-16: torch reports less than nvidia-smi's 23034 MiB; record actual
            raise ValueError(f"visible GPU memory {p.total_memory} is below 22000 MiB")
        gpus.append(dict(index=i, name=p.name, total_bytes=p.total_memory, capability=[p.major, p.minor],
                         multiprocessors=p.multi_processor_count))
    fn = _resolve_flash_attn_varlen_func()
    assert fn is flash_attn.flash_attn_varlen_func
    cases = []
    # Explicit head256 decode-sized varlen: compare against a BF16 reference.
    for length in (63, 64, 65, 2048):
        q = torch.randn((1, 6, 256), dtype=torch.bfloat16, device="cuda") * .2
        k = torch.randn((length, 1, 256), dtype=torch.bfloat16, device="cuda") * .2
        v = torch.randn_like(k)
        # Same storage precision conversion as the portable QSA packed path.
        k = k.to(torch.float8_e4m3fn).to(torch.bfloat16)
        v = v.to(torch.float8_e4m3fn).to(torch.bfloat16)
        cq = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
        ck = torch.tensor([0, length], dtype=torch.int32, device="cuda")
        actual = fn(q, k, v, cq, ck, 1, length, causal=False)
        score = torch.einsum("qhd,khd->hqk", q.float(), k.float().expand(-1, 6, -1)) / 16
        ref = torch.einsum("hqk,khd->qhd", score.softmax(-1), v.float().expand(-1, 6, -1))
        error = (actual.float() - ref).abs().max().item()
        if error > .025 or not torch.isfinite(actual).all().item():
            raise ValueError(f"FA2 head256 reference mismatch: {error}")
        cases.append(dict(kv_tokens=length, max_abs_error=error))
    save(WORK / "device-probe.json", dict(gpus=gpus, qsa_callable=fn.__module__, fa2_cases=cases,
         torch=torch.__version__, cuda=torch.version.cuda,
         versions={n: importlib.metadata.version(n) for n in
                   ("sglang", "flash-attn", "flash-attn-4", "sglang-kernel", "flashinfer-python", "transformers")},
         note="FA2 microchecks; whole-QSA model paths still require server receipts"))


def make_prompts(tokenizer, challenges, streams=12):
    """Valid chat prompts padded only with each visible training task's examples."""
    ids = sorted(challenges)
    if not ids:
        raise ValueError("need visible training-task placeholders")
    prompts, receipts = [], []
    for i in range(streams):
        task_id = ids[i % len(ids)]
        task = challenges[task_id]
        test_index = (i // len(ids)) % len(task["test"])
        examples = "\n\n".join("Input:\n" + json.dumps(p["input"]) + "\nOutput:\n" + json.dumps(p["output"])
                                  for p in task["train"])
        front = f"Independent training-task canary stream {i}, task {task_id}. Reasoning effort: xhigh.\n"
        tail = "\nInfer the transformation. Think carefully and output the grid for:\n" + json.dumps(task["test"][test_index]["input"])
        unit = tokenizer.encode("\nWorked training examples:\n" + examples, add_special_tokens=False)
        if not unit:
            raise ValueError("empty training examples")
        def render(n):
            filler = tokenizer.decode((unit * math.ceil(n / len(unit)))[:n])
            return tokenizer.apply_chat_template([{"role": "user", "content": front + filler + tail}],
                tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=True, reasoning_effort="xhigh")
        n = DEPTH
        for _ in range(6):
            prompt = render(n)
            n += DEPTH - len(prompt)
            if DEPTH <= len(prompt) < DEPTH + 64:
                break
        if not DEPTH <= len(prompt) < DEPTH + 64:
            raise ValueError("could not construct the frozen 59k depth prompt")
        prompts.append(prompt)
        receipts.append(dict(stream=i, task=task_id, test_index=test_index, prompt_tokens=len(prompt), reasoning_effort="xhigh",
                             synthetic_training_example_padding=True, source="visible training-task placeholders",
                             prompt_sha256=hashlib.sha256(json.dumps(prompt).encode()).hexdigest()))
    return prompts, receipts


def summarize(samples, offered, budget_resident):
    if len(samples) < 2:
        raise ValueError("no measured interval")
    for a, b in zip(samples, samples[1:]):
        if b["unix"] <= a["unix"] or b["tokens"] < a["tokens"] or b["retractions"] < a["retractions"]:
            raise ValueError("counter reset or nonmonotonic sample clock")
    def window(rows):
        a, b = rows[0], rows[-1]
        seconds = b["unix"] - a["unix"]
        delta = b["tokens"] - a["tokens"]
        retracts = b["retractions"] - a["retractions"]
        if seconds <= 0 or delta < 0 or retracts < 0:
            raise ValueError("counter reset or invalid sample clock")
        resident = statistics.mean(s["running"] for s in rows)
        rate = delta / seconds
        # This is an observation-based projection, never a measured full-batch rate.
        all_deep = all(s["all_live_prompts_deep"] for s in rows)
        per_resident = rate / resident if resident >= .5 else None
        result = dict(seconds=seconds, generated_tokens=delta, aggregate_tok_s=rate,
                    offered=offered, mean_running=resident, min_running=min(s["running"] for s in rows),
                    mean_queued=statistics.mean(s["queued"] for s in rows), retractions=retracts,
                    per_offered_stream_tok_s=[(b["stream_tokens"][i] - a["stream_tokens"][i]) / seconds for i in range(offered)],
                    per_mean_resident_tok_s=per_resident, budget_resident_59k=budget_resident,
                    projected_tok_s_at_budget=(per_resident * budget_resident if per_resident is not None else None),
                    all_live_prompts_at_least_59k=all_deep,
                    mean_decode_context=(sum(s["decode_sum_seq_lens"] for s in rows) /
                                         sum(s["running"] for s in rows) if sum(s["running"] for s in rows) else None),
                    max_kv_usage=max(s["kv_usage"] for s in rows),
                    max_observed_gap_seconds=max(y["unix"] - x["unix"] for x, y in zip(rows, rows[1:])))
        if "stream_verifies" in a:
            from c27_sglang_mtp import acceptance_summary
            result["speculative"] = acceptance_summary(rows)
        return result
    result = dict(overall=window(samples), five_minute_windows=[])
    start = samples[0]["unix"]
    for j in range(4):
        rows = [s for s in samples if start + j * 300 <= s["unix"] <= start + (j + 1) * 300 + .1]
        if len(rows) >= 2 and rows[-1]["unix"] - rows[0]["unix"] >= 280:
            result["five_minute_windows"].append(dict(window=j + 1, **window(rows)))
    return result


def run_phase(offered, prompts, budget_resident, mtp_steps=0):
    folder = WORK / f"streams-{offered}"
    folder.mkdir()
    stop = threading.Event()
    streams = [dict(total=0, rid=None, completion=0, prompt=len(prompts[i]), live=False) for i in range(offered)]
    if mtp_steps:
        for stream in streams:
            stream.update(verifies=0, correct_drafts=0, proposed_drafts=0)
    failures = []
    deadline = time.time() + PHASE_SECONDS
    def worker(i):
        cycle = 0
        while not stop.is_set():
            rid = f"c24-{offered}-{i}-{cycle}"
            cycle += 1
            # Queued oversubscription clients may legitimately wait the entire arm.
            conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=PHASE_SECONDS + 45)
            try:
                with LOCK:
                    streams[i].update(rid=rid, completion=0, live=True)
                body = dict(rid=rid, input_ids=prompts[i], stream=True,
                            sampling_params=dict(max_new_tokens=OUTPUT_CAP, temperature=.6, top_p=.95,
                                                 top_k=20, repetition_penalty=1.0, ignore_eos=True))
                conn.request("POST", "/generate", body=json.dumps(body), headers={"Content-Type": "application/json"})
                response = conn.getresponse()
                if response.status != 200:
                    raise RuntimeError(f"generate HTTP {response.status}: {response.read(200)!r}")
                previous = 0
                previous_spec = dict(verifies=0, correct_drafts=0, proposed_drafts=0)
                for line in response:
                    if stop.is_set():
                        break
                    if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                        continue
                    obj = json.loads(line[6:])
                    meta = obj["meta_info"]
                    count = meta["completion_tokens"]
                    if count < previous:
                        raise ValueError("request completion counter reset")
                    with LOCK:
                        streams[i]["total"] += count - previous
                        streams[i]["completion"] = count
                        if mtp_steps:
                            from c27_sglang_mtp import update_acceptance
                            update_acceptance(streams[i], previous_spec, meta)
                    previous = count
                    trace = dict(unix=time.time(), rid=rid, completion_tokens=count,
                                 prompt_tokens=meta.get("prompt_tokens"), finish_reason=meta.get("finish_reason"))
                    if mtp_steps:
                        trace.update({k: v for k, v in meta.items() if k.startswith("spec_")})
                    append(folder / f"stream-{i}.jsonl", trace)
            except Exception as exc:
                if not stop.is_set():
                    with LOCK:
                        failures.append(dict(stream=i, rid=rid, error=str(exc), unix=time.time()))
                    stop.set()
            finally:
                conn.close()
                with LOCK:
                    streams[i]["live"] = False
    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(offered)]
    samples = []
    def sample():
        row, raw = metrics(mtp_steps)
        with LOCK:
            row.update(stream_tokens=[s["total"] for s in streams],
                       stream_contexts=[s["prompt"] + s["completion"] for s in streams],
                       all_live_prompts_deep=all(s["prompt"] >= DEPTH for s in streams if s["live"]))
            if mtp_steps:
                row.update(stream_verifies=[s["verifies"] for s in streams],
                           stream_correct_drafts=[s["correct_drafts"] for s in streams],
                           stream_proposed_drafts=[s["proposed_drafts"] for s in streams])
        samples.append(row)
        append(folder / "samples.jsonl", row)
        (folder / "metrics-latest.prom").write_text(raw)
    try:
        sample()
        for t in threads:
            t.start()
        tick = time.time()
        while time.time() < deadline and not stop.is_set():
            tick += min(15, deadline - time.time())
            stop.wait(max(0, tick - time.time()))
            sample()
        if failures:
            raise RuntimeError(f"stream failure: {failures[0]}")
    finally:
        stop.set()
        for s in streams:
            if s["rid"]:
                try:
                    request("/abort_request", {"rid": s["rid"]}, timeout=3)
                except Exception as exc:
                    failures.append(dict(stage="abort", error=str(exc)))
        for t in threads:
            t.join(timeout=2)
        save(folder / "errors.json", failures)
        save(folder / "streams-final.json", streams)
        if len(samples) > 1:
            save(folder / "summary.json", summarize(samples, offered, budget_resident))
    # Do not leak a prior arm's requests/KV/state into the next measurement.
    for _ in range(12):
        row, _ = metrics()
        if row["running"] == row["queued"] == 0:
            request("/flush_cache", {})
            return json.loads((folder / "summary.json").read_text())
        time.sleep(1)
    raise RuntimeError("requests failed to drain after cancellation")


def serve(started, mtp_steps=0):
    import site
    from c24_sglang_prune import checkpoint_view, load_plan, patch_model
    env = environment()
    os.environ.update(env)
    root = Path(site.getsitepackages()[0]) / "sglang"
    model_py = root / "srt/models/qwen4_exp.py"
    qsa_py = root / "srt/layers/attention/qwen_sparse_attn_backend.py"
    quant_py = root / "srt/layers/quantization/modelopt_quant.py"
    model_py.write_text(patch_model(model_py.read_text()))
    qsa_py.write_text(patch_qsa(qsa_py.read_text()))
    quant_py.write_text(patch_moe(quant_py.read_text()))
    if mtp_steps:
        import c27_sglang_mtp
        c27_sglang_mtp.MTP_STEPS = mtp_steps
        from c27_sglang_mtp import patch_mtp_model
        mtp_py = root / "srt/models/qwen4_exp_mtp.py"
        mtp_py.write_text(patch_mtp_model(mtp_py.read_text()))
        save(WORK / "mtp-source-patch.json", dict(sha256=sha(mtp_py), scope="post-sharing observer only"))
    save(WORK / "source-patches.json", dict(model_sha256=sha(model_py), qsa_sha256=sha(qsa_py), modelopt_sha256=sha(quant_py),
         scope="load-time pruning, C26 in-place expert Marlin repack, unused scale omission, FA2/KV/Marlin observations"))
    run_cmd([sys.executable, __file__, "--probe"], started + SETUP_SECONDS, WORK / "device-probe.log", env)
    plan = load_plan(env["C24_PRUNE_MASK"], env["C24_PRUNE_SHA256"])
    from c24_sglang_prune import CONFIG_SHA
    bases = [p.parent for p in Path("/kaggle/input").rglob("config.json") if sha(p) == CONFIG_SHA]
    if len(bases) != 1:
        raise ValueError("attach exactly one frozen keithtyser RadixArk base")
    view = WORK / "checkpoint-view"
    topk = int(env.get("C24_TOPK", "10"))
    save(WORK / "checkpoint-receipt.json", checkpoint_view(bases[0], view, plan, topk))
    probe = json.loads((WORK / "device-probe.json").read_text())
    draft_view = None
    budget_fn = memory_budget
    if mtp_steps:
        from c27_sglang_mtp import CONFIG_SHA as DRAFT_CONFIG_SHA, checkpoint_view as draft_checkpoint_view
        from c27_sglang_mtp import memory_budget as budget_fn
        drafts = [p.parent for p in Path("/kaggle/input").rglob("config.json") if sha(p) == DRAFT_CONFIG_SHA]
        if len(drafts) != 1:
            raise ValueError("attach exactly one frozen public albucino INT4-g32 draft")
        draft_view = WORK / "draft-checkpoint-view"
        save(WORK / "draft-checkpoint-receipt.json", draft_checkpoint_view(drafts[0], draft_view, plan["count"]))
    row = budget_fn(plan["count"], min(g["total_bytes"] for g in probe["gpus"]))
    admission, resident = row["configured_request_slots"], row["operational_resident_59k"]
    if admission < 1:
        raise ValueError("C26 tensor budget leaves no useful 59k stream")
    save(WORK / "budget.json", row)
    args = server_command(view, admission, mtp_steps, draft_view, row)
    save(WORK / "launch.json", dict(argv=args, started_unix=started, env={k: v for k, v in env.items()
         if k.startswith(("C24_", "SGLANG_", "TORCH_CUDA_", "HF_", "CUDA_", "TRITON_"))}))
    load_started = time.time()
    with (WORK / "server.log").open("w") as log:
        proc = register(subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True))
    proc_start = identity(proc.pid)
    summaries = []
    try:
        while time.time() < started + SETUP_SECONDS:
            if proc.poll() is not None:
                raise RuntimeError("SGLang exited during load; see server.log")
            try:
                info = json.loads(request("/get_server_info", timeout=3))
                request("/health_generate", timeout=3)
                break
            except Exception:
                time.sleep(2)
        else:
            raise TimeoutError("100-minute setup/load cap")
        save(WORK / "server-info.json", info)
        if mtp_steps:
            from c27_sglang_mtp import observed_budget
            observed = observed_budget(info, row)
            resident = observed["operational_resident_59k"]
            save(WORK / "observed-budget.json", observed)
        event("server_ready", load_seconds=time.time() - load_started, setup_seconds=time.time() - started)
        # Trigger real QSA decode before timed arms, then require all four workers.
        smoke = json.loads(request("/generate", dict(text="Explain why 1 + 1 = 2.",
            sampling_params=dict(max_new_tokens=8, ignore_eos=True, temperature=0)), timeout=45))
        save(WORK / "smoke.json", smoke)
        native_log = (WORK / "server.log").read_text(errors="replace")
        receipts = {}
        for marker in ("C24_PRUNE_LOADED ", "C24_QSA_FA2 ", "C24_QSA_BUFFERS ", "C24_MOE_MARLIN "):
            rows = [json.loads(x) for x in re.findall(re.escape(marker) + r"(\{[^\n]*\})", native_log)]
            if len({r["pid"] for r in rows}) != 4:
                raise ValueError(f"missing four-rank native receipt: {marker}")
            receipts[marker.strip()] = rows
        receipts["C26_MARLIN_REPACK"] = repack_receipts(native_log)
        if mtp_steps:
            from c27_sglang_mtp import check_headroom, draft_receipts
            receipts["C27_DRAFT_SHARED"] = draft_receipts(native_log)
            save(WORK / "headroom-ready.json", check_headroom())
        save(WORK / "backend-receipts.json", receipts)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(view, local_files_only=True, trust_remote_code=False)
        visible = Path(os.environ["C24_VISIBLE_CHALLENGES"])
        if sha(visible) != os.environ["C24_VISIBLE_SHA256"]:
            raise ValueError("visible placeholder file changed")
        challenges = json.loads(visible.read_text())
        prompts, prompt_receipts = make_prompts(tok, challenges, streams=16)  # 10-17: arms go up to 16 offered
        save(WORK / "prompts.json", prompt_receipts)
        arms = (4, 6) if mtp_steps else (4, 8)
        if admission > 8:  # 10-17: deeper pruning admits more streams; measure half and full admission (cap 16)
            arms = (max(4, min(admission, 16) // 2), min(admission, 16))
        for offered in arms:
            if started + TOTAL_SECONDS - time.time() < PHASE_SECONDS + 40:
                raise TimeoutError("not enough total budget for a complete 20-minute arm")
            event("phase_start", offered=offered, seconds=PHASE_SECONDS, operational_resident_59k=resident)
            if mtp_steps:
                save(WORK / f"headroom-before-{offered}.json", check_headroom())
            summaries.append(run_phase(offered, prompts, resident, mtp_steps))
            if mtp_steps and summaries[-1]["overall"]["speculative"]["verify_forwards"] <= 0:
                raise ValueError("C27 completed an arm without native speculative counters")
            event("phase_complete", **summaries[-1]["overall"])
        summary = dict(status="two arms complete", arms=summaries,
             accuracy_gate="prune25 external dev40 22/40; reference unpruned 23/40,21/40; SGLang quality unverified",
             promotion="manual joint review required; no automatic promotion", elapsed_seconds=time.time() - started)
        if mtp_steps:
            summary.update(mtp_steps=mtp_steps, topk=1, draft_tokens=mtp_steps + 1, draft_pruned=True,
                           token_map=None, planned_budget=row, observed_budget=observed)
        save(WORK / "summary.json", summary)
    finally:
        stop_group(proc.pid, proc_start)
        proc.wait(timeout=4)
        save(WORK / "teardown.json", dict(server_pid=proc.pid, leader_exited=identity(proc.pid) != proc_start,
             elapsed_seconds=time.time() - started, limit_seconds=TOTAL_SECONDS))


def server_command(view, admission, mtp_steps=0, draft_view=None, budget=None):
    """Pure launch construction, so the exact argv can be checked on CPU."""
    args = [sys.executable, "-m", "sglang.launch_server", "--model-path", str(view),
            "--served-model-name", "flashnext-c24", "--host", "127.0.0.1", "--port", str(PORT),
            "--tensor-parallel-size", "4", "--expert-parallel-size", "4", "--dtype", "bfloat16",
            "--kv-cache-dtype", "fp8_e4m3", "--mamba-ssm-dtype", "bfloat16",
            "--ple-offload-embedding", "--ple-offload-backend", "pinned", "--cpu-offload-gb", "0",
            "--linear-attn-backend", "triton", "--linear-attn-prefill-backend", "triton",
            "--linear-attn-decode-backend", "triton", "--linear-attn-verify-backend", "triton",
            "--moe-runner-backend", "marlin", "--moe-a2a-backend", "none",
            "--mem-fraction-static", "0.90", "--page-size", "64", "--disable-radix-cache",
            "--context-length", str(CONTEXT), "--max-running-requests", str(admission), "--max-mamba-cache-size", str(admission),
            "--chunked-prefill-size", "2048", "--max-prefill-tokens", "2048",
            "--cuda-graph-max-bs-decode", str(admission), "--disable-prefill-cuda-graph",  # QSA indexer .tolist() breaks prefill capture
            "--startup-weight-load-mode", "serial",
            "--model-loader-extra-config", '{"enable_multithread_load":false}',
            "--enable-metrics", "--enable-cache-report"]
    if mtp_steps:
        if mtp_steps not in (3, 6) or draft_view is None or budget is None or budget["max_total_tokens"] <= 0:
            raise ValueError("C27 requires MTP3, an independent draft view and a capped budget")
        args[args.index("--served-model-name") + 1] = "flashnext-c27-mtp3"
        args[args.index("--mem-fraction-static") + 1] = str(budget["mem_fraction_static"])
        args += ["--speculative-algorithm", "NEXTN", "--speculative-num-steps", str(mtp_steps),
                 "--speculative-eagle-topk", "1", "--speculative-num-draft-tokens", str(mtp_steps + 1),
                 "--speculative-draft-model-path", str(draft_view),
                 "--speculative-draft-model-quantization", "compressed-tensors",
                 "--speculative-draft-kv-cache-dtype", "fp8_e4m3",
                 "--speculative-moe-runner-backend", "auto",
                 "--speculative-moe-a2a-backend", "none",
                 ]  # 10-17: no --max-total-tokens cap; let SGLang size the pool at mem-fraction 0.90
    elif mtp_steps != 0:
        raise ValueError("only MTP0 and the authorized MTP3 canary are supported")
    return args


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--started", type=float)
    p.add_argument("--watchdog", type=float)
    p.add_argument("--serve", action="store_true")
    p.add_argument("--probe", action="store_true")
    p.add_argument("--telemetry", type=float)
    p.add_argument("--mtp-steps", type=int, choices=(0, 3, 6), default=0)
    args = p.parse_args()
    os.environ["TZ"] = "America/Chicago"
    time.tzset()
    if args.watchdog is not None:
        watchdog(args.watchdog)
        return
    if args.telemetry is not None:
        telemetry(args.telemetry)
        return
    if args.probe:
        device_probe()
        return
    started = args.started
    if started is None:
        raise ValueError("first-cell start time required")
    try:
        if args.serve:
            serve(started, args.mtp_steps)
        else:
            py = prepare_environment(started)
            run_cmd([py, __file__, "--serve", "--started", str(started), "--mtp-steps", str(args.mtp_steps)], started + TOTAL_SECONDS - 10,
                    WORK / "runtime.log", dict(os.environ))
    except Exception:
        save(WORK / "failure.json", dict(traceback=traceback.format_exc(), elapsed_seconds=time.time() - started))
        raise
    finally:
        if not args.serve:
            cleanup_owned()
            (WORK / "DONE").write_text("runtime ended\n")


if __name__ == "__main__":
    main()
