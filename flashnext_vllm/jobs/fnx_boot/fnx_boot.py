#!/usr/bin/env python3
"""Flash-Next boot checks on one 4x L4 box (Kaggle GPU image, network on), stock vLLM 0.30 from PyPI.

Checkpoint: the W4A16 hybrid = Intel AutoRound experts (unchanged) + RadixArk FP8 PLE (unchanged), as assembled in
HF albucino/Qwen3.8-Flash-Next-W4A16-FP8PLE (pinned below; every shard's LFS sha256 equals the Intel / RadixArk file).

Phases (results under /kaggle/working/<phase>/, phases/<phase>.done marks completion, done phases are skipped on resume):
  env      venv via uv + vllm==0.30.0, GPU / RAM / disk facts
  dl       hybrid checkpoint download (~125 GB)
  fnx384   prune to 384 experts/layer (speed-only mask), Jack's vLLM L4 recipe, smoke, 59k-depth decode at 4 / 8 streams
  fnx104   prune to 104 experts/layer (speed-only mask), same at 8 / 16 / 24 streams, then a 40-iteration profile;
           also the BF16 reference for the replay (12 prompts at ~1.5k / 6k / 20k tokens: greedy 192 tokens and
           teacher-forced logprobs at 4 and 1 concurrent requests, the second giving the batching noise floor)
  fnx104fp8  same keep-104 model with the FP8 QSA main-KV plugin (ARC2_FNX_QSA_FP8KV=1, --kv-cache-dtype fp8_e4m3):
           kernel check (bitwise vs vLLM's BF16 kernel on the dequantized cache), replay vs the BF16 reference,
           K/V magnitude stats, KV pool, decode at 16 / 24 / 32 streams
FNX_SKIP=<phase,...> skips phases (e.g. FNX_SKIP=fnx104fp8 for the boot checks alone).
The masks are speed-only, so nothing here measures accuracy. The keep-384 copy is deleted before keep-104 is built
(box disk ~207 GB free).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

JOB = Path(os.environ.get("JOB_DIR", "/kaggle/input/job"))
OUT = Path(os.environ.get("OUT_DIR", "/kaggle/working"))
TMP = Path(os.environ.get("TMP_DIR", "/tmp/arc2"))
VENV, MODELS = TMP / "venv", TMP / "models"
PY = VENV / "bin" / "python"
T_START = time.time()
BUDGET = float(os.environ.get("BUDGET_SECONDS", str(3 * 3600 + 50 * 60)))  # the box's hard limit is set by --hours
HYBRID_REPO = "albucino/Qwen3.8-Flash-Next-W4A16-FP8PLE"
HYBRID_REV = "c6af9fee7ad2cb8ef44b534a99b8c1b81fb0f6da"
HYBRID_FILES = ["model-*.safetensors", "model.safetensors.index.json", "config.json", "generation_config.json",
                "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "preprocessor_config.json",
                "video_preprocessor_config.json", "hybrid_sources.json", "SHA256SUMS"]
if os.environ.get("FNX_DL_MTP") == "1":  # the repo's own MTP drafter (INT4-g32 routed experts, BF16 dense; 4.1 GB)
    HYBRID_FILES = HYBRID_FILES + ["runtime/mtp-int4-g32/*"]
MTP_DRAFT = "runtime/mtp-int4-g32"
SPEC_MULT = 1  # set by callers that run speculative decoding (1 + draft tokens per lane per step)
DEPTH, GEN = 59000, 8192
G104 = [1, 2, 4, 8, 12, 16, 20, 24, 28, 32]
sys.path.insert(0, str(JOB))
import depth_load  # noqa: E402
import vllm_metrics  # noqa: E402

for d in (OUT / "phases", TMP, MODELS):
    d.mkdir(parents=True, exist_ok=True)
ENV_BASE = dict(os.environ, HF_HOME=str(TMP / "hf"), VLLM_CACHE_ROOT=str(TMP / "cache/vllm"), HUMMING_CACHE_DIR=str(TMP / "cache/humming"),
                TRITON_CACHE_DIR=str(TMP / "cache/triton"), TORCHINDUCTOR_CACHE_DIR=str(TMP / "cache/inductor"),
                XDG_CACHE_HOME=str(TMP / "cache/xdg"), UV_CACHE_DIR=str(TMP / "cache/uv"), VLLM_NO_USAGE_STATS="1",
                # FlashInfer JIT (nvcc-built sampling ops) and the CUDA kernel cache next to the others, so one
                # directory holds every compile cache a boot needs (fnx_bootlab packs it for a 5-minute Kaggle load)
                FLASHINFER_WORKSPACE_BASE=str(TMP / "cache/flashinfer"), CUDA_CACHE_PATH=str(TMP / "cache/nv"),
                HF_HUB_DISABLE_TELEMETRY="1", PYTHONUNBUFFERED="1")
# Serving default (TP4 and DP2 x TP2): bound the QSA indexer's prefill logits. Without it a preempted 64k lane's
# re-prefill OOMs (DP2 x TP2, and the stock-vLLM preemption arm on TP4); decode steps never reach the cap.
ENV_BASE.setdefault("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "128")


def event(kind, /, **kw):
    line = json.dumps({"t": round(time.time() - T_START, 1), "event": kind, **kw})
    print(line, flush=True)
    with open(OUT / "events.jsonl", "a") as fh:
        fh.write(line + "\n")


def left() -> float:
    return BUDGET - (time.time() - T_START)


def done(phase):
    """A phase marker, re-checked against /tmp for the phases whose output lives there: a preempted job resumes on
    a fresh VM with its markers (from /kaggle/working) but an empty /tmp."""
    if not (OUT / "phases" / f"{phase}.done").exists():
        return False
    if phase == "env" and not Path(PY).exists():
        return False
    if phase == "dl" and not (MODELS / "hybrid" / "config.json").exists():
        return False
    return True


def mark(phase, **info):
    (OUT / "phases" / f"{phase}.done").write_text(json.dumps(info) + "\n")


def run(cmd, log=None, env=None, check=True, timeout=None):
    event("run", cmd=" ".join(map(str, cmd))[:300])
    with open(log, "a") if log else open(os.devnull, "w") as fh:
        try:
            rc = subprocess.run(list(map(str, cmd)), stdout=fh if log else None,
                                stderr=subprocess.STDOUT if log else None, env=env or ENV_BASE, timeout=timeout).returncode
        except (OSError, subprocess.TimeoutExpired) as exc:  # missing binary or timeout: a failed step, not a crash
            if check:
                raise
            fh.write(f"run failed: {exc!r}\n") if log else None
            rc = 127
    if check and rc:
        raise RuntimeError(f"exit {rc}: {cmd[:3]}")
    return rc


def facts(d: Path, tag: str):
    for name, cmd in (("nvidia_smi", ["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv"]),
                      ("free", ["free", "-g"]), ("df", ["df", "-h", "/", str(TMP)])):
        run(cmd, log=d / f"{name}_{tag}.txt", check=False)


# ---------------------------------------------------------------- env / download
def phase_env():
    d = OUT / "env"
    d.mkdir(exist_ok=True)
    for name, cmd in (("nvidia_smi.txt", ["nvidia-smi"]), ("topo.txt", ["nvidia-smi", "topo", "-m"]),
                      ("free.txt", ["free", "-g"]), ("df.txt", ["df", "-h", "/", str(TMP)]), ("nproc.txt", ["nproc"])):
        run(cmd, log=d / name, check=False)
    # Kaggle's GPU image has no python3-venv (ensurepip), so build the venv with uv
    uv = [sys.executable, "-m", "uv"]
    if run(uv + ["--version"], log=d / "venv.log", check=False):
        if run([sys.executable, "-m", "pip", "install", "-q", "uv"], log=d / "venv.log", check=False):
            run([sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", "uv"], log=d / "venv.log")
    if not (VENV / "bin" / "pip").exists():
        shutil.rmtree(VENV, ignore_errors=True)
        run(uv + ["venv", "--seed", "--python", sys.executable, VENV], log=d / "venv.log")
    # wrapt: the Kaggle image's sitecustomize imports it, else every venv interpreter start prints an error
    run(uv + ["pip", "install", "--python", PY, "vllm==0.30.0", "huggingface_hub", "hf_transfer", "wrapt", "humming-kernels[cu13]"],
        log=d / "pip.log", timeout=3600)
    wheels = sorted(JOB.glob("arc2_fnx_plugins-*.whl"))  # env-gated: inert unless its ARC2_FNX_* switch is set
    if wheels:
        run(uv + ["pip", "install", "--python", PY, "--no-deps", "--reinstall", wheels[-1]], log=d / "pip.log")
    load_wheels = sorted(JOB.glob("arc2_fnx_load-*.whl"))  # opt-in: its overlay loader registers a load format in every process
    if load_wheels and os.environ.get("FNX_BOOT_FNX_LOAD") == "1":
        run(uv + ["pip", "install", "--python", PY, "--no-deps", "--reinstall", load_wheels[-1]], log=d / "pip.log")
    run(uv + ["cache", "clean"], log=d / "venv.log", check=False)  # disk is tight
    run([PY, "-m", "pip", "freeze"], log=d / "pip_freeze.txt", check=False)
    probe = ("import json, torch, vllm\nn = torch.cuda.device_count()\n"
             "print(json.dumps({'torch': torch.__version__, 'cuda': torch.version.cuda, 'vllm': vllm.__version__,"
             " 'gpus': [torch.cuda.get_device_name(i) for i in range(n)],"
             " 'capability': list(torch.cuda.get_device_capability(0)),"
             " 'total_bytes': [torch.cuda.get_device_properties(i).total_memory for i in range(n)],"
             " 'p2p': [[torch.cuda.can_device_access_peer(i, j) if i != j else None for j in range(n)] for i in range(n)]}))\n")
    run([PY, "-c", probe], log=d / "torch_probe.json", check=False)
    mark("env")


def phase_dl():
    d = OUT / "dl"
    d.mkdir(exist_ok=True)
    dest = MODELS / "hybrid"
    code = ("from huggingface_hub import snapshot_download\n"
            f"snapshot_download({HYBRID_REPO!r}, revision={HYBRID_REV!r}, local_dir={str(dest)!r},"
            f" allow_patterns={HYBRID_FILES!r}, max_workers=16)\nprint('DOWNLOAD_OK', flush=True)\n")
    t = time.time()
    rc = run([PY, "-c", code], log=d / "download.log", check=False, env=dict(ENV_BASE, HF_HUB_ENABLE_HF_TRANSFER="1"))
    ok = rc == 0 and "DOWNLOAD_OK" in (d / "download.log").read_text()
    # every file the index names must be present at its full size (the index carries no sizes, so check headers)
    missing = []
    if ok:
        idx = json.loads((dest / "model.safetensors.index.json").read_text())["weight_map"]
        missing = sorted(f for f in set(idx.values()) if not (dest / f).exists())
    size = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file()) if dest.exists() else 0
    event("download", ok=ok, missing=len(missing), gb=round(size / 1e9, 1), seconds=round(time.time() - t))
    facts(d, "after_dl")
    if not ok or missing:
        raise RuntimeError(f"hybrid download failed (missing {missing[:3]})")
    shutil.copy2(dest / "config.json", d / "config.json")
    mark("dl", gb=round(size / 1e9, 1), seconds=round(time.time() - t))


# ---------------------------------------------------------------- server helpers
SERVER = {"p": None}


def start_server(argv, log, env_extra=None, port=8043, ready_timeout=3000):
    env = dict(ENV_BASE, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", **(env_extra or {}))
    fh = open(log, "a")
    event("server_start", argv=" ".join(map(str, argv))[:1500])
    SERVER["p"] = subprocess.Popen(list(map(str, argv)), stdout=fh, stderr=subprocess.STDOUT, env=env,
                                   start_new_session=True)
    t = time.time()
    while time.time() - t < ready_timeout:
        if SERVER["p"].poll() is not None:
            event("server_died", code=SERVER["p"].returncode, tail=tail(log))
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                if r.status == 200:
                    event("server_ready", seconds=round(time.time() - t))
                    return round(time.time() - t)
        except Exception:  # noqa: BLE001
            pass
        time.sleep(5)
    event("server_timeout", tail=tail(log))
    return False


def stop_server():
    p = SERVER.get("p")
    if p and p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGINT)
            p.wait(timeout=90)
        except Exception:  # noqa: BLE001
            try:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait(timeout=30)
            except Exception:  # noqa: BLE001
                pass
    SERVER["p"] = None
    time.sleep(10)
    run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv"], log=OUT / "gpu_after_stop.txt", check=False)


def tail(path, n=40):
    try:
        return Path(path).read_text(errors="replace").splitlines()[-n:]
    except Exception:  # noqa: BLE001
        return []


SERVER_FACTS = re.compile(r"KV cache|Maximum concurrency|cudagraph|CUDA graph|backend|Model loading took|memory|"
                          r"Marlin|marlin|WNA16|INC|offload|PLE|engram|prefix|mamba|Using |num_gpu_blocks|"
                          r"quantiz|Error|error|Traceback", re.I)
KV_RE = {"kv_tokens": re.compile(r"GPU KV cache size:\s*([\d,]+)\s*tokens"),
         "max_concurrency": re.compile(r"Maximum concurrency for ([\d,]+) tokens per request:\s*([\d.]+)x"),
         "kv_gib": re.compile(r"Available KV cache memory:\s*([\d.]+)\s*GiB"),
         "weights_gib": re.compile(r"Model loading took\s*([\d.]+)\s*GiB"),
         "graph_gib": re.compile(r"Graph capturing finished in .*?([\d.]+)\s*GiB")}


def server_facts(log, out) -> dict:
    text = Path(log).read_text(errors="replace")
    lines = [l for l in text.splitlines() if SERVER_FACTS.search(l)]
    Path(out).write_text("\n".join(lines[:600]) + "\n")
    got = {}
    for k, rx in KV_RE.items():
        hits = rx.findall(text)
        if hits:
            got[k] = hits  # one entry per rank / engine line
    return got


def post_json(url, body, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def post(url):
    req = urllib.request.Request(url, data=b"", method="POST")
    with urllib.request.urlopen(req, timeout=600) as r:
        return r.status


def smoke(base, out):
    """Greedy sanity outputs: catch a garbage load early (speed-only masks may still degrade text)."""
    res = {}
    try:
        r = post_json(base + "/v1/completions", {"model": "fnx", "prompt": "The capital of France is", "max_tokens": 16,
                                                 "temperature": 0})
        res["completion"] = r["choices"][0]["text"]
        r = post_json(base + "/v1/chat/completions", {
            "model": "fnx", "temperature": 0, "max_tokens": 1024,
            "messages": [{"role": "user", "content": "What is 17 * 23? Reply with the number only."}]})
        msg = r["choices"][0]["message"]
        res["chat"] = msg.get("content")
        res["reasoning_chars"] = len(msg.get("reasoning_content") or msg.get("reasoning") or "")
        res["usage"] = r.get("usage")
    except Exception as exc:  # noqa: BLE001
        res["error"] = repr(exc)[:300]
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    event("smoke", **{k: (v[:120] if isinstance(v, str) else v) for k, v in res.items()})


class GpuSampler(threading.Thread):
    """SM clock, temperature, power and utilization of every GPU every 15 s (L4s throttle at 72 W / high temp;
    this separates throttling from context-dependent cost when decode slows over a level)."""

    def __init__(self, path, every=15.0):
        super().__init__(daemon=True)
        self.path, self.every, self._stop_evt = path, every, threading.Event()

    def run(self):
        q = "timestamp,index,clocks.sm,clocks_throttle_reasons.active,temperature.gpu,power.draw,utilization.gpu"
        with open(self.path, "a") as fh:
            while not self._stop_evt.is_set():
                try:
                    out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
                                         capture_output=True, text=True, timeout=20).stdout
                    stamp = f"{time.time():.0f}"
                    fh.write("".join(stamp + "," + line + "\n" for line in out.strip().splitlines()))
                    fh.flush()
                except Exception:  # noqa: BLE001
                    pass
                self._stop_evt.wait(self.every)

    def stop(self):
        self._stop_evt.set()


def resident_end(samples, t_res, streams):
    """First sample after t_res where a stream is no longer resident (a request finished or a new one queued)."""
    for s in samples:
        if s["t"] > t_res + 10 and (s.get("vllm:num_requests_running", 0) < streams - 0.5
                                     or s.get("vllm:num_requests_waiting", 0) > 0):
            return s["t"]
    return None


def drain(base, limit=240.0) -> bool:
    """Wait until the server has nothing running or queued (the previous level's requests are gone)."""
    t = time.time()
    while time.time() - t < limit:
        try:
            m = vllm_metrics.scrape(base)
            if m.get("vllm:num_requests_running", 0) + m.get("vllm:num_requests_waiting", 0) < 0.5:
                return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(5)
    return False


def resident_time(samples, t0, streams):
    """First sample after t0 with every stream running and none waiting (the first prefill wave is over)."""
    for s in samples:
        if (s["t"] >= t0 and s.get("vllm:num_requests_running", 0) >= streams - 0.5
                and s.get("vllm:num_requests_waiting", 1) == 0):
            return s["t"]
    return None


def prefill_done_time(samples, t0, need_tokens):
    """First sample time after t0 where prompt tokens since t0 reached need_tokens (first prefill wave finished)."""
    ok = [s for s in samples if "vllm:prompt_tokens_total" in s and s["t"] >= t0 - 6]
    if not ok:
        return None
    base = ok[0]["vllm:prompt_tokens_total"]
    for s in ok:
        if s["vllm:prompt_tokens_total"] - base >= need_tokens:
            return s["t"]
    return None


# ---------------------------------------------------------------- BF16-vs-FP8 replay
REPLAY_DEPTHS = [1500] * 4 + [6000] * 4 + [20000] * 4  # QSA selects all tokens below its 2048 budget, top-k above
REPLAY_GEN = 192
REPLAY_UTIL, REPLAY_BATCHED = 0.80, 2048  # replay server: room for prompt_logprobs' full-vocab logits


def parallel(items, fn, workers):
    out = [None] * len(items)
    lock, nxt = threading.Lock(), [0]

    def worker():
        while True:
            with lock:
                i = nxt[0]
                nxt[0] += 1
            if i >= len(items):
                return
            try:
                out[i] = fn(items[i])
            except Exception as exc:  # noqa: BLE001
                out[i] = {"error": repr(exc)[:300]}

    ths = [threading.Thread(target=worker, daemon=True) for _ in range(workers)]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    return out


def replay_prompts(tokenizer_dir: Path) -> list[str]:
    path = TMP / "replay_prompts.json"
    if not path.exists():  # built in the venv, where the real tokenizer is
        code = ("import json, sys, pathlib\nsys.path.insert(0, %r)\nimport depth_load\nout = []\n"
                "for k, depth in enumerate(sorted(set(%r))):\n"
                "    out += depth_load.build_prompts(pathlib.Path(%r), pathlib.Path(%r), %r.count(depth), depth,"
                " seed=100 + k)\n"
                "json.dump(out, open(%r, 'w'))\n") % (str(JOB), REPLAY_DEPTHS, str(JOB / "arc-agi-2_training_challenges.json"),
                                                     str(tokenizer_dir), REPLAY_DEPTHS, str(path))
        run([PY, "-c", code], log=OUT / "replay_prompts.log", check=False)
    return json.loads(path.read_text())


def teacher_forced(base, ids_list, workers):
    """Per-position logprob of the given token ids (prefill path, prompt_logprobs) and whether it was the argmax."""

    def one(ids):
        r = post_json(base + "/v1/completions", {"model": "fnx", "prompt": ids, "max_tokens": 1, "temperature": 0,
                                                 "prompt_logprobs": 1}, timeout=1800)
        pl = r["choices"][0]["prompt_logprobs"]
        lps, top1 = [], []
        for i in range(1, len(ids)):
            pos = pl[i] or {}
            got = pos.get(str(ids[i])) or pos.get(ids[i]) or {}
            lps.append(got.get("logprob"))
            top1.append(got.get("rank") == 1)
        return {"lp": lps, "top1": top1}

    return parallel(ids_list, one, workers)


def tf_errors(results) -> dict:
    errs = [r.get("error") if r else "no result" for r in results if not r or "error" in r]
    return {"count": len(errs), "first": str(errs[0])[:300] if errs else None}


def compare_tf(a, b) -> dict:
    """|delta logprob| and argmax agreement between two teacher-forced passes over the same ids."""
    diffs, agree, n = [], 0, 0
    for x, y in zip(a, b):
        if not x or not y or "lp" not in x or "lp" not in y:
            continue
        for la, lb, ta, tb in zip(x["lp"], y["lp"], x["top1"], y["top1"]):
            if la is None or lb is None:
                continue
            diffs.append(abs(la - lb))
            agree += ta == tb
            n += 1
    if not n:
        return {}
    diffs.sort()
    return {"positions": n, "mean_abs_dlogprob": round(sum(diffs) / n, 6), "p99_abs_dlogprob": round(diffs[int(0.99 * (n - 1))], 5),
            "max_abs_dlogprob": round(diffs[-1], 4), "argmax_flag_agreement": round(agree / n, 6)}


def replay(base, d: Path, tokenizer_dir: Path, mode: str):
    """mode 'ref' (BF16): greedy outputs + teacher-forced passes at 4 and 1 concurrent (batching noise floor).
    mode 'cmp' (FP8): the same greedy prompts and the teacher-forced pass over the BF16 ids, compared to 'ref'."""
    t = time.time()
    prompts = replay_prompts(tokenizer_dir)

    def gen(p):
        r = post_json(base + "/v1/completions", {"model": "fnx", "prompt": p, "max_tokens": REPLAY_GEN, "temperature": 0,
                                                 "return_token_ids": True}, timeout=1800)
        c = r["choices"][0]
        return {"prompt_ids": c.get("prompt_token_ids"), "ids": c.get("token_ids"), "text": c["text"]}

    greedy = parallel(prompts, gen, 4)
    ref_path = TMP / "replay_ref.json"
    res = {"mode": mode, "prompts": len(prompts), "depths": REPLAY_DEPTHS}
    if mode == "ref":
        ids = [g["prompt_ids"] + g["ids"] if g and g.get("ids") is not None else [0] for g in greedy]
        tf4 = teacher_forced(base, ids, 4)
        tf1 = teacher_forced(base, ids, 1)
        ref_path.write_text(json.dumps({"greedy": greedy, "ids": ids, "tf4": tf4}))
        res["noise_floor_tf4_vs_tf1"] = compare_tf(tf4, tf1)
        res["tf_errors"] = tf_errors(tf4 + tf1)
        res["errors"] = sum(1 for g in greedy if not g or "error" in g)
    else:
        ref = json.loads(ref_path.read_text())
        tf = teacher_forced(base, ref["ids"], 4)
        res["fp8_vs_bf16_tf"] = compare_tf(ref["tf4"], tf)
        res["tf_errors"] = tf_errors(tf)
        # same split by depth bucket
        for depth in sorted(set(REPLAY_DEPTHS)):
            sel = [i for i, x in enumerate(REPLAY_DEPTHS) if x == depth]
            res[f"fp8_vs_bf16_tf_depth{depth}"] = compare_tf([ref["tf4"][i] for i in sel], [tf[i] for i in sel])
        first_div, exact = [], 0
        for g0, g1 in zip(ref["greedy"], greedy):
            a, b = (g0 or {}).get("ids") or [], (g1 or {}).get("ids") or []
            k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            exact += a == b
            first_div.append(k)
        res["greedy_exact"] = f"{exact}/{len(greedy)}"
        res["greedy_first_divergence"] = first_div
    res["seconds"] = round(time.time() - t)
    (d / f"replay_{mode}.json").write_text(json.dumps(res, indent=1) + "\n")
    event("replay", **{k: v for k, v in res.items() if k != "depths"})
    return res


def fp8_kernel_check(d: Path):
    """Bitwise check of the FP8 QSA read path against vLLM's BF16 kernel, before the FP8 server starts."""
    t = time.time()
    rc = run([PY, JOB / "check_qsa_fp8.py", d / "qsa_fp8_check.json"], log=d / "qsa_fp8_check.log", check=False,
             timeout=1800)
    summary = [l for l in tail(d / "qsa_fp8_check.log", 5) if l.startswith("SUMMARY")]
    event("fp8_kernel_check", rc=rc, seconds=round(time.time() - t), summary=summary[-1][:600] if summary else None)


# ---------------------------------------------------------------- Flash-Next
# chat workload: earlier training-task conversations (saved client traces) as history, then a new training task
HISTORY = JOB / "history_traces.json.gz"
CHAT_EXTRA = json.loads(os.environ.get("FNX_CHAT_EXTRA") or "{}") or None  # merged over depth_load.CHAT_DEFAULTS


def level_key(streams: int, workload: str, depth: int) -> str:
    """Result key of a level: s<streams> for the harness prompts at DEPTH (as before), else with workload + depth."""
    return f"s{streams}" if (workload, depth) == ("harness", DEPTH) else f"s{streams}_{workload}{depth // 1000}k"


def level_prompts(name: str, d: Path, pruned: Path, n: int, workload: str, depth: int):
    """Prompts for one level, built in the venv (the real tokenizer and chat template): harness strings, or chat
    message lists. None if they could not be built (e.g. the chat workload without a history file)."""
    path = TMP / (f"{name}_prompts.json" if (workload, depth) == ("harness", DEPTH) else
                  f"{name}_{workload}{depth}_prompts.json")
    if not path.exists():
        if workload == "harness":
            call = "depth_load.build_prompts(pathlib.Path(%r), pathlib.Path(%r), %d, %d)" % (
                str(JOB / "arc-agi-2_training_challenges.json"), str(pruned), n, depth)
        elif workload == "chat":
            if depth and not HISTORY.exists():
                event("prompts_error", name=name, workload=workload, error=f"no {HISTORY.name} in the bundle")
                return None
            call = "depth_load.build_chat_prompts(pathlib.Path(%r), pathlib.Path(%r), %d, %d, pathlib.Path(%r))" % (
                str(JOB / "arc-agi-2_training_challenges.json"), str(pruned), n, depth, str(HISTORY))
        else:
            raise ValueError(f"unknown workload {workload}")
        code = ("import json, sys, pathlib\nsys.path.insert(0, %r)\nimport depth_load\np = %s\n"
                "json.dump(p, open(%r, 'w'))\n") % (str(JOB), call, str(path))
        run([PY, "-c", code], log=d / "prompts.log", check=False)
    if not path.exists():
        event("prompts_error", name=name, workload=workload, depth=depth, tail=tail(d / "prompts.log", 5))
        return None
    return json.loads(path.read_text())


# The Kaggle s56 / r64 stacks' --reasoning-config (s56k_config.REASONING_CONFIG): when a request's thinking_token_budget
# runs out, vLLM forces Qwen's stop sentence + </think>. Without it the budget closes thinking with a bare </think>
# mid-sentence and Flash-Next stops with no grid (farm c2: 16 of T06's 28 no-answer outputs).
THINK_END = "\n\nI must stop thinking now and give my final answer.\n</think>"
REASONING_CONFIG = {"reasoning_parser": "qwen3", "reasoning_start_str": "<think>", "reasoning_end_str": THINK_END}


def fnx_server_argv(model_dir, port, seqs, batch, mem, sizes, kv, extra_args=None, dp=1, max_len=98304,
                    eager=False, max_logprobs=None, reasoning_config=False):
    """vLLM server argv for a Flash-Next checkpoint on 4x L4. seqs and sizes are box totals (per-engine share under
    dp > 1); eager skips CUDA graphs (teacher-forced passes); reasoning_config adds the Kaggle stacks' forced stop
    sentence (off by default, so existing jobs keep their argv)."""
    per = -(-seqs // dp)  # per-engine share of the box total
    # graph sizes are tokens per engine: lanes x SPEC_MULT (1 + draft tokens) under speculative decoding
    sizes = sorted({min(x, per * SPEC_MULT) for x in sizes}) if dp > 1 else sizes
    layout = (["--tensor-parallel-size", 4] if dp == 1 else
              ["--tensor-parallel-size", 4 // dp, "--data-parallel-size", dp])
    engram = {"cpu_offload": True}  # under dp > 1 every engine pins its own PLE replica (Qwen4Exp has no shared mode)
    argv = [PY, "-m", "vllm.entrypoints.openai.api_server", "--model", model_dir, "--tokenizer", model_dir,
            "--served-model-name", "fnx", "--host", "127.0.0.1", "--port", port, "--dtype", "bfloat16",
            *layout, "--enable-expert-parallel", "--distributed-executor-backend", "mp",
            "--language-model-only", "--max-model-len", max_len, "--max-num-seqs", per,
            "--max-num-batched-tokens", batch, "--gpu-memory-utilization", mem, "--kv-cache-dtype", kv,
            "--mamba-ssm-cache-dtype", "bfloat16", "--moe-backend", "marlin", "--reasoning-parser", "qwen3",
            "--enable-chunked-prefill", "--no-enable-prefix-caching", "--cpu-offload-gb", 0,
            "--engram-config", json.dumps(engram)]
    argv += ["--enforce-eager"] if eager else ["--compilation-config", json.dumps({"cudagraph_capture_sizes": sizes})]
    if max_logprobs:
        argv += ["--max-logprobs", max_logprobs]
    if reasoning_config:
        argv += ["--reasoning-config", json.dumps(REASONING_CONFIG)]
    return argv + list(extra_args or [])


def wait_resident(base: str, streams: int, limit: float) -> float:
    """Seconds until every stream runs with none waiting and no prompt tokens flow for 10 s (the first prefill wave
    is done, so what follows is decode). Gives up after `limit` seconds."""
    t, last = time.time(), None
    while time.time() - t < limit:
        try:
            m = vllm_metrics.scrape(base)
            prompt = m.get("vllm:prompt_tokens_total")
            if (m.get("vllm:num_requests_waiting", 1) == 0 and m.get("vllm:num_requests_running", 0) >= streams
                    and last is not None and prompt == last):
                return round(time.time() - t)
            last = prompt
        except Exception:  # noqa: BLE001
            pass
        time.sleep(10)
    return round(time.time() - t)


def phase_fnx(name, mask, levels, max_seqs, batched, util, graphs, profile_iters=0, model=None, kv="bfloat16",
              replay_mode=None, env_extra=None, pre=None, extra_args=None, dp=1):
    """dp > 1: --data-parallel-size dp with TP 4/dp (expert parallel over all 4 GPUs, PLE shared across the DP
    engines). max_seqs and graphs are box totals; each engine gets its share. dp=4 is TP 1 ("DP attention"):
    every QSA KV head is stored once per token instead of on every TP rank, and attention needs no all-reduce.
    (vLLM's Qwen4Exp refuses DP x TP>1 with EP: sequence-parallel MoE is not supported by its HC code.)"""
    d = OUT / name
    d.mkdir(exist_ok=True)
    src = MODELS / "hybrid"
    pruned = MODELS / (model or name)
    facts(d, "before_prune")
    if pre:
        pre(d)
    if not (pruned / "PRUNE_RECEIPT.json").exists():
        shutil.rmtree(pruned, ignore_errors=True)
        t = time.time()
        rc = run([sys.executable, JOB / "prune_experts.py", src, JOB / mask, pruned], log=d / "prune.log", check=False)
        event("prune", name=name, rc=rc, seconds=round(time.time() - t))
        if rc:
            mark(name, ok=False, reason="prune")
            return
    shutil.copy2(pruned / "PRUNE_RECEIPT.json", d / "PRUNE_RECEIPT.json")
    port = 8043
    prof = TMP / f"prof_{name}"
    server_env = {"VLLM_PLE_CPU_OFFLOAD": "1", "OMP_NUM_THREADS": "4", **(env_extra or {})}

    def server_argv(seqs, batch, mem, sizes):
        return fnx_server_argv(pruned, port, seqs, batch, mem, sizes, kv, extra_args=extra_args, dp=dp)

    base = f"http://127.0.0.1:{port}"
    rep = None
    if replay_mode:
        # Own server with sampler headroom: prompt_logprobs materializes full-vocab (248,832) logits per prefill
        # chunk, which the startup memory profile does not reserve; at util 0.94 that OOM-killed the engine.
        # Same settings for the 'ref' and 'cmp' runs, so only the KV dtype differs between them.
        if start_server(server_argv(4, REPLAY_BATCHED, REPLAY_UTIL, [1, 2, 4]), d / "server_replay.log", port=port,
                        env_extra=server_env):
            try:
                rep = replay(base, d, pruned, replay_mode)
            except Exception as exc:  # noqa: BLE001
                event("replay_error", error=repr(exc)[:300])
        else:
            event("replay_error", error="replay server did not come up")
        stop_server()
    argv = server_argv(max_seqs, batched, util, graphs)
    if profile_iters:
        shutil.rmtree(prof, ignore_errors=True)
        prof.mkdir(parents=True)
        argv += ["--profiler-config", json.dumps({"profiler": "torch", "torch_profiler_dir": str(prof),
                                                  "torch_profiler_with_stack": False, "max_iterations": profile_iters})]
    ready = start_server(argv, d / "server.log", port=port, env_extra=server_env)
    summary = {"server_ready_seconds": ready, "argv": " ".join(map(str, argv[1:])), "dp": dp}
    if replay_mode:
        summary["replay"] = rep
    summary.update(server_facts(d / "server.log", d / "server_facts.txt"))
    facts(d, "after_load")
    if not ready:
        stop_server()
        (d / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        mark(name, ok=False, reason="server")
        return
    event("kv_pool", name=name, **{k: v[:2] for k, v in summary.items() if k in KV_RE})
    smoke(base, d / "smoke.json")
    if (pruned / "generation_config.json").exists():  # the default sampling chat requests get (no sampling fields sent)
        shutil.copy2(pruned / "generation_config.json", d / "generation_config.json")
    n_prompts = max(48, max_seqs + 16)
    prompts = level_prompts(name, d, pruned, n_prompts, "harness", DEPTH) if not isinstance(levels, list) or any(
        len(lv) < 3 or lv[2] == "harness" for lv in levels) else None
    sampler = vllm_metrics.Sampler(base, d / "metrics.jsonl")
    sampler.start()
    gpu_sampler = GpuSampler(d / "gpu.csv")
    gpu_sampler.start()
    results = {}
    if levels in ("auto", "auto_hi", "auto_fit"):  # 8 lanes (auto only), half the resident fit, then the fit from the KV pool
        try:
            pools = [int(str(x).replace(",", "")) for x in summary["kv_tokens"]]
            pool = sum(pools[:dp]) if dp > 1 else pools[0]  # one "KV cache size" line per DP engine
        except (KeyError, IndexError, ValueError):
            pool = 0
        fit = max(1, min(max_seqs, int(0.95 * pool / (DEPTH + GEN + 2000)))) if pool else 8
        summary["resident_fit"] = fit

        def dur(n):  # the first prefill wave (n x DEPTH tokens at the measured ~2k tok/s) plus ~7 min of decode
            if os.environ.get("FNX_LEVEL_SECONDS"):  # smoke runs
                return int(os.environ["FNX_LEVEL_SECONDS"])
            return int(min(3000, 420 + n * DEPTH / float(os.environ.get("FNX_PREFILL_TOKS", "1800"))))

        # the most resident lanes first: if the budget runs short, the half-fit level is the one skipped
        steps = (([8] if levels == "auto" else []) + ([fit] if fit > 8 else [])
                 + ([fit // 2] if fit // 2 > 12 and levels != "auto_fit" else []))
        steps = steps or [fit]
        levels = [(n, dur(n)) for n in steps]
        event("auto_levels", name=name, pool=pool, fit=fit)
    for lv in levels:
        # (streams, seconds) = the harness prompts at DEPTH; (streams, seconds, workload, depth) picks the workload
        streams, seconds = lv[0], lv[1]
        workload, ldepth = (lv[2], lv[3]) if len(lv) > 2 else ("harness", DEPTH)
        key = level_key(streams, workload, ldepth)
        if left() < seconds + 600:
            event("skip_level", name=name, streams=streams, workload=workload, depth=ldepth, left=round(left()))
            break
        if SERVER.get("p") is None or SERVER["p"].poll() is not None:  # a dead engine would only log refusals
            event("server_died", name=name, before_level=streams, tail=tail(d / "server.log"))
            break
        lprompts = prompts if (workload, ldepth) == ("harness", DEPTH) else level_prompts(name, d, pruned, n_prompts,
                                                                                          workload, ldepth)
        if not lprompts:
            event("skip_level", name=name, streams=streams, workload=workload, depth=ldepth, reason="no prompts")
            continue
        t0 = time.time()
        if not drain(base):
            event("drain_timeout", name=name, streams=streams)
            break
        stats = depth_load.run_level(base, "fnx", lprompts, streams, seconds, GEN, d / f"requests_{key}.jsonl",
                                     once=True, chat_extra=CHAT_EXTRA)
        t1 = time.time()
        # steady window: from the end of the first prefill wave (all streams resident) to the level's end
        t_pf = prefill_done_time(sampler.samples, t0, int(0.95 * streams * max(ldepth, 2000)))
        # steady decode starts once every stream is resident (keep-104 at 23 lanes: 390 tok/s there, while a
        # window opened at 95% of the prompt tokens averaged 67 because the last lanes were still prefilling)
        t_res = resident_time(sampler.samples, t0, streams)
        w0 = max(t_res or t_pf or t0 + 0.4 * seconds, t0 + 30)
        # one request per stream: the window ends when the first stream finishes (pure all-resident decode)
        t_end = resident_end(sampler.samples, t_res, streams) if t_res else None
        w = vllm_metrics.window(sampler.samples, w0, min(t_end or t1, t1))
        recs = [json.loads(l) for l in (d / f"requests_{key}.jsonl").read_text().splitlines() if l.strip()]
        ptoks = [r["prompt_tokens"] for r in recs if r.get("prompt_tokens")]
        results[key] = {"window": w, **stats, "level_seconds": round(t1 - t0), "workload": workload, "depth": ldepth,
                        "prompt_tokens_mean": round(sum(ptoks) / len(ptoks)) if ptoks else None,
                        "first_wave_prefill_seconds": round(t_pf - t0) if t_pf else None,
                        "all_resident_seconds": round(t_res - t0) if t_res else None,
                        "window_start_offset": round(w0 - t0),
                        "window_end_offset": round(min(t_end or t1, t1) - t0),
                        "finish": {f: sum(1 for r in recs if r.get("finish") == f)
                                   for f in sorted({r.get("finish") for r in recs if r.get("finish")})}}
        if w.get("spec_drafts") is not None:
            # speculative acceptance from residency to the level end: chat lanes stop at their own EOS, so this
            # window holds more drafts than the all-resident one (acceptance is per draft, not per lane)
            results[key]["spec_window"] = vllm_metrics.window(sampler.samples, w0, t1)
        sw = results[key].get("spec_window") or w
        event("fnx_level", name=name, streams=streams, workload=workload, depth=ldepth, gen_tok_s=w.get("gen_tok_s"),
              running=w.get("running_mean"), kv=w.get("kv_usage_max"), preempt=w.get("preemptions"),
              prefill_s=results[key]["first_wave_prefill_seconds"], resident_s=results[key]["all_resident_seconds"],
              window_s=w.get("seconds"), accept_len=sw.get("spec_accept_len"), accept_pos=sw.get("spec_accept_per_pos"),
              drafts=sw.get("spec_drafts"))
        time.sleep(20)
    if profile_iters and left() > 900:
        # profile under a steady load at the middle stream count
        streams = levels[len(levels) // 2][0]
        prompts = prompts or level_prompts(name, d, pruned, n_prompts, "harness", DEPTH)
        th = threading.Thread(target=depth_load.run_level, daemon=True,
                              args=(base, "fnx", prompts, streams, 420, GEN, d / "requests_profile.jsonl"))
        th.start()
        wait_resident(base, streams, 1800)  # profile decode, not the first prefill wave
        prof_ok = False
        try:
            post(base + "/start_profile")
            prof_ok = True
            time.sleep(60)
            post(base + "/stop_profile")
        except Exception as exc:  # noqa: BLE001
            event("profile_note", started=prof_ok, error=repr(exc)[:300])
        th.join(timeout=200)
        if prof_ok:
            time.sleep(20)
            run([PY, JOB / "profile_families.py", prof, d / "profile_families.json", "--iterations", profile_iters],
                log=d / "profile.log", check=False)
            kept = 0
            for p in sorted((p for p in prof.rglob("*") if p.is_file()), key=lambda p: p.stat().st_size):
                if kept + p.stat().st_size < 400e6:
                    shutil.copy2(p, d / p.name)
                    kept += p.stat().st_size
        summary["profile_streams"] = streams
    sampler.stop()
    gpu_sampler.stop()
    stop_server()
    summary["levels"] = results
    (d / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    mark(name, ok=True)


def main():
    event("start", budget=BUDGET)
    try:
        phases = [
            ("env", phase_env), ("dl", phase_dl),
            ("fnx384", lambda: phase_fnx("fnx384", "keep384_speedonly.json", [(4, 600), (8, 660)], 16, 4096, 0.94,
                                         [1, 2, 4, 8, 12, 16])),
            ("fnx104", lambda: phase_fnx("fnx104", "keep104_speedonly.json", [(8, 600), (16, 720), (24, 900)], 32, 8192,
                                         0.94, G104, profile_iters=40, replay_mode="ref")),
            ("fnx104fp8", lambda: phase_fnx("fnx104fp8", "keep104_speedonly.json", [(16, 720), (24, 900), (32, 900)],
                                            32, 8192, 0.94, G104, model="fnx104", kv="fp8_e4m3", replay_mode="cmp",
                                            env_extra={"ARC2_FNX_QSA_FP8KV": "1",
                                                       "ARC2_FNX_QSA_KV_STATS": str(OUT / "fnx104fp8" / "kvstats")},
                                            pre=fp8_kernel_check)),
        ]
        skip = {x for x in os.environ.get("FNX_SKIP", "").split(",") if x}
        for name, fn in phases:
            if name in skip:
                event("skip_env", phase=name)
                continue
            if done(name):
                event("skip_done", phase=name)
                continue
            if name.startswith("fnx") and left() < 1800:
                event("skip_budget", phase=name, left=round(left()))
                continue
            if name == "fnx104":  # free the keep-384 copy first: the box disk can't hold both next to the source
                shutil.rmtree(MODELS / "fnx384", ignore_errors=True)
            t = time.time()
            event("phase_start", phase=name)
            try:
                fn()
            except Exception as exc:  # noqa: BLE001 - a failed fnx phase must not stop the next one
                event("phase_error", phase=name, error=repr(exc)[:500])
                stop_server()
                if name in ("env", "dl"):
                    raise
            event("phase_end", phase=name, seconds=round(time.time() - t))
    finally:
        stop_server()
        event("end", seconds=round(time.time() - T_START))


if __name__ == "__main__":
    main()
