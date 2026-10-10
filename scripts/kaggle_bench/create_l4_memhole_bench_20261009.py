#!/usr/bin/env python3
"""Build a self-contained Kaggle L4x4 throughput benchmark: full attention vs memory hole (R-SWA) at production and
higher concurrency, with the production server flags of the submission notebook (vLLM 0.30 wheelhouse, NVFP4,
TP4, MTP-2, 262k context, 11.8 GB KV per GPU, custom all-reduce off). Each config keeps N xhigh requests in flight
on ARC-AGI-2 public eval prompts and samples /metrics every 30 s; the result is generated tokens per second by
time window (contexts deepen over the run), running/waiting counts, KV use and preemptions.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC_NB = ROOT / "notebooks/arc2026-nvarc-orig4b-direct-chain-sg-v030-20261009.ipynb"
import sys
SHORT = "--short" in sys.argv
FIXED = "--fixed" in sys.argv
OUT = ROOT / ("notebooks/arc2026-l4-memhole-concurrency-bench-short-20261009.ipynb" if SHORT else
              "notebooks/arc2026-l4-memhole-fixed-concurrency-bench-20261010.ipynb" if FIXED else
              "notebooks/arc2026-l4-memhole-concurrency-bench-20261009.ipynb")
src_nb = json.loads(SRC_NB.read_text())
template = next("".join(c["source"]).split("\n", 1)[1] for c in src_nb["cells"]
                if "".join(c["source"]).startswith("%%writefile") and "arcprize_system_prompt.txt" in "".join(c["source"]).split("\n", 1)[0])
patch1 = (ROOT / "scripts/speed3090/patch_vllm030.py").read_text()
patch2 = (ROOT / "scripts/lab/patch_rswa_head.py").read_text()

def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(keepends=True)}

def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(keepends=True)}

SETTINGS_SHORT = '''# Short run on the week's leftover quota (~2 h, shared with ARC-3): P2P / custom all-reduce, and whether the
# memory hole starts under TP4. The full concurrency bench runs after the 00:00 UTC quota reset.
BENCH = {
    "model_dataset": "jcole75/qwen38-27b-nvfp4-hf-snapshot-v2",
    "wheel_dataset": "jcole75/vllm0300-cu130-py312-wheelhouse",
    "budget_hours": 2.0,
    "max_tokens": 102400,
    "configs": [
        {"name": "full_default_n32", "backend": None, "window": None, "head": 0, "n": 32, "minutes": 30},
        {"name": "full_default_n32_custom_allreduce", "backend": None, "window": None, "head": 0, "n": 32, "minutes": 30,
         "custom_allreduce": True, "only_if_p2p": True},
        {"name": "memhole_w16k_k8k_n32", "backend": "TRITON_ATTN", "window": 16384, "head": 8192, "n": 32, "minutes": 25},
    ],
}
'''
SETTINGS_FIXED = '''# Fixed-concurrency bench (lab, 10-09 night): the v1 scheduler admits to max-num-seqs at shallow depth and then
# preempts/recomputes in a loop once streams deepen (3090: ~100 -> ~1.5 tok/s), so a shared ceiling penalises the
# config that overflows most. Here each config runs at its own real fit against the ~0.95M-token real pool, with
# in-flight N = max-num-seqs so nothing queues: full attention 12, W40k/K0 20, W16k/K8k 26. 100 min each.
BENCH = {
    "model_dataset": "jcole75/qwen38-27b-nvfp4-hf-snapshot-v2",
    "wheel_dataset": "jcole75/vllm0300-cu130-py312-wheelhouse",
    "budget_hours": 7.2,
    "max_tokens": 102400,
    "configs": [
        # (lab, 10-10): at a fixed fit with no preemption the host tier may add nothing over plain full n12, which would make
        # "lower max-num-seqs" the one-flag fix; W40k + tier absorbs W40k's 40-60 min dip and is the upper bound on the table.
        # W16k/K8k dropped (cap-out cost, 10-09). The tier needs prefix caching (hybrid KV groups).
        {"name": "full_default_n12", "backend": None, "window": None, "head": 0, "n": 12, "minutes": 90, "prefix_caching": True},
        {"name": "full_default_n12_offload32", "backend": None, "window": None, "head": 0, "n": 12, "minutes": 90, "prefix_caching": True, "offload_gb": 32, "only_if_ram_gb": 80},
        {"name": "memhole_w40k_k0_n20", "backend": "TRITON_ATTN", "window": 40960, "head": 0, "n": 20, "minutes": 90},
        {"name": "memhole_w40k_k0_n20_offload32", "backend": "TRITON_ATTN", "window": 40960, "head": 0, "n": 20, "minutes": 90, "prefix_caching": True, "offload_gb": 32, "only_if_ram_gb": 80},
    ],
}
'''

SETTINGS = '''# Full run after the quota reset (configs revised 18:15 CT after the GH200 W40k arm). The short run (10-09) showed the production config fills the real KV pool (~0.95M
# tokens, not the reported 1.26M) by ~24k generated per stream at 32 in flight, with up to 27 waiting; custom
# all-reduce gained nothing (P2P is available). So: longer runs at depth, where eviction (memory hole) and KV pressure
# (full attention) diverge, plus a lower-concurrency full-attention control.
BENCH = {
    "model_dataset": "jcole75/qwen38-27b-nvfp4-hf-snapshot-v2",
    "wheel_dataset": "jcole75/vllm0300-cu130-py312-wheelhouse",
    "budget_hours": 8.8,
    "max_tokens": 102400,
    "configs": [
        # GH200 10-09: W40k/K0 does not lengthen attempts (paired 0.983 vs full attention, 159/172 outputs; W16k/K8k 1.43x),
        # so W40k is the L4 candidate. Its benefit appears only once full-attention streams are deep: 150 min each.
        {"name": "full_default_n32", "backend": None, "window": None, "head": 0, "n": 32, "minutes": 150, "prefix_caching": True},
        {"name": "memhole_w40k_k0_n32", "backend": "TRITON_ATTN", "window": 40960, "head": 0, "n": 32, "minutes": 150},
        # ARC-3's hierarchical KV cache idea: vLLM 0.30 native CPU tier (hybrid models need prefix caching). It cannot
        # raise running streams (decode needs KV on GPU) but turns preemption recompute (prompt + 60k generated) into reloads.
        {"name": "full_default_n32_offload32", "backend": None, "window": None, "head": 0, "n": 32, "minutes": 150,
         "prefix_caching": True, "offload_gb": 32, "only_if_ram_gb": 80},
    ],
}
'''

SETUP = r'''import json, os, subprocess, sys, time
from pathlib import Path
T0 = time.time()
WORK = Path("/kaggle/working/bench"); WORK.mkdir(parents=True, exist_ok=True)

def find_input(slug):
    short = slug.rsplit("/", 1)[-1]
    for root in (Path("/kaggle/input") / short, Path("/kaggle/input") / slug.replace("/", "-"), Path("/kaggle/input/datasets") / slug):
        if root.exists():
            return root
    raise FileNotFoundError(slug)

model_root = next(p.parent for p in sorted(find_input(BENCH["model_dataset"]).rglob("config.json"))
                  if (p.parent / "model.safetensors.index.json").exists())
wheels = sorted(find_input(BENCH["wheel_dataset"]).rglob("*.whl"))
SITE = Path("/tmp/bench_site"); SITE.mkdir(exist_ok=True)
r = subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--target", str(SITE), *map(str, wheels)],
                   capture_output=True, text=True)
(WORK / "pip_install.log").write_text(r.stdout[-20000:] + r.stderr[-20000:])
assert r.returncode == 0, r.stderr[-2000:]
for p in ("patch_vllm030.py", "patch_rswa_head.py"):
    r = subprocess.run([sys.executable, p, "--site", str(SITE)], capture_output=True, text=True)
    print(p, r.returncode, r.stdout.strip().replace("\n", " | ")[:600], r.stderr[-400:])
    assert r.returncode == 0

ENV = os.environ.copy()
ENV.update(PYTHONPATH=str(SITE), PYTHONNOUSERSITE="1", PYTHONSAFEPATH="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
lib_dirs = sorted(str(p) for p in (SITE / "nvidia").glob("*/lib") if p.is_dir())
ENV["LD_LIBRARY_PATH"] = os.pathsep.join(lib_dirs + [ENV.get("LD_LIBRARY_PATH", "")])
# Kaggle exposes libcuda.so.1 without the unversioned name FlashInfer links against (same fix as the submission notebook)
drv = next(Path(p).resolve() for p in ("/usr/lib/x86_64-linux-gnu/libcuda.so.1", "/lib/x86_64-linux-gnu/libcuda.so.1",
                                       "/usr/local/nvidia/lib64/libcuda.so.1", "/usr/lib64/libcuda.so.1") if Path(p).is_file())
link_dir = Path("/tmp/bench_cuda_link"); link_dir.mkdir(exist_ok=True)
(link_dir / "libcuda.so").unlink(missing_ok=True); (link_dir / "libcuda.so").symlink_to(drv)
for k in ("LIBRARY_PATH", "LD_LIBRARY_PATH"):
    ENV[k] = os.pathsep.join(filter(None, [str(link_dir), ENV.get(k, "")]))
p2p = subprocess.run([sys.executable, "-c", "import torch, json; n=torch.cuda.device_count(); "
                      "print(json.dumps([[i == j or torch.cuda.can_device_access_peer(i, j) for j in range(n)] for i in range(n)]))"],
                     env=ENV, capture_output=True, text=True, timeout=300)
P2P = json.loads(p2p.stdout.strip().splitlines()[-1]) if p2p.returncode == 0 else None
ALL_P2P = bool(P2P) and all(all(row) for row in P2P)
gpus = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout
MEMINFO = {l.split(":")[0]: int(l.split()[1]) // (1024 * 1024) for l in Path("/proc/meminfo").read_text().splitlines()
           if l.split(":")[0] in ("MemTotal", "MemAvailable")}  # GiB
(WORK / "environment.json").write_text(json.dumps({"model_root": str(model_root), "wheels": len(wheels), "p2p": P2P,
                                                   "p2p_error": p2p.stderr[-1500:], "gpus": gpus, "meminfo_gib": MEMINFO}, indent=1))
print("model", model_root, "| wheels", len(wheels), "| P2P", P2P, "| setup s", round(time.time() - T0))
'''

PROMPTS = r'''import random
comp = next(p for p in (Path("/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_evaluation_challenges.json"),
                        Path("/kaggle/input/arc-prize-2026-arc-agi-2/arc-agi_evaluation_challenges.json")) if p.is_file())
CH = json.loads(comp.read_text())
TEMPLATE = Path("arcprize_system_prompt.txt").read_text()
fmt = lambda g: json.dumps(g)  # as direct_arm.py's default json grid format

def build_prompt(task, j):
    ex = "".join(f"--Example {i}-- \n\n INPUT: \n\n{fmt(p['input'])}\n\nOUTPUT: \n\n{fmt(p['output'])}\n\n" for i, p in enumerate(task["train"]))
    return TEMPLATE.format(training_examples=ex, test_input=fmt(task["test"][j]["input"]))

ITEMS = [(t, j) for t in sorted(CH) for j in range(len(CH[t]["test"]))]
random.Random(0).shuffle(ITEMS)          # same request order for every config
print(len(ITEMS), "eval outputs as load")
'''

BENCH_CELL = r'''import re, signal, threading, urllib.request
PORT, MODEL = 8042, "qwen38-bench"

def http(path, body=None, timeout=60):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()

def metrics():
    out = {}
    try:
        text = http("/metrics", timeout=20).decode()
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)[:200]}
    for line in text.splitlines():
        m = re.match(r"^(vllm:(generation_tokens_total|prompt_tokens_total|num_requests_running|num_requests_waiting|kv_cache_usage_perc|num_preemptions_total))(\{[^}]*\})? ([0-9.eE+-]+)$", line)
        if m:
            out[m.group(2)] = out.get(m.group(2), 0.0) + float(m.group(4))
    return out

def model_dir(cfg):
    if not cfg["window"]:
        return model_root
    d = Path(f"/tmp/bench_variant_rswa{cfg['window']}"); d.mkdir(exist_ok=True)
    for f in model_root.iterdir():
        if f.name != "config.json" and not (d / f.name).exists():
            (d / f.name).symlink_to(f)
    c = json.loads((model_root / "config.json").read_text())
    c["rswa_window"] = cfg["window"]
    if isinstance(c.get("text_config"), dict):
        c["text_config"]["rswa_window"] = cfg["window"]
    (d / "config.json").write_text(json.dumps(c, indent=1))
    return d

def start(cfg, log):
    env = dict(ENV, ARC_RSWA_HEAD=str(cfg["head"]))
    if cfg["window"]:
        env["ARC_RSWA_PREFIX_CAP"] = "16384"
    cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", str(model_dir(cfg)), "--host", "127.0.0.1",
           "--port", str(PORT), "--served-model-name", MODEL, "--quantization", "compressed-tensors",
           "--tensor-parallel-size", "4", "--distributed-executor-backend", "mp", "--max-model-len", "262144",
           "--max-num-seqs", str(cfg["n"]), "--max-num-batched-tokens", "8192", "--kv-cache-memory-bytes", "11811160064",
           "--kv-cache-dtype", "auto", "--reasoning-parser", "qwen3", "--language-model-only", "--no-enable-log-requests",
           "--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": 2}),
           ("--enable-prefix-caching" if cfg.get("prefix_caching") else "--no-enable-prefix-caching"),  # R-SWA arms run without it
           "--attention-config", json.dumps({"use_trtllm_attention": False})]
    if cfg.get("offload_gb"):
        cmd += ["--kv-offloading-size", str(cfg["offload_gb"]), "--kv-offloading-backend", "native"]
    if not cfg.get("custom_allreduce"):
        cmd.append("--disable-custom-all-reduce")
    if cfg["backend"]:
        cmd += ["--attention-backend", cfg["backend"]]
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, preexec_fn=os.setsid)
    t = time.time()
    while time.time() - t < 1800:
        if proc.poll() is not None:
            return proc, False
        try:
            http("/health", timeout=5); return proc, True
        except Exception:  # noqa: BLE001
            time.sleep(10)
    return proc, False

def stop(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=90)
    except Exception:  # noqa: BLE001
        try: os.killpg(proc.pid, signal.SIGKILL)
        except Exception: pass  # noqa: E701
    for _ in range(30):
        busy = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        if not busy:
            break
        time.sleep(5)

def run_config(cfg):
    name = cfg["name"]; out = WORK / name; out.mkdir(exist_ok=True)
    with (out / "server.log").open("w") as log:
        t_launch = time.time(); proc, ok = start(cfg, log)
        rec = {"config": cfg, "server_ready_seconds": round(time.time() - t_launch), "ok": ok}
        if not ok:
            stop(proc); rec["error"] = "server failed"; (out / "result.json").write_text(json.dumps(rec, indent=1)); return rec
        stop_at = time.time() + 60 * cfg["minutes"]; lock = threading.Lock(); nxt = [0]; done = []
        samples = []; t_load = time.time()

        def worker():
            while time.time() < stop_at:
                with lock:
                    t, j = ITEMS[nxt[0] % len(ITEMS)]; nxt[0] += 1
                body = {"model": MODEL, "messages": [{"role": "user", "content": build_prompt(CH[t], j)}],
                        "max_tokens": BENCH["max_tokens"], "chat_template_kwargs": {"reasoning_effort": "xhigh"}, "seed": 0}
                t1 = time.time()
                try:
                    r = json.loads(http("/v1/chat/completions", body, timeout=max(30, stop_at - time.time() + 30)))
                    u = r.get("usage") or {}
                    with lock:
                        done.append({"task": t, "test_index": j, "completion_tokens": u.get("completion_tokens"),
                                     "finish": r["choices"][0].get("finish_reason"), "seconds": round(time.time() - t1, 1)})
                except Exception:  # noqa: BLE001
                    if time.time() >= stop_at:
                        return
                    time.sleep(2)  # transient error: keep the in-flight count at N

        def sampler():
            while time.time() < stop_at + 5:
                m = metrics(); m["t"] = round(time.time() - t_load, 1); samples.append(m); time.sleep(30)
        threads = [threading.Thread(target=worker, daemon=True) for _ in range(cfg["n"])] + [threading.Thread(target=sampler, daemon=True)]
        for th in threads:
            th.start()
        while time.time() < stop_at:
            time.sleep(15)
        final = metrics()
        stop(proc)
    good = [s for s in samples if "generation_tokens_total" in s]
    def window(a, b):
        w = [s for s in good if 60 * a <= s["t"] <= 60 * b]
        if len(w) < 2:
            return None
        return round((w[-1]["generation_tokens_total"] - w[0]["generation_tokens_total"]) / (w[-1]["t"] - w[0]["t"]), 1)
    wins = [(a, a + 10) for a in range(0, 150, 10)]
    rec.update(load_minutes=cfg["minutes"], completed=len(done), started=nxt[0],
               tok_per_s={f"{a}-{b}min": window(a, b) for a, b in wins if b <= cfg["minutes"] + 1},
               mean_running={f"{a}-{b}min": round(sum(s.get("num_requests_running", 0) for s in good if 60*a <= s["t"] <= 60*b) /
                                                  max(1, sum(1 for s in good if 60*a <= s["t"] <= 60*b)), 1) for a, b in wins if b <= cfg["minutes"] + 1},
               max_waiting=max((s.get("num_requests_waiting", 0) for s in good), default=None),
               max_kv=max((s.get("kv_cache_usage_perc", 0) for s in good), default=None),
               preemptions=final.get("num_preemptions_total"), generated_total=final.get("generation_tokens_total"),
               prompt_tokens_total=final.get("prompt_tokens_total"))  # includes recompute after preemption
    (out / "samples.jsonl").write_text("\n".join(json.dumps(s) for s in samples))
    (out / "completed.jsonl").write_text("\n".join(json.dumps(d) for d in done))
    (out / "result.json").write_text(json.dumps(rec, indent=1))
    return rec

RESULTS = []
for cfg in BENCH["configs"]:
    if cfg.get("only_if_ram_gb") and MEMINFO.get("MemAvailable", 0) < cfg["only_if_ram_gb"]:
        print("skip", cfg["name"], "(host RAM", MEMINFO, ")"); continue
    if cfg.get("only_if_p2p") and not ALL_P2P:
        print("skip", cfg["name"], "(no full P2P)"); continue
    spent = (time.time() - T0) / 3600
    if spent + (cfg["minutes"] + 12) / 60 > BENCH["budget_hours"]:
        print("skip", cfg["name"], "(budget)"); continue
    r = run_config(cfg); RESULTS.append(r)
    print(json.dumps({k: r.get(k) for k in ("config", "ok", "server_ready_seconds", "tok_per_s", "mean_running", "max_waiting", "max_kv", "preemptions", "completed")}), flush=True)
(WORK / "summary.json").write_text(json.dumps(RESULTS, indent=1))
print("BENCH_DONE", round((time.time() - T0) / 3600, 2), "h")
'''

cells = [
    md("# L4x4 throughput: full attention vs memory hole (R-SWA), production server flags\n\n"
       "Self-contained benchmark (2026-10-09). Same vLLM 0.30 wheelhouse, NVFP4 weights and server flags as the submission "
       "notebook, plus the memory-hole patches (env-gated, inline below). Each config keeps N xhigh requests in flight on "
       "ARC-AGI-2 public eval prompts and samples vLLM /metrics every 30 s. Output: generated tokens/s per 10-minute window, "
       "running/waiting requests, KV use, preemptions. No answers are scored.\n"),
    code(SETTINGS_SHORT if SHORT else SETTINGS_FIXED if FIXED else SETTINGS),
    code("%%writefile arcprize_system_prompt.txt\n" + template),
    code("%%writefile patch_vllm030.py\n" + patch1),
    code("%%writefile patch_rswa_head.py\n" + patch2),
    code(SETUP), code(PROMPTS), code(BENCH_CELL),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"},
                                   "kaggle": {"accelerator": "nvidiaL4", "isGpuEnabled": True, "isInternetEnabled": False,
                                              "language": "python", "sourceType": "notebook"}},
      "nbformat": 4, "nbformat_minor": 4}
OUT.write_text(json.dumps(nb, indent=1) + "\n")
print(OUT)
