# Author: Claude Opus 5.5 (autoresearch-arena session)
# Date: 12-October-2026
# PURPOSE: One Kaggle 4xL4 run that measures the 4-bit options for the ARC-2 Qwen3.8-27B server on a newer vLLM
#   (installed from PyPI with internet on; the shipped notebook's vLLM 0.19 has no 4-bit KV cache). For each
#   server setting in CONFIGS it starts vLLM, records the engine's own KV capacity lines, then fills lanes with
#   long prompts (public ARC tasks, as Bubba's bench_cell.py builds them), waits until every lane is decoding and
#   nothing is waiting, and measures decode tokens/s from the server's /metrics over a fixed window, plus MTP
#   acceptance and KV usage. A stage adds lanes to the running ones (16, then 32), so one prompt-reading pass
#   serves two lane counts. Settings run in order of value and are skipped when the cap is near. Results:
#   /kaggle/working/bench4.json and one BENCH4_RESULT line; server logs are kept per setting.
#   build_bench4.py fills the three double-underscore placeholders below (cap, settings, window).
# SRP/DRY check: Pass - measurement only; the notebook's gate and install cells come from build_bench4.py.
import json, os, random, re, shlex, signal, subprocess, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

CAP_MIN = __CAP_MIN__
CONFIGS = __CONFIGS__
WINDOW_S = __WINDOW_S__
BASE = "http://127.0.0.1:8000"
WORK = os.environ.get("BENCH4_WORK", "/kaggle/working")
DEADLINE = RUN_START_TS + CAP_MIN * 60 - 120
RESULTS = {"configs": [], "cap_min": CAP_MIN, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(RUN_START_TS))}
SERVER = {"proc": None}


def left():
    return DEADLINE - time.time()


def save():
    tmp = f"{WORK}/bench4.json.tmp"
    json.dump(RESULTS, open(tmp, "w"), indent=1)
    os.replace(tmp, f"{WORK}/bench4.json")


def post(route, body, timeout=60):
    req = urllib.request.Request(BASE + route, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def ready():
    try:
        with urllib.request.urlopen(BASE + "/v1/models", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


def server_cmd(cfg):
    if os.environ.get("BENCH4_FAKE_SERVER_CMD"):
        return shlex.split(os.environ["BENCH4_FAKE_SERVER_CMD"]) + ["--kv", cfg["kv"]]
    spec = dict(cfg.get("spec") or {"method": "mtp", "num_speculative_tokens": cfg.get("mtp", 6)})
    spec.setdefault("attention_backend", "TRITON_ATTN")
    if spec.get("model_var"):                 # a separate drafter model (DFlash2), found by the setup cell
        spec["model"] = globals()[spec.pop("model_var")]
    cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", cfg["model_dir"],
           "--served-model-name", "qwen3.8-27b", "--host", "127.0.0.1", "--port", "8000",
           "--tensor-parallel-size", "4", "--gpu-memory-utilization", str(cfg.get("gpu_util", 0.96)),
           "--max-model-len", "131072", "--max-num-seqs", str(cfg.get("max_seqs", 32)),
           "--max-num-batched-tokens", str(cfg.get("batched", 8192)),
           "--trust-remote-code", "--default-chat-template-kwargs", '{"reasoning_effort": "xhigh"}',
           "--reasoning-parser", "qwen3", "--limit-mm-per-prompt", '{"image": 0, "video": 0}',
           "--kv-cache-dtype", cfg["kv"], "--attention-backend", "TRITON_ATTN",
           "--no-async-scheduling", "--speculative-config", json.dumps(spec)]
    if cfg.get("profile"):                   # idle until /start_profile; per-rank time tables land in the dir
        cmd += ["--profiler-config", json.dumps({"profiler": "torch", "torch_profiler_dir": f"{WORK}/prof_{cfg['name']}",
                                                  "torch_profiler_with_stack": False})]
    return cmd + cfg.get("extra", [])


def server_env(cfg=None):
    env = os.environ.copy()
    env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    env["VLLM_LOGGING_LEVEL"] = "INFO"
    real = "/usr/local/nvidia/lib64"          # the real 580 driver first, as the shipped notebook does
    if os.path.exists(real + "/libcuda.so"):
        env["LD_LIBRARY_PATH"] = real + ":" + env.get("LD_LIBRARY_PATH", "")
        env["LIBRARY_PATH"] = real + ":" + env.get("LIBRARY_PATH", "")   # for any JIT link (-lcuda), as shipped
        env["LD_PRELOAD"] = real + "/libcuda.so"
    # bench4 v1 (12-Oct 03:23 UTC) died in warmup: vLLM 0.31's default FlashInfer top-k/top-p sampler JIT-compiles on
    # first use (no flashinfer-cubin on PyPI) and its link step could not find -lcuda. vLLM's own sampler needs no JIT.
    env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    # bench10: a setting may carry its own NCCL variables, fixed or picked by the setup cell's all-reduce timings.
    cfg = cfg or {}
    env.update(cfg.get("env") or {})
    if cfg.get("env_var"):
        env.update(globals().get(cfg["env_var"]) or {})
    return env


def stop_server():
    p = SERVER["proc"]
    if p is None:
        return
    try:
        os.killpg(os.getpgid(p.pid), signal.SIGTERM)
        p.wait(timeout=60)
    except Exception:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except Exception:
            pass
    SERVER["proc"] = None
    for _ in range(60):                       # wait until the cards are free before the next start
        used = os.popen("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null").read().split()
        if not used or max(int(x) for x in used) < 2000:
            break
        time.sleep(2)


def server_dead():
    p = SERVER["proc"]
    return p is not None and p.poll() is not None


def start_server(cfg, logf):
    SERVER["proc"] = subprocess.Popen(server_cmd(cfg), stdout=open(logf, "w"), stderr=subprocess.STDOUT,
                                      stdin=subprocess.DEVNULL, start_new_session=True, env=server_env(cfg))
    t0 = time.time()
    while time.time() - t0 < min(1200, max(60, left() - 300)):
        if ready():
            return round(time.time() - t0, 1)
        if SERVER["proc"].poll() is not None:
            return None
        time.sleep(3)
    return None


def log_lines(logf):
    try:
        return open(logf, errors="ignore").read().splitlines()
    except Exception:
        return []


def capacity(logf):
    out = {}
    for l in log_lines(logf):
        m = re.search(r"GPU KV cache size: ([\d,]+) tokens", l)
        if m:
            out["kv_cache_size_tokens"] = int(m.group(1).replace(",", ""))
        m = re.search(r"Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x", l)
        if m:
            out["max_concurrency"] = [int(m.group(1).replace(",", "")), float(m.group(2))]
        if "attention backend" in l.lower() or "LinearKernel" in l:
            out.setdefault("backend_lines", []).append(l.strip()[-160:])
    if "backend_lines" in out:
        out["backend_lines"] = out["backend_lines"][:6]
    return out


def scrape():
    out = {}
    try:
        with urllib.request.urlopen(BASE + "/metrics", timeout=5) as r:
            text = r.read().decode()
    except Exception:
        return out
    for line in text.splitlines():
        if line.startswith("#") or not line.strip() or "per_pos" in line:
            continue
        name = line.split("{")[0].split(" ")[0]
        try:
            val = float(line.rsplit(" ", 1)[1])
        except Exception:
            continue
        out[name] = max(out.get(name, 0.0), val) if "usage_perc" in name else out.get(name, 0.0) + val
    return out


def metric(s, *needles):
    for k, v in s.items():
        if all(n in k for n in needles) and not k.endswith("_created"):
            return v
    return None


# --- prompts: public ARC tasks concatenated to a target length (Bubba's bench_cell.py recipe) ---
TASKS = {}
for fn in ("arc-agi_evaluation_challenges.json", "arc-agi_training_challenges.json"):
    p = f"{ARC_DATA}/{fn}"
    if os.path.exists(p):
        TASKS.update(json.load(open(p)))
IDS = sorted(TASKS)


def grid(g):
    return "\n".join("".join(str(c) for c in row) for row in g)


def task_text(tid, t):
    parts = [f"## Puzzle {tid}"]
    for i, ex in enumerate(t["train"]):
        parts.append(f"Example {i + 1} input:\n{grid(ex['input'])}\nExample {i + 1} output:\n{grid(ex['output'])}")
    for i, ex in enumerate(t["test"]):
        parts.append(f"Test {i + 1} input:\n{grid(ex['input'])}")
    return "\n\n".join(parts) + "\n\n"


TEXTS = {i: task_text(i, TASKS[i]) for i in IDS}
NTOK = {}
HEAD = ("Below are many ARC-AGI puzzles. Each maps input grids to output grids by one hidden rule. "
        "Study them all; the last puzzle is the one you must solve.\n\n")
TAIL = "Solve the last puzzle: give its test output grid(s), one digit per cell, rows on separate lines."


def count_tokens(text):
    with post("/tokenize", {"model": "qwen3.8-27b", "prompt": text, "add_special_tokens": False}) as r:
        return json.loads(r.read())["count"]


def build_prompt(target, seed):
    if not NTOK:
        with ThreadPoolExecutor(16) as ex:
            NTOK.update(zip(IDS, ex.map(lambda i: count_tokens(TEXTS[i]), IDS)))
    order = IDS[:]
    random.Random(seed).shuffle(order)
    chunks, n = [HEAD], 40
    for i in order:
        if n + NTOK[i] > target:
            continue
        chunks.append(TEXTS[i])
        n += NTOK[i]
        if n > target - 300:
            break
    return "".join(chunks) + TAIL


def lane(prompt, rec, stop):
    body = {"model": "qwen3.8-27b", "messages": [{"role": "user", "content": prompt}], "temperature": 1.0,
            "top_p": 0.95, "top_k": 20, "max_tokens": 20000, "min_tokens": 20000, "ignore_eos": True, "stream": True}
    try:
        with post("/v1/chat/completions", body, timeout=max(60, left() + 60)) as r:
            for raw in r:
                if "t_first" not in rec and raw.strip().startswith(b"data:"):
                    rec["t_first"] = time.time()
                if stop.is_set():
                    break
    except Exception as e:
        if not stop.is_set():
            rec["error"] = str(e)[:200]


def measure(n_lanes, label):
    """Wait until every started lane decodes, nothing waits and no prompt is being read, then read /metrics over
    WINDOW_S."""
    t0, last_prompt, t_all = time.time(), None, None
    while left() > WINDOW_S + 30:
        if server_dead():
            # bench6 (12-Oct): the DFlash2 server died of OOM on its first batch and this loop waited out the cap.
            return {"lanes": n_lanes, "skipped": "server died", "log_tail": [l[-200:] for l in log_lines(LOGF)[-12:]]}
        s = scrape()
        firsts = sum(1 for r in RECS if "t_first" in r)
        waiting = metric(s, "num_requests_waiting") or 0
        running = metric(s, "num_requests_running") or 0
        prompt = metric(s, "prompt_tokens_total")
        if firsts >= n_lanes and t_all is None:
            t_all = time.time()
        if firsts >= n_lanes and waiting == 0 and running >= n_lanes and prompt == last_prompt:
            break
        if t_all is not None and time.time() - t_all > 180:
            break                             # lanes preempted or re-reading: measure anyway and say so below
        last_prompt = prompt
        time.sleep(3)
    else:
        return {"lanes": n_lanes, "skipped": "cap reached before all lanes decoded"}
    fill_s = round(time.time() - t0, 1)
    s0 = scrape()
    contested = {"running": metric(s0, "num_requests_running"), "waiting": metric(s0, "num_requests_waiting")}
    a, ta = scrape(), time.time()
    usage = []
    while time.time() - ta < WINDOW_S:
        time.sleep(5)
        u = metric(scrape(), "cache_usage_perc")
        if u is not None:
            usage.append(u)
    b, tb = scrape(), time.time()
    out = {"lanes": n_lanes, "label": label, "fill_s": fill_s, "window_s": round(tb - ta, 1), "at_start": contested}
    g = [metric(x, "generation_tokens_total") for x in (a, b)]
    if None not in g:
        out["decode_tok_s"] = round((g[1] - g[0]) / (tb - ta), 1)
        out["decode_tok_s_per_lane"] = round(out["decode_tok_s"] / n_lanes, 2)
    d = [metric(x, "spec_decode_num_drafts") for x in (a, b)]
    acc = [metric(x, "spec_decode_num_accepted_tokens") for x in (a, b)]
    if None not in d and None not in acc and d[1] > d[0]:
        out["mtp_accept_len"] = round(1 + (acc[1] - acc[0]) / (d[1] - d[0]), 2)
        out["ms_per_step"] = round(1000 * (tb - ta) / ((d[1] - d[0]) / n_lanes), 1)
    p = [metric(x, "prompt_tokens_total") for x in (a, b)]
    if None not in p:
        out["prompt_tokens_in_window"] = p[1] - p[0]
    if usage:
        out["kv_usage_max"] = round(max(usage), 3)
    errs = [r["error"] for r in RECS if r.get("error")]
    if errs:
        out["lane_errors"] = errs[:3]
    return out


def bg_download(repo, dest):
    code = ("from huggingface_hub import snapshot_download; "
            f"snapshot_download({repo!r}, local_dir={dest!r}, max_workers=16)")
    return subprocess.Popen([sys.executable, "-c", code], stdout=open(f"{WORK}/download_{os.path.basename(dest)}.log", "w"),
                            stderr=subprocess.STDOUT, start_new_session=True)


DOWNLOADS = {}
for cfg in CONFIGS:
    if cfg.get("hf_repo") and cfg["hf_repo"] not in DOWNLOADS:
        dest = "/tmp/" + cfg["hf_repo"].replace("/", "__")
        DOWNLOADS[cfg["hf_repo"]] = (bg_download(cfg["hf_repo"], dest), dest)
        print(f"[bench4] downloading {cfg['hf_repo']} to {dest} in the background", flush=True)

for cfg in CONFIGS:
    # A setting whose KV format already failed to start falls back to its fallback_kv, so the run still measures
    # the other half of the change (here: INT4 weights with the fp8 cache, which vLLM 0.19 can also run).
    if cfg.get("fallback_kv") and any(r.get("error") and r["kv"] == cfg["kv"] for r in RESULTS["configs"]):
        cfg = dict(cfg, kv=cfg["fallback_kv"], name=cfg["name"] + "-fallback-" + cfg["fallback_kv"])
    res = {"name": cfg["name"], "kv": cfg["kv"], "stages": [], "spec": (cfg.get("spec") or {}).get("method", "mtp")}
    RESULTS["configs"].append(res)
    if left() < cfg.get("min_left_s", 900):
        res["skipped"] = f"only {left():.0f} s left"
        save()
        continue
    if cfg.get("env_var"):
        res["env"] = globals().get(cfg["env_var"])
        if not res["env"]:
            res["skipped"] = f"{cfg['env_var']} not set (no NCCL setting beat the default)"
            save()
            continue
    elif cfg.get("env"):
        res["env"] = cfg["env"]
    if cfg.get("hf_repo"):
        proc, dest = DOWNLOADS[cfg["hf_repo"]]
        while proc.poll() is None and left() > 900:
            time.sleep(5)
        if proc.poll() != 0:
            res["skipped"] = f"download of {cfg['hf_repo']} failed or unfinished (rc {proc.poll()})"
            save()
            continue
        cfg["model_dir"] = dest
    else:
        cfg["model_dir"] = globals().get(cfg.get("model_var", "MODEL_DIR"))
        needs = [v for v in (cfg.get("model_var"), (cfg.get("spec") or {}).get("model_var")) if v]
        if not cfg["model_dir"] or any(not globals().get(v) for v in needs):
            res["skipped"] = f"{needs} not attached"
            save()
            continue
    logf = LOGF = f"{WORK}/vllm_{cfg['name']}.log"
    print(f"[bench4] start {cfg['name']} ({left() / 60:.0f} min left)", flush=True)
    res["startup_s"] = start_server(cfg, logf)
    res.update(capacity(logf))
    if res["startup_s"] is None:
        res["error"] = "server did not come up"
        res["log_tail"] = [l[-200:] for l in log_lines(logf)[-25:]]
        print(f"[bench4] {cfg['name']} failed to start:\n" + "\n".join(res["log_tail"]), flush=True)
        stop_server()
        save()
        continue
    print(f"[bench4] {cfg['name']} ready in {res['startup_s']} s; capacity {res.get('kv_cache_size_tokens')} "
          f"{res.get('max_concurrency')}", flush=True)
    RECS, stop, threads, started = [], threading.Event(), [], 0
    for n_lanes, depth in cfg["stages"]:
        if left() < 300 + WINDOW_S:
            res["stages"].append({"lanes": n_lanes, "skipped": "cap"})
            break
        if cfg.get("fresh_stages") and started:
            # bench4 v2 (12-Oct): adding lanes while others decode starved the new prompts (16 extra 20k prompts took
            # 33 min), the old lanes hit max_tokens meanwhile and the pool overflowed. Each lane count now starts clean.
            stop.set()
            t_drain = time.time()
            while time.time() - t_drain < 120 and (metric(scrape(), "num_requests_running") or 0) > 0:
                time.sleep(2)
            RECS[:], stop, started = [], threading.Event(), 0
        for k in range(started, n_lanes):
            rec = {}
            RECS.append(rec)
            th = threading.Thread(target=lane, args=(build_prompt(depth, 7919 * k + 13), rec, stop), daemon=True)
            th.start()
            threads.append(th)
        started = n_lanes
        st = measure(n_lanes, f"{n_lanes} lanes at ~{depth // 1000}k")
        st["depth_target"] = depth
        res["stages"].append(st)
        print(f"[bench4] {cfg['name']} stage: {json.dumps(st)[:1500]}", flush=True)
        save()
        if st.get("skipped") == "server died":
            break
    if cfg.get("profile") and left() > 180 and any(st.get("decode_tok_s") for st in res["stages"]):
        # One window of the torch profiler at the last lane count, while every lane is still decoding.
        try:
            post("/start_profile", {}, timeout=120).read()
            time.sleep(cfg.get("profile_s", 8))
            post("/stop_profile", {}, timeout=600).read()
            pdir = f"{WORK}/prof_{cfg['name']}"
            res["profile"] = {"dir": pdir, "files": sorted(os.listdir(pdir)) if os.path.isdir(pdir) else []}
        except Exception as e:
            res["profile"] = {"error": str(e)[:200]}
        print(f"[bench4] {cfg['name']} profile: {res['profile']}", flush=True)
        save()
    stop.set()
    stop_server()
    res["log_errors"] = [l[-200:] for l in log_lines(logf) if "Error" in l or "error:" in l][:5]
    save()

for p, _ in DOWNLOADS.values():
    if p.poll() is None:
        p.kill()
print("BENCH4_RESULT " + json.dumps(RESULTS), flush=True)
if globals().get("_WATCHDOG") is not None:
    _WATCHDOG.kill()                          # the setup cell's hard-stop timer is no longer needed
