#!/usr/bin/env python3
"""
Author: Claude Opus 5.5 (autoresearch-arena session); the landing scorer by Claude Fable 5.1 Medium
Date: 12-October-2026, 16-October-2026
PURPOSE: Build the ARC-2 long-thinking Qwen3.8-27B notebook for Kaggle 4xL4: our w4-vote notebook (Delong Yang's
    pipeline with xhigh thinking, the forced close at the cap and voting) plus the natural-first vote rules from
    the Jethro long-think run (bubba-workspace tools/arc2/jethro_vote_run.py install_natural_first, embedded
    verbatim so there is one source), with a 90k thinking cap by default, up to three samples a task, and the
    server settings the speed work picks: weights (official FP8 or the public GPTQ W4A16), vLLM 0.19 (the
    wheelhouse dataset) or 0.31 (our offline wheelhouse notebook, which adds the 4-bit KV cache), KV format, lanes
    and MTP depth.
    Commit runs: by default the notebook's own short plumbing check. With --evalbench-min N, a commit run instead
    runs the real pipeline on the public evaluation set for N minutes and reports tokens/s by five-minute window
    (from vLLM's /metrics) plus how the finished samples scored: the speed loop's real-conditions measuring stick,
    with answers. Since 16-Oct it also scores every sample the minute it lands (timeline.jsonl: task, forced,
    tokens, right, minute) and prints a running tally, so the live log shows right answers per hour while the run
    is going, and the server watchdog runs for the whole measurement (the 16-Oct direct-only control is five hours).
    Output: <out>/<name>/ with the notebook and kernel-metadata.json (markbarney/<slug>, NvidiaL4, internet off).
    Usage: build_longthink.py --name lt-fp8-v019 [--weights fp8|w4a16] [--vllm 0.19|0.31] [--kv fp8|int4_per_token_head]
           [--lanes 16] [--mtp 6] [--think-cap 90000] [--max-samples 3] [--stop-new-min 45] [--evalbench-min 0]
           [--drafter mtp|dflash] [--sharded-sampling] [--kv-cache-gib 9.2] [--admit-kv 0.85]
SRP/DRY check: Pass - assembly only; the pipeline, vote and natural-first code are reused verbatim from their sources.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMP = Path("/Volumes/Samsung 9100 SSD/kaggle/arc-prize-2026-arc-agi-2")
BASE_NB = COMP / "ours/qwen38-w4-vote/arc2-qwen38-w4-vote.ipynb"
BASE_META = COMP / "ours/qwen38-w4-vote/kernel-metadata.json"
NATURAL_FIRST_SRC = Path.home() / "bubba-workspace/tools/arc2/jethro_vote_run.py"
OUT = COMP / "longthink"

WEIGHTS = {"fp8": ("qwen3-8-27b-fp8", "mikedan7/qwen3-8-27b-fp8-official/PyTorch/hf-fp8/1"),
           "w4a16": ("qwen3-8-27b-gptq-w4a16", "josephayanda/qwen3-8-27b-gptq-w4a16/PyTorch/default/2")}

INSTALL_031 = r'''
# --- vLLM 0.31.0 from our offline wheelhouse (12-Oct-2026): internet is not allowed on 4xL4 here. torch 2.13 is a
# CUDA 13 build, which needs the real 580 driver; the notebook kernel itself would load the image's 570 compat
# driver, so torch is never imported in the kernel - the check runs in a subprocess with the real driver preloaded,
# exactly as the server cell launches vLLM. ---
import subprocess, sys
_whl = sorted(glob.glob("/kaggle/input/**/vllm-0.31.0-*.whl", recursive=True))
if not _whl:
    raise SystemExit("the vLLM 0.31.0 wheelhouse is not attached")
WHEEL_DIR = os.path.dirname(_whl[0])
print("=== Step 1: Install vLLM 0.31.0 from", WHEEL_DIR, "===")
proc = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-input", "--no-index", "--find-links",
                       WHEEL_DIR, "vllm==0.31.0"], text=True, capture_output=True, timeout=1500)
print(proc.stdout[-1500:])
if proc.returncode != 0:
    print(proc.stderr[-3000:])
    raise SystemExit(f"pip install failed with code {proc.returncode}")
_env = os.environ.copy()
if os.path.exists("/usr/local/nvidia/lib64/libcuda.so"):
    _env["LD_LIBRARY_PATH"] = "/usr/local/nvidia/lib64:" + _env.get("LD_LIBRARY_PATH", "")
    _env["LD_PRELOAD"] = "/usr/local/nvidia/lib64/libcuda.so"
_v = subprocess.run([sys.executable, "-c", "import torch, vllm; ok = torch.cuda.is_available(); print('vllm', "
                     "vllm.__version__, '| torch', torch.__version__, '| gpus seen', torch.cuda.device_count() if ok "
                     "else 0)"], capture_output=True, text=True, env=_env)
print(_v.stdout[-500:], _v.stderr[-1500:])
if "gpus seen 4" not in _v.stdout:
    raise SystemExit("the new torch does not see the four GPUs")
print("\n=== Install complete ===")
'''


def code(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src}


def md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src}


def sub(text: str, old: str, new: str, what: str) -> str:
    if text.count(old) != 1:
        raise SystemExit(f"{what}: expected one match, found {text.count(old)}: {old!r}")
    return text.replace(old, new)


def natural_first_cell(lanes: int, think_cap: int, max_samples: int, stop_new_min: int) -> str:
    src = NATURAL_FIRST_SRC.read_text()
    m = re.search(r"^def install_natural_first\(.*?^    g\[\"Ballot\"\] = Ballot\n", src, re.S | re.M)
    if not m:
        raise SystemExit("install_natural_first not found in jethro_vote_run.py")
    return (f'''# Natural-first voting (Jethro long-think run, 10-Oct-2026), embedded verbatim from bubba-workspace
# tools/arc2/jethro_vote_run.py: a natural finish votes 1.0, a forced one 0.1, a second guess a twentieth; ties go to
# the grid whose natural sample thought least; a third sample only settles a task whose first two were both forced or
# disagree; every request is clamped to the context window so a sample at the cap never dies on a 400.
import json, os, threading, time, urllib.request
from pathlib import Path
BASE, MODEL = "http://127.0.0.1:8000", "qwen3.8-27b"
CTX = 131072
LANES = {lanes}
THINK_CAP = {think_cap}
MAX_SAMPLES = {max_samples}
STOP_NEW_SEC = {stop_new_min * 60}

''' + m.group(0))


EVALBENCH = r'''

def _eb_windows(trace):
    # Per five-minute window: decode tok/s, prompt tok/s read (prefill load), preemptions (lanes evicted when the KV
    # pool fills, then re-read from scratch: the DFlash2 pool is ~0.7M tokens against ~1.0M for MTP), drafter
    # acceptance (tokens per step), and the running/waiting/KV gauges at the window's end.
    def m(v, suffix):
        return next((x for k, x in v.items() if k.endswith(suffix)), None)

    rows, last = [], None
    for ts, v in trace:
        if m(v, "generation_tokens_total") is None:
            continue
        if last is None or ts - last[0] >= 300:
            if last is not None:
                dt, lv = ts - last[0], last[1]
                d = lambda s: (m(v, s) or 0.0) - (m(lv, s) or 0.0)  # noqa: E731
                drafts = d("spec_decode_num_drafts_total")
                rows.append({"t_min": round(ts / 60, 1), "tok_s": round(d("generation_tokens_total") / dt, 1),
                             "prompt_tok_s": round(d("prompt_tokens_total") / dt, 1),
                             "preemptions": d("num_preemptions_total"),
                             "accept_len": round(1 + d("spec_decode_num_accepted_tokens_total") / drafts, 2)
                             if drafts else None,
                             "running": m(v, "num_requests_running"), "waiting": m(v, "num_requests_waiting"),
                             "kv": next((round(x, 3) for k, x in v.items() if "cache_usage_perc" in k), None)})
            last = (ts, v)
    return rows



ADMIT_STATS = {"waits": 0, "wait_s": 0.0}


def _install_admission(g, frac):
    # Son's pass plan (#arc-2, 12-Oct), as admission by memory: lanes run as wide as LANES while contexts are short,
    # but a lane waits to START a new sample while the server's KV pool is at or above `frac` full, so the long
    # tries finish in the room the short ones free (like 22 -> 16 -> 12 lanes, with nothing saved or re-read).
    # vLLM still preempts and recomputes if running lanes outgrow the pool. One lane is let in at a time, with a
    # short pause, so a freed block is not claimed by every waiting lane at once.
    inner = g["sample_once"]
    gate = threading.Lock()

    def kv_usage():
        # Same match as the evalbench sampler ("cache_usage_perc" in the name), so a renamed gauge (kv_ vs gpu_)
        # cannot silently turn the gate off. A missing gauge is printed once, since it means no admission control.
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/metrics", timeout=5) as r:
                for line in r.read().decode().splitlines():
                    if not line.startswith("#") and "cache_usage_perc" in line.split("{")[0].split(" ")[0]:
                        return float(line.rsplit(" ", 1)[1])
        except Exception:
            return None
        if not ADMIT_STATS.get("no_gauge"):
            ADMIT_STATS["no_gauge"] = True
            print("[admit] WARNING: no KV usage gauge on /metrics, so new samples are not gated", flush=True)
        return None

    def sample_once(tid, task, seed, think_cap=None, effort="xhigh"):
        t0 = time.time()
        with gate:
            while seconds_left() > STOP_NEW_SEC:
                u = kv_usage()
                if u is None or u < frac:
                    break
                time.sleep(5)
            if time.time() - t0 > 5:
                ADMIT_STATS["waits"] += 1
                ADMIT_STATS["wait_s"] += time.time() - t0
            time.sleep(2)
        return inner(tid, task, seed, think_cap, effort)

    g["sample_once"] = sample_once
    print(f"[admit] new samples wait while the KV pool is {frac:.0%} full or more (up to {g.get('LANES')} lanes)",
          flush=True)

def _sample_right(sols, t, r):
    # One sample's own answer against the public solution (Kaggle's rule on its two attempts).
    p = (r.get("payload") or {}).get(t) or {}
    n = len(sols[t])
    if n == 1:
        return sols[t][0] in (p.get("attempt_1"), p.get("attempt_2"))
    return all(sols[t][i] == p.get(f"attempt_{i + 1}") for i in range(n))


def _landing_scorer(sols, stop, period):
    # Every `period` seconds: read the samples the vote cell has appended since last time (VOTE_DIR/<task>.jsonl),
    # mark each right or wrong, append it to timeline.jsonl with its minute, and print a running tally every five
    # minutes, so the live log answers "how many right so far, at what rate" without waiting for the end.
    out = os.path.join(os.environ.get("LT_WORK", "/kaggle/working"), "timeline.jsonl")
    seen, right_tasks, stats = {}, set(), {"samples": 0, "natural": 0, "natural_right": 0, "forced_right": 0,
                                           "tokens": 0}
    last_print = [0.0]

    def pass_once(final=False):
        t_min = round((time.time() - RUN_START_TS) / 60, 1)
        rows = []
        for f in sorted(VOTE_DIR.glob("*.jsonl")) if VOTE_DIR.exists() else []:
            t = f.stem
            if t not in sols:
                continue
            try:
                lines = [l for l in f.read_text().splitlines() if l.strip()]
            except Exception:
                continue
            for k in range(seen.get(t, 0), len(lines)):
                try:
                    r = json.loads(lines[k])
                except Exception:
                    break               # a line still being written: read it next time
                hit = bool(_sample_right(sols, t, r))
                rows.append({"t_min": t_min, "task": t, "sample": k + 1, "forced": bool(r.get("forced")),
                             "tokens": r.get("tokens"), "right": hit})
                stats["samples"] += 1
                stats["tokens"] += int(r.get("tokens") or 0)
                if r.get("forced"):
                    stats["forced_right"] += hit
                else:
                    stats["natural"] += 1
                    stats["natural_right"] += hit
                if hit:
                    right_tasks.add(t)
                seen[t] = k + 1
        if rows:
            with open(out, "a") as fh:
                for row in rows:
                    fh.write(json.dumps(row) + "\n")
        if rows or final or time.time() - last_print[0] >= 300:
            last_print[0] = time.time()
            hours = max(1e-6, (time.time() - RUN_START_TS) / 3600)
            snap = {"snapshot": True, "t_min": t_min, **stats, "tasks_right": len(right_tasks),
                    "tasks_right_per_hour": round(len(right_tasks) / hours, 2)}
            with open(out, "a") as fh:
                fh.write(json.dumps(snap) + "\n")
            print("[score] " + json.dumps(snap), flush=True)

    def loop():
        while not stop.wait(period):
            try:
                pass_once()
            except Exception as e:                # the scorer must never take the run down
                print("[score] tick failed:", repr(e)[:200], flush=True)

    threading.Thread(target=loop, daemon=True).start()
    return pass_once


def _evalbench(minutes):
    # Commit-run measuring stick: the real pipeline on the public evaluation set for `minutes`, then tokens/s by
    # five-minute window from /metrics and how the finished samples scored (all finished, natural only).
    global DEADLINE_MIN, STOP_NEW_SEC
    DEADLINE_MIN = (time.time() - RUN_START_TS) / 60 + minutes
    STOP_NEW_SEC = min(120, minutes * 20)
    ev = load_json(f"{ARC_DATA}/arc-agi_evaluation_challenges.json")
    sols = load_json(f"{ARC_DATA}/arc-agi_evaluation_solutions.json")
    install_natural_first(globals(), ev, VOTE_DIR)
    if globals().get("ADMIT_KV"):
        _install_admission(globals(), ADMIT_KV)
    if "proc" in globals():
        # The server watchdog, as in a submission run: a measurement of hours must survive a server crash.
        threading.Thread(target=_watchdog, daemon=True).start()
    trace, stop = [], threading.Event()
    score_pass = _landing_scorer(sols, stop, min(60, max(5, minutes * 10)))

    def sampler():
        while not stop.is_set():
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/metrics", timeout=5) as r:
                    txt = r.read().decode()
                vals = {}
                for line in txt.splitlines():
                    if line.startswith("#") or "per_pos" in line:
                        continue
                    name = line.split("{")[0].split(" ")[0]
                    if name.endswith(("generation_tokens_total", "num_requests_running", "num_requests_waiting",
                                      "prompt_tokens_total", "num_preemptions_total", "spec_decode_num_drafts_total",
                                      "spec_decode_num_accepted_tokens_total")) or "cache_usage_perc" in name:
                        vals[name] = vals.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
                trace.append((time.time() - RUN_START_TS, vals))
            except Exception:
                pass
            stop.wait(15)

    threading.Thread(target=sampler, daemon=True).start()
    ballot, sub = run_vote(challenges=ev, n_parallel=LANES, think_cap=THINK_CAP, effort="xhigh")
    stop.set()
    try:
        score_pass(final=True)
    except Exception as e:
        print("[score] final pass failed:", repr(e)[:200], flush=True)
    try:
        rows = _eb_windows(trace)
    except Exception as e:                    # never lose the samples' scores to a bug in the speed summary
        rows = [{"error": repr(e)[:300]}]
    fin = []
    for f in sorted(VOTE_DIR.glob("*.jsonl")):
        t = f.stem
        for line in open(f):
            r = json.loads(line)
            p = (r.get("payload") or {}).get(t) or {}
            n = len(sols[t])
            hit = (sols[t][0] in (p.get("attempt_1"), p.get("attempt_2"))) if n == 1 else \
                all(sols[t][i] == p.get(f"attempt_{i + 1}") for i in range(n))
            fin.append({"task": t, "forced": r.get("forced"), "tokens": r.get("tokens"), "right": bool(hit)})
    nat = [x for x in fin if not x["forced"]]
    res = {"minutes": minutes, "lanes": LANES, "think_cap": THINK_CAP, "admit_kv": globals().get("ADMIT_KV") or 0,
           "admission": dict(ADMIT_STATS), "windows": rows,
           "generated_tokens": sum(_GEN_USAGE), "finished_samples": len(fin), "natural": len(nat),
           "natural_right": sum(x["right"] for x in nat), "forced_right": sum(x["right"] for x in fin if x["forced"]),
           # The ballot's own answer per task (what a submission would carry), and the rate the 16-Oct plan reads.
           "tasks_right": sum(1 for t in ev if t in sols and (sols[t][0] in (sub[t][0]["attempt_1"], sub[t][0]["attempt_2"])
                                                                if len(sols[t]) == 1 else
                                                                all(sols[t][i] == sub[t][i]["attempt_1"] for i in range(len(sols[t]))))),
           "hours": round(minutes / 60, 2),
           "tasks_right_per_hour": None,
           "samples": fin}
    res["tasks_right_per_hour"] = round(res["tasks_right"] / max(1e-6, minutes / 60), 2)
    json.dump(res, open(os.path.join(os.environ.get("LT_WORK", "/kaggle/working"), "evalbench.json"), "w"), indent=1)
    print("EVALBENCH_RESULT " + json.dumps({k: v for k, v in res.items() if k != "samples"}), flush=True)
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--slug", default="markbarney/arc2-longthink")
    ap.add_argument("--weights", choices=sorted(WEIGHTS), default="fp8")
    ap.add_argument("--vllm", choices=["0.19", "0.31"], default="0.19")
    ap.add_argument("--wheelhouse031", default="markbarney/arc2-vllm031-wheelhouse")
    ap.add_argument("--kv", default="fp8")
    ap.add_argument("--lanes", type=int, default=16)
    ap.add_argument("--mtp", type=int, default=6)
    ap.add_argument("--think-cap", type=int, default=90000)
    ap.add_argument("--max-samples", type=int, default=3)
    ap.add_argument("--stop-new-min", type=int, default=45)
    ap.add_argument("--evalbench-min", type=int, default=0)
    ap.add_argument("--drafter", choices=["mtp", "dflash"], default="mtp",
                    help="dflash = z-lab DFlash2 (k=7), vLLM 0.31 only: +18-24%% tok/s in bench8/9, lossless")
    ap.add_argument("--dflash-weights", default="markbarney/arc2-dflash2-weights")
    ap.add_argument("--sharded-sampling", action="store_true",
                    help="vLLM 0.31's --enable-batch-sharded-sampling: an all-to-all of the logits in place of the "
                         "full-vocab all-gather (11 of ~155 ms a step at 16 lanes in bench8); bench10 measures it")
    ap.add_argument("--admit-kv", type=float, default=0.0,
                    help="Son's pass plan: up to --lanes tries, but a new one starts only while the KV pool is "
                         "below this fraction full (e.g. 0.85); 0 = fixed lanes")
    ap.add_argument("--local-argmax", action="store_true",
                    help="MTP drafts take vLLM 0.31's vocab-parallel local argmax (use_local_argmax_reduction) instead "
                         "of all-gathering 248k-wide logits on each of the k guesses; lossless for greedy drafting")
    ap.add_argument("--draft-vocab", default="",
                    help="JSON list of kept token ids (build_draft_vocab.py): the MTP draft head is trimmed to these "
                         "rows by draft_vocab_trim.py; lossless, since the target verifies with its full vocabulary")
    ap.add_argument("--kv-cache-gib", type=float, default=0.0,
                    help="vLLM 0.31 --kv-cache-memory-bytes per card in place of the utilisation rule (bench9's log: "
                         "8.61 GiB given, 9.53 'to fully utilize'); bench10's M setting checks 9.2")
    a = ap.parse_args()
    if a.kv != "fp8" and a.vllm == "0.19":
        raise SystemExit("vLLM 0.19 has no KV format smaller than fp8")
    if a.drafter == "dflash" and a.vllm != "0.31":
        raise SystemExit("DFlash2 needs vLLM 0.29 or later")
    if (a.local_argmax or a.draft_vocab) and (a.vllm != "0.31" or a.drafter != "mtp"):
        raise SystemExit("--local-argmax and --draft-vocab are built for the MTP drafter on vLLM 0.31")
    if a.draft_vocab and not a.local_argmax:
        raise SystemExit("--draft-vocab needs --local-argmax (otherwise every draft step scatters back to 248k logits)")
    if (a.sharded_sampling or a.kv_cache_gib) and a.vllm != "0.31":
        raise SystemExit("batch-sharded sampling and an explicit KV pool are set up for vLLM 0.31 only")

    nb = json.loads(BASE_NB.read_text())
    cells = copy.deepcopy(nb["cells"])
    src = lambda i: "".join(cells[i]["source"])  # noqa: E731
    setup, server, pipeline, vote, run = src(2), src(4), src(8), src(10), src(12)

    marker, model_src = WEIGHTS[a.weights]
    setup = sub(setup, 'MODEL_DIR = _find("config.json", "qwen3-8-27b-gptq-w4a16") or "/kaggle/input/models/josephayanda/'
                       'qwen3-8-27b-gptq-w4a16/pytorch/default/2"',
                f'MODEL_DIR = _find("config.json", "{marker}") or "/kaggle/input/models/{model_src.lower()}"', "model dir")
    if a.vllm == "0.31":
        i0 = setup.index("import os, sys, subprocess, glob")
        i1 = setup.index('print("\\n=== Install complete ===")') + len('print("\\n=== Install complete ===")')
        setup = setup[:i0] + INSTALL_031 + setup[i1:]
    server = sub(server, '"--kv-cache-dtype", "fp8",', f'"--kv-cache-dtype", {json.dumps(a.kv)},', "kv")
    server = sub(server, '"--max-num-seqs", "16",', f'"--max-num-seqs", "{a.lanes}",', "lanes")
    server = sub(server, "NUM_SPEC_TOKENS = 6", f"NUM_SPEC_TOKENS = {a.mtp}", "mtp")
    if a.vllm == "0.31":
        server = sub(server, '{"method": "mtp", "num_speculative_tokens": NUM_SPEC_TOKENS}',
                     '{"method": "mtp", "num_speculative_tokens": NUM_SPEC_TOKENS, "attention_backend": ATTN_BACKEND}',
                     "drafter backend")
        server = sub(server, '    "--max-model-len", "131072",',
                     '    "--max-model-len", "131072",\n    "--limit-mm-per-prompt", \'{"image": 0, "video": 0}\',',
                     "no image inputs")
        # bench4 v1 (12-Oct): 0.31's FlashInfer sampler JIT-compiles on first use and the link failed (-lcuda);
        # vLLM's own sampler needs no compile.
        server = sub(server, 'env["VLLM_FORCE_ATTN_BACKEND"] = ATTN_BACKEND',
                     'env["VLLM_FORCE_ATTN_BACKEND"] = ATTN_BACKEND\nenv["VLLM_USE_FLASHINFER_SAMPLER"] = "0"',
                     "sampler")
        # Prefix caching off, as in every 0.31 bench: a lane used about the same pool with it on (bench4 v2) or off
        # (bench5), and ARC prompts share little. Not measured: whether caching would spare the forced close at the
        # thinking cap from re-reading its ~90k context. 0.90 / 4096 leave room for the activation buffers vLLM's
        # memory profile misses (GPTQ and DFlash2 died of OOM at 0.96 / 8192 in bench6 and bench7 v1).
        server = sub(server, '    "--gpu-memory-utilization", "0.96",',
                     '    "--gpu-memory-utilization", "0.90",\n    "--max-num-batched-tokens", "4096",\n'
                     '    "--no-enable-prefix-caching",', "memory and prefix caching")
        if a.sharded_sampling:
            server = sub(server, '    "--no-enable-prefix-caching",',
                         '    "--no-enable-prefix-caching",\n    "--enable-batch-sharded-sampling",', "sharded sampling")
        if a.kv_cache_gib:
            server = sub(server, '    "--no-enable-prefix-caching",',
                         f'    "--no-enable-prefix-caching",\n    "--kv-cache-memory-bytes", "{int(a.kv_cache_gib * 2 ** 30)}",',
                         "explicit KV pool")
        if a.drafter == "dflash":
            server = sub(server, '{"method": "mtp", "num_speculative_tokens": NUM_SPEC_TOKENS, "attention_backend": ATTN_BACKEND}',
                         '{"method": "dflash", "model": DFLASH_DIR, "num_speculative_tokens": 7, '
                         '"attention_backend": ATTN_BACKEND}', "DFlash2 drafter")
            setup += ('\nDFLASH_DIR = _find("config.json", "dflash2")\nprint("DFlash2 drafter:", DFLASH_DIR)\n'
                      'if DFLASH_DIR is None:\n    raise SystemExit("the DFlash2 weights are not attached")\n')
        if a.local_argmax:
            server = sub(server, '{"method": "mtp", "num_speculative_tokens": NUM_SPEC_TOKENS, "attention_backend": ATTN_BACKEND}',
                         '{"method": "mtp", "num_speculative_tokens": NUM_SPEC_TOKENS, "attention_backend": ATTN_BACKEND, '
                         '"use_local_argmax_reduction": True}', "local argmax drafts")
        if a.draft_vocab:
            kept = sorted({int(x) for x in json.loads(Path(a.draft_vocab).read_text())})
            trim_src = (HERE / "draft_vocab_trim.py").read_text()
            setup += f"""
# Draft-head vocab trim (draft_vocab_trim.py, Dr. Opus 13-Oct): the MTP head keeps {len(kept)} of 248,320 output ids.
# Lossless: the target still verifies every drafted token with its full vocabulary.
import site as _site, json as _json
_SP = _site.getsitepackages()[0]
open(os.path.join(_SP, "draft_vocab_trim.py"), "w").write({trim_src!r})
open(os.path.join(_SP, "arc2_draft_trim.pth"), "w").write("import draft_vocab_trim; draft_vocab_trim.install()\\n")
DRAFT_VOCAB_FILE = "/tmp/arc2_draft_vocab.json"
_json.dump({kept!r}, open(DRAFT_VOCAB_FILE, "w"))
print("draft vocab trim installed:", {len(kept)}, "kept ids ->", _SP)
"""
            server = sub(server, 'env["VLLM_FORCE_ATTN_BACKEND"] = ATTN_BACKEND',
                         'env["VLLM_FORCE_ATTN_BACKEND"] = ATTN_BACKEND\nenv["ARC2_DRAFT_VOCAB"] = DRAFT_VOCAB_FILE',
                         "draft vocab env")
    pipeline = sub(pipeline, "N_PARALLEL    = 16", f"N_PARALLEL    = {a.lanes}", "pipeline lanes")
    nf = natural_first_cell(a.lanes, a.think_cap, a.max_samples, a.stop_new_min) + EVALBENCH
    new_run = f'''EVALBENCH_MIN = {a.evalbench_min}
ADMIT_KV = {a.admit_kv}
if RERUN:
    threading.Thread(target=_watchdog, daemon=True).start()
    _ev = load_json(CHALLENGES_FILE)
    install_natural_first(globals(), _ev, VOTE_DIR)
    if ADMIT_KV:
        _install_admission(globals(), ADMIT_KV)
    run_vote(challenges=_ev, n_parallel=LANES, think_cap=THINK_CAP, effort="xhigh")
    _probs = validate_kaggle(SUBMISSION_FILE, _ev)
    print("[final] submission format problems:", _probs[:5] if _probs else "none")
elif EVALBENCH_MIN:
    _evalbench(EVALBENCH_MIN)
else:
    commit_check_vote()
'''
    if run.strip() != ("if RERUN:\n    threading.Thread(target=_watchdog, daemon=True).start()\n    run_vote()\n"
                       "    _probs = validate_kaggle(SUBMISSION_FILE, load_json(CHALLENGES_FILE))\n"
                       "    print(\"[final] submission format problems:\", _probs[:5] if _probs else \"none\")\n"
                       "else:\n    commit_check_vote()").strip():
        raise SystemExit("the base notebook's run cell changed; review before rebuilding")
    for c, s in ((2, setup), (4, server), (8, pipeline), (12, new_run)):
        compile(s, f"cell{c}", "exec")
        cells[c]["source"] = s
    compile(nf, "natural_first", "exec")
    desc = (f"# ARC-2 long thinking: {a.name}\n\nQwen3.8-27B ({a.weights}), vLLM {a.vllm}, KV {a.kv}, {a.lanes} lanes, "
            f"{'DFlash2 k=7' if a.drafter == 'dflash' else f'MTP {a.mtp}'}{', batch-sharded sampling' if a.sharded_sampling else ''}{f', KV pool {a.kv_cache_gib} GiB a card' if a.kv_cache_gib else ''}{f', new tries only below {a.admit_kv:.0%} KV use' if a.admit_kv else ''}, thinking cap {a.think_cap}, up to {a.max_samples} samples a task with natural-first votes. "
            f"Built by arc2/kaggle_kernel_longthink/build_longthink.py from markbarney/arc2-qwen38-w4-vote."
            + (f" Commit runs measure the real pipeline for {a.evalbench_min} minutes." if a.evalbench_min else ""))
    cells = [md(desc)] + cells[:11] + [md("## Natural-first voting and the commit-run measuring stick"), code(nf)] + cells[11:]
    nb["cells"] = cells
    meta = json.loads(BASE_META.read_text())
    meta.pop("id_no", None)
    title = a.slug.split("/")[1]
    meta.update(id=a.slug, title=title, code_file=f"{title}.ipynb", is_private=True, enable_internet=False,
                machine_shape="NvidiaL4", model_sources=[model_src])
    if a.vllm == "0.31":
        meta["dataset_sources"] = []
        meta["kernel_sources"] = [a.wheelhouse031] + ([a.dflash_weights] if a.drafter == "dflash" else [])
    out = OUT / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{title}.ipynb").write_text(json.dumps(nb, indent=1))
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    (out / "build.json").write_text(json.dumps(vars(a), indent=2))
    print(f"built {out}")


if __name__ == "__main__":
    main()
