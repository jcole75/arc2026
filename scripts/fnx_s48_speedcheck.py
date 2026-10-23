"""Visible-run client for C27: the unchanged acceptance client, then a full-lane speed check on the same server.

1. Runs the acceptance client exactly as C26 built it (--acceptance, a JSON argv) and keeps its exit code.
2. If at least five minutes remain before --deadline-unix, runs the speed client (--speed: C26's hidden-mode argv on
   the public evaluation tasks, concurrency lanes + 1, no NVARC gate) with its deadlines set to end by then, and
   samples the server's /metrics every 10 s into <out>/metrics.jsonl.
3. Writes <out>/speed_summary.json: steady generation tok/s (from max(5 min, a quarter of the window) to the end), mean
   running lanes, max KV usage, preemptions, finished outputs and finish reasons, and, when --solutions is given,
   attempt-1 exact matches (scored on the box; the public solutions ship with the competition data).
Exits with the acceptance client's code: the speed check never decides the run. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

NAMES = {"vllm:generation_tokens_total": "gen", "vllm:num_requests_running": "running",
         "vllm:num_requests_waiting": "waiting", "vllm:kv_cache_usage_perc": "kv", "vllm:num_preemptions_total": "preempt"}


def sample(base: str) -> dict:
    """Sum of each metric over every engine's label set."""
    text = urllib.request.urlopen(base + "/metrics", timeout=10).read().decode()
    out = {v: 0.0 for v in NAMES.values()}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name in NAMES:
            try:
                out[NAMES[name]] += float(line.rsplit(" ", 1)[1])
            except ValueError:
                pass
    return out


def set_flag(argv: list, flag: str, value) -> None:
    if flag in argv:
        argv[argv.index(flag) + 1] = str(value)


def score(out: Path, solutions: Path | None) -> dict:
    recs = out / "records.jsonl"
    rows = [json.loads(l) for l in recs.read_text().splitlines() if l.strip()] if recs.exists() else []
    first = {}
    for r in rows:
        if r.get("attempt", 1) == 1 and not r.get("second_guess"):
            first[(r.get("task"), r.get("test_index"))] = r
    res = {"outputs_finished": len(first), "finish": {}}
    for r in first.values():
        res["finish"][r.get("finish")] = res["finish"].get(r.get("finish"), 0) + 1
    if solutions:
        sol = json.loads(solutions.read_text())
        res["solved"] = sum(1 for (t, i), r in first.items() if t in sol and r.get("grid") is not None
                            and r.get("grid") == sol[t][i])
    res["completion_tokens"] = sum((r.get("usage") or {}).get("completion_tokens") or 0 for r in rows)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--acceptance", required=True)
    ap.add_argument("--speed", required=True)
    ap.add_argument("--deadline-unix", type=float, required=True)
    ap.add_argument("--minutes", type=float, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--solutions", type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rc = subprocess.run(json.loads(a.acceptance)).returncode
    summary = {"acceptance_rc": rc}
    start = time.time()
    end = min(a.deadline_unix, start + a.minutes * 60)
    if end - start < 300:
        summary["skipped"] = f"{round(end - start)} s left before the visible deadline"
    else:
        speed = json.loads(a.speed)
        left = int(end - start)
        set_flag(speed, "--deadline-seconds", max(60, left - 60))
        set_flag(speed, "--hard-deadline-seconds", left)
        stop = threading.Event()
        samples = []

        def sampler():
            with open(a.out / "metrics.jsonl", "a") as fh:
                while not stop.is_set():
                    try:
                        s = {"t": time.time(), **sample(a.base_url)}
                        samples.append(s)
                        fh.write(json.dumps(s) + "\n")
                        fh.flush()
                    except Exception as exc:  # noqa: BLE001
                        fh.write(json.dumps({"t": time.time(), "error": repr(exc)[:200]}) + "\n")
                    stop.wait(10)

        th = threading.Thread(target=sampler, daemon=True)
        th.start()
        with open(a.out / "speed_client.log", "a") as fh:
            try:
                summary["speed_rc"] = subprocess.run(speed, stdout=fh, stderr=subprocess.STDOUT,
                                                     timeout=left + 60).returncode  # v4: in-flight 64k requests outlived the hard deadline
            except subprocess.TimeoutExpired:
                summary["speed_rc"] = "timeout"
        stop.set()
        th.join(timeout=15)
        dur = time.time() - start
        t0 = start + max(300, dur / 4)
        win = [s for s in samples if s["t"] >= t0]
        if len(win) >= 2:
            summary.update(window_s=round(win[-1]["t"] - win[0]["t"]),
                           steady_gen_tok_s=round((win[-1]["gen"] - win[0]["gen"]) / max(1, win[-1]["t"] - win[0]["t"]), 1),
                           running_mean=round(sum(s["running"] for s in win) / len(win), 2),
                           waiting_mean=round(sum(s["waiting"] for s in win) / len(win), 2),
                           kv_usage_max=round(max(s["kv"] for s in win), 3),
                           preemptions=win[-1]["preempt"] - win[0]["preempt"])
        summary.update(speed_seconds=round(dur), **score(a.out, a.solutions))
    (a.out / "speed_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("speed check:", json.dumps(summary), flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
