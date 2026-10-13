#!/usr/bin/env python3
"""Bounded synthetic depth probes on eval prompts; no solutions or host scoring.

Each stream has a unique prefix, a frozen input-token depth, and a forced output
length. Report both end-to-end and the common all-streams decode window; profiler
windows are explicitly marked and must not be compared as ordinary throughput.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import urllib.request

import task_c10_remote_20261012 as c10


def request(body, directory, index, progress):
    start = time.time()
    result = {"stream": index, "started_unix": start, "input_depth": len(body["prompt"])}
    req = urllib.request.Request(f"http://127.0.0.1:{c10.PORT}/v1/completions",
            data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=900) as response:
            for raw in response:
                if not raw.startswith(b"data: ") or raw.strip() == b"data: [DONE]":
                    continue
                row = json.loads(raw[6:])
                choices = row.get("choices") or []
                if any(x.get("text") for x in choices) and "first_token_unix" not in result:
                    result["first_token_unix"] = time.time()
                    progress[index] = result["first_token_unix"]
                if row.get("usage"):
                    result["usage"] = row["usage"]
                for choice in choices:
                    if choice.get("finish_reason"):
                        result["finish_reason"] = choice["finish_reason"]
        result["finished_unix"] = time.time()
        if result.get("usage", {}).get("completion_tokens") != body["max_tokens"]:
            raise RuntimeError("forced output length was not completed")
        result["status"] = "complete"
    except Exception as error:
        result.update(status="error", error=f"{type(error).__name__}: {error}", finished_unix=time.time())
    c10.save(directory / f"stream{index}.json", result)
    return result


def run_suite(specs, parent):
    from transformers import AutoTokenizer
    from direct_arm import build_prompt
    tokenizer = AutoTokenizer.from_pretrained(c10.ROOT / "model", local_files_only=True, token=False)
    challenges = json.loads((c10.ROOT / "challenges.json").read_text())
    template = (c10.ROOT / "arcprize_system_prompt.txt").read_text()
    tasks = sorted(challenges, key=lambda x: (len(json.dumps(challenges[x])), x))
    pad = tokenizer.encode(" Archived reasoning record: input pattern 1 2 3 4 5 6 7 8 9.\n", add_special_tokens=False)
    # A post-benchmark probe must not overlap requests whose client just exited.
    idle_by = time.time() + 30
    while True:
        metrics = c10.parse_metrics(c10.http("/metrics").decode())["counters_and_counts"]
        if metrics.get("vllm:num_requests_running", 0) == 0 and metrics.get("vllm:num_requests_waiting", 0) == 0:
            break
        if time.time() >= idle_by:
            raise RuntimeError("server still has requests from the preceding workload")
        time.sleep(1)
    summaries = []
    for spec in specs:
        directory = parent / "probes" / spec["name"]
        directory.mkdir(parents=True, exist_ok=False)
        n, output = spec["streams"], spec.get("output_tokens", 2048)
        bodies = []
        for i in range(n):
            text = build_prompt(template, challenges[tasks[i % len(tasks)]], 0)
            tail = tokenizer.apply_chat_template([{"role": "user", "content": text}],
                        tokenize=True, add_generation_prompt=True, reasoning_effort="xhigh")
            if hasattr(tail, "input_ids"):
                tail = tail.input_ids
            elif isinstance(tail, dict):
                tail = tail["input_ids"]
            tail = list(tail)
            prefix = tokenizer.encode(f"Probe stream {i} archived history:\n", add_special_tokens=False)
            depth = max(spec["depth"], len(prefix) + len(tail))
            padding = depth - len(prefix) - len(tail)
            ids = prefix + (pad * (padding // len(pad) + 1))[:padding] + tail
            bodies.append({"model": c10.MODEL, "prompt": ids, "max_tokens": output,
                           "temperature": 0.6, "top_p": 0.95, "seed": 0, "ignore_eos": True,
                           "stream": True, "stream_options": {"include_usage": True}})
        c10.save(directory / "inputs.json", {"spec": spec, "prompt_sha256": [hashlib.sha256(json.dumps(b["prompt"]).encode()).hexdigest() for b in bodies],
                "depths": [len(b["prompt"]) for b in bodies], "task_ids": tasks[:n],
                "filler": "synthetic archived reasoning records; not natural generated history"})
        progress, samples, profile = {}, [], None
        started = time.time()
        with ThreadPoolExecutor(max_workers=n) as pool:
            futures = [pool.submit(request, body, directory, i, progress) for i, body in enumerate(bodies)]
            next_sample = 0
            while not all(f.done() for f in futures):
                now = time.time()
                if now >= next_sample:
                    raw = c10.http("/metrics").decode()
                    (directory / f"metrics_{int(now*1000)}.prom").write_text(raw)
                    row = {"unix": now, **c10.parse_metrics(raw)}
                    samples.append(row)
                    with (directory / "metrics.jsonl").open("a") as log:
                        log.write(json.dumps(row) + "\n")
                    next_sample = now + 5
                if spec.get("profile_seconds") and len(progress) == n and profile is None:
                    profile = {"started_unix": time.time(), "requested_seconds": spec["profile_seconds"],
                               "all_streams_decoding": True, "first_tokens": progress.copy()}
                    profile["start_response"] = c10.http("/start_profile", "POST", timeout=180).decode()
                    c10.save(directory / "profile.json", profile)
                if profile and "finished_unix" not in profile and time.time() >= profile["started_unix"] + spec["profile_seconds"]:
                    profile["stop_response"] = c10.http("/stop_profile", "POST", timeout=900).decode()
                    profile["finished_unix"] = time.time()
                    c10.save(directory / "profile.json", profile)
                if time.time() - started > spec.get("timeout_seconds", 900):
                    raise TimeoutError("bounded depth probe exceeded its deadline")
                time.sleep(0.25)
            results = [f.result() for f in futures]
        if profile and "finished_unix" not in profile:
            profile["stop_response"] = c10.http("/stop_profile", "POST", timeout=900).decode()
            profile["finished_unix"] = time.time()
            c10.save(directory / "profile.json", profile)
        common_start = max((r.get("first_token_unix", float("inf")) for r in results))
        common_end = min(r["finished_unix"] for r in results)
        common = [s for s in samples if common_start <= s["unix"] <= common_end]
        tokens = sum(r.get("usage", {}).get("completion_tokens", 0) for r in results)
        summary = {"spec": spec, "status": "complete" if all(r["status"] == "complete" for r in results) else "error",
                   "started_unix": started, "finished_unix": time.time(), "tokens": tokens,
                   "e2e_tok_s": tokens / (max(r["finished_unix"] for r in results) - started),
                   "common_decode": c10.summarize(common, started, common_end), "profiled": profile is not None,
                   "streams": results}
        c10.save(directory / "summary.json", summary)
        summaries.append(summary)
        print("C10B_PROBE " + json.dumps(summary), flush=True)
        if summary["status"] != "complete":
            raise RuntimeError("depth probe failed; stop rather than advance the suite")
    c10.save(parent / "probe_summaries.json", summaries)
    return summaries
