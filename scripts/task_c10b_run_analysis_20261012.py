#!/usr/bin/env python3
"""Analyze closed C10b timing receipts using counters and terminal metadata only.

No answer fields, solutions, or scores are used. A zero-acceptance span requires
positive draft-token traffic; inactive intervals are not counted as failures.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path


COUNTERS = ("vllm:generation_tokens_total", "vllm:spec_decode_num_drafts_total",
            "vllm:spec_decode_num_draft_tokens_total", "vllm:spec_decode_num_accepted_tokens_total",
            "vllm:num_preemptions_total")


def analyze(metrics, summary, records):
    rows = [json.loads(line) for line in metrics.read_text().splitlines()]
    valid = [r for r in rows if "counters_and_counts" in r]
    result = {"metrics_samples": len(valid), "metrics_error_samples": len(rows) - len(valid),
              "timed_summary": summary}
    start, end = summary["window_start_seconds"], summary["window_end_seconds"]
    selected = [r for r in valid if start - 1e-6 <= r["elapsed_seconds"] <= end + 1e-6]
    if len(selected) < 2:
        raise ValueError("timed summary does not select two closed metric samples")
    decreases = []
    zero, active, spans = 0, 0, []
    current = None
    for a, b in zip(selected, selected[1:]):
        duration = b["unix"] - a["unix"]
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("metric timestamps are not strictly increasing")
        ca, cb = a["counters_and_counts"], b["counters_and_counts"]
        for key in COUNTERS:
            if cb.get(key, 0) < ca.get(key, 0):
                decreases.append({"counter": key, "elapsed_seconds": b["elapsed_seconds"]})
        drafts = cb.get(COUNTERS[2], 0) - ca.get(COUNTERS[2], 0)
        accepted = cb.get(COUNTERS[3], 0) - ca.get(COUNTERS[3], 0)
        if drafts > 0:
            active += 1
        if drafts > 0 and accepted == 0:
            zero += 1
            if current is None:
                current = {"start_seconds": a["elapsed_seconds"], "draft_tokens": 0}
            current.update(end_seconds=b["elapsed_seconds"], draft_tokens=current["draft_tokens"] + drafts)
        elif current is not None:
            spans.append(current)
            current = None
    if current is not None:
        spans.append(current)
    for span in spans:
        span["seconds"] = span["end_seconds"] - span["start_seconds"]
    result.update(counter_decreases=decreases, active_draft_intervals=active,
                  zero_acceptance_intervals=zero, zero_acceptance_spans=spans)
    windows = []
    for lower, upper in ((0, 900), (900, 1800), (1800, 2700)):
        selected_window = [r for r in valid if lower <= r["elapsed_seconds"] < upper]
        if len(selected_window) < 2:
            continue
        a, b = selected_window[0], selected_window[-1]
        duration = b["unix"] - a["unix"]
        tokens = b["counters_and_counts"][COUNTERS[0]] - a["counters_and_counts"][COUNTERS[0]]
        windows.append({"nominal_minutes": [lower / 60, upper / 60],
                        "sample_seconds": [a["elapsed_seconds"], b["elapsed_seconds"]],
                        "seconds": duration, "generated_tokens": tokens, "tok_s": tokens / duration})
    result["quarter_hour_windows"] = windows
    terminal = [json.loads(line) for line in records.read_text().splitlines()] if records.exists() else []
    contexts, caps, finishes = [], [], Counter()
    for record in terminal:
        finishes[str(record.get("finish"))] += 1
        caps.append(record["max_tokens"])
        usage = record.get("usage") or {}
        if "prompt_tokens" in usage and "completion_tokens" in usage:
            contexts.append(usage["prompt_tokens"] + usage["completion_tokens"])
    contexts.sort()
    result["terminal_metadata"] = {"records": len(terminal), "finishes": dict(finishes),
        "request_caps": sorted(set(caps)), "completed_total_contexts": {
            "count": len(contexts), "min": min(contexts) if contexts else None,
            "median": (contexts[(len(contexts)-1)//2] + contexts[len(contexts)//2]) / 2 if contexts else None,
            "max": max(contexts) if contexts else None}}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.metrics, json.loads(args.summary.read_text()), args.records)
    result["input_sha256"] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in (args.metrics, args.summary, args.records) if p.exists()}
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: result[key] for key in ("metrics_samples", "metrics_error_samples",
          "active_draft_intervals", "zero_acceptance_intervals", "zero_acceptance_spans",
          "counter_decreases", "quarter_hour_windows", "terminal_metadata")}, indent=2))


if __name__ == "__main__":
    main()
