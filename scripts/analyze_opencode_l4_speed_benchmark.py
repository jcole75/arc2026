#!/usr/bin/env python3
"""Summarize complete L4 serving waves and cache/speculation telemetry."""

import argparse
import json
from pathlib import Path
import re

EXPECTED_ARMS = ("tp4_mtp2_b8192", "tp4_no_mtp_b8192",
                 "tp4_mtp2_b16384", "tp2x2_mtp2_b8192")


def metric_totals(path):
    values = {}
    for line in path.read_text().splitlines():
        match = re.match(r'([^\s{]+)(?:\{.*\})?\s+([-+0-9.eE]+)(?:\s+\d+)?$', line)
        if match:
            name, value = match.groups()
            values[name] = values.get(name, 0.0) + float(value)
    return values


def metric_delta(root, key):
    before = {}
    after = {}
    for suffix, destination in (("before", before), ("after", after)):
        for path in root.glob(f"{key}_{suffix}_*.prom"):
            for name, value in metric_totals(path).items():
                destination[name] = destination.get(name, 0.0) + value
    wanted = ("prefix_cache_hits_total", "prefix_cache_queries_total", "num_preemptions_total", "spec_decode_num_accepted_tokens_total", "spec_decode_num_draft_tokens_total")
    return {name: after[name] - value for name, value in before.items() if name in after and name.endswith(wanted)}


def summarize(results, root):
    baseline = {}
    rows = []
    for arm in results:
        name = arm["arm"]["name"]
        for case in arm.get("cases", []):
            for repeat, wave in enumerate(case["rounds"]):
                key = (case["prompt_tokens"], case["concurrency"], repeat)
                complete = wave["complete_requests"] == wave["requested"] == case["concurrency"]
                record = {"arm": name, "prompt_tokens": key[0], "concurrency": key[1],
                          "cache_round": wave["cache_round"], "complete": complete,
                          "cache_reset_verified": bool(case.get("cache_reset_receipts")) and all(
                              item.get("success") is True for item in case.get("cache_reset_receipts", [])),
                          "wall_seconds": wave["wall_seconds"], "median_ttft_seconds": wave["median_ttft_seconds"],
                          "tokens_per_second": wave["completion_tokens_per_second"] if complete else None,
                          "startup_seconds": arm.get("startup_seconds")}
                hashes = [r.get("response_sha256") for r in wave["requests"]]
                if name == "tp4_mtp2_b8192" and complete:
                    baseline[key] = (record["tokens_per_second"], hashes)
                if complete and key in baseline:
                    rate, control_hashes = baseline[key]
                    record["speed_ratio_vs_baseline"] = record["tokens_per_second"] / rate
                    record["matching_response_fraction"] = sum(a == b for a, b in zip(hashes, control_hashes)) / len(control_hashes)
                record["metric_deltas"] = metric_delta(root, f"{name}_p{key[0]}_c{key[1]}_r{repeat}")
                rows.append(record)
    return {"scope": "Fixed synthetic serving traffic; no ARC quality claim or automatic promotion",
            "cold_cache_status": ("verified" if rows and all(row["cache_reset_verified"] for row in rows)
                                  else "Unverified: at least one case lacks prefix-reset success receipts"),
            "missing_arms": [name for name in EXPECTED_ARMS
                             if name not in {arm["arm"]["name"] for arm in results}],
            "rows": rows,
            "arms": [{k: arm.get(k) for k in ("arm", "status", "startup_seconds", "error")} for arm in results]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    path = next(args.root.rglob("BENCHMARK_RESULTS.json"))
    result = summarize(json.loads(path.read_text()), path.parent)
    target = args.root / "SPEED_SUMMARY.json"
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
