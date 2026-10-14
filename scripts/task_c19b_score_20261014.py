#!/usr/bin/env python3
"""Host-only C19b counter, fit and capped dev40 analysis. Never upload labels."""
import argparse
import json
from pathlib import Path
import statistics

from task_c10_remote_20261012 import parse_metrics
import task_c14_score_20261013 as old


def rows(path):
    return old.read_rows(path)


def counters(directory):
    samples = [dict(**row, **parse_metrics(row["metrics"]))
               for row in rows(directory / "metrics.jsonl") if "metrics" in row]
    samples = [row for row in samples if "vllm:generation_tokens_total" in row["counters_and_counts"]]
    result = dict(samples=len(samples), status="unmeasured")
    if len(samples) < 2:
        return result
    first, last = samples[0], samples[-1]
    seconds = last["unix"] - first["unix"]
    counter = lambda row, key: row["counters_and_counts"].get(key, 0)
    keys = old.COUNTERS
    resets = [dict(unix=b["unix"], key=key) for a, b in zip(samples, samples[1:])
              for key in keys if counter(b, key) < counter(a, key)]
    delta = {key: counter(last, key) - counter(first, key) for key in keys}
    generated = delta[keys[0]]
    draft, accepted = delta[keys[2]], delta[keys[3]]
    kv = [value["value"] for row in samples for values in row["kv_per_engine"].values() for value in values]
    result.update(status="counter_reset" if resets else "measured", seconds=seconds,
        generated_tokens=generated, aggregate_tok_s=generated / seconds if seconds > 0 and not resets else None,
        preemptions=delta[keys[1]], draft_tokens=draft, accepted_tokens=accepted,
        acceptance=accepted / draft if draft > 0 else None, counter_resets=resets,
        running_mean=statistics.mean(counter(row, "vllm:num_requests_running") for row in samples),
        waiting_mean=statistics.mean(counter(row, "vllm:num_requests_waiting") for row in samples),
        kv_mean_fraction=statistics.mean(kv) if kv else None, kv_max_fraction=max(kv) if kv else None)
    result["five_minute_windows"] = []
    for lo in range(0, int(seconds), 300):
        a = min(samples, key=lambda row: abs(row["unix"] - first["unix"] - lo))
        b = min(samples, key=lambda row: abs(row["unix"] - first["unix"] - min(lo+300, seconds)))
        duration = b["unix"] - a["unix"]
        if duration > 0:
            result["five_minute_windows"].append(dict(start_seconds=a["unix"]-first["unix"],
                end_seconds=b["unix"]-first["unix"], generated_tok_s=(counter(b, keys[0])-counter(a, keys[0]))/duration))
    return result


def fit(directory):
    gpu = {}
    samples = rows(directory / "metrics.jsonl")
    for row in samples:
        for line in row.get("gpu_csv", "").splitlines():
            fields = [word.strip() for word in line.split(",")]
            if len(fields) < 4: continue
            try:
                index, used, total = int(fields[0]), float(fields[2]), float(fields[3])
            except ValueError:
                continue
            gpu[index] = dict(peak_used_mib=max(used, gpu.get(index, {}).get("peak_used_mib", 0)), total_mib=total)
    memories = rows(directory / "host_memory.jsonl")
    anon = [int(line.split()[1]) for row in memories for line in row.get("memory.stat", "").splitlines()
            if line.startswith("anon ")]
    current = [int(row["cgroup_memory_current"]) for row in samples if row.get("cgroup_memory_current", "").isdigit()]
    return dict(gpu=gpu, sampled_host_current_peak_bytes=max(current) if current else None,
                sampled_host_anon_peak_bytes=max(anon) if anon else None,
                note="cgroup total includes reclaimable checkpoint page cache; anonymous memory is reported separately")


def analyze(root):
    targets = json.loads((root / "inputs/dev40_targets_20261013.json").read_text())
    solutions = json.loads((old.BASE / "data/arc-agi-2_evaluation_solutions.json").read_text())
    references = json.loads((root / "evidence/frozen_reference_scores.json").read_text())["references"]
    result = dict(runs={}, references={key: {k: v for k, v in ref.items() if k != "outcomes"}
                                      for key, ref in references.items()})
    for directory in sorted((root / "evidence/remote/runs").glob("*")):
        if not directory.is_dir(): continue
        run = dict(fit=fit(directory), windows={})
        for name in ("server_command", "ready", "smoke", "failure", "teardown", "sweep_complete"):
            path = directory / (name + ".json")
            if path.exists(): run[name] = json.loads(path.read_text())
        for window in sorted(directory.glob("c*")):
            if window.is_dir(): run["windows"][window.name] = counters(window)
        work = directory / "workload"
        records = rows(work / "records.jsonl")
        if records and "dev40" in directory.name:
            submission = json.loads((work / "submission.json").read_text()) if (work / "submission.json").exists() else {}
            outcomes, _ = old.outcome(records, submission, solutions)
            outcomes = [row for row in outcomes if [row["task"], row["test_index"]] in targets]
            completed = [row for row in outcomes if row["first_record"]]
            lengths = [row["first_completion_tokens"] for row in completed if row["first_completion_tokens"] is not None]
            run["dev40"] = dict(outputs=len(outcomes), completed=len(completed),
                full_panel_exact=sum(row["top1"] for row in outcomes),
                completed_exact=sum(row["top1"] for row in completed),
                completion_tokens=sum(row["first_completion_tokens"] or 0 for row in completed),
                median_completion_tokens=statistics.median(lengths) if lengths else None,
                paired={key: dict(full=old.paired(outcomes, ref["outcomes"]),
                                 covered=old.paired(outcomes, ref["outcomes"], covered=True))
                        for key, ref in references.items()}, outcomes=outcomes)
        result["runs"][directory.name] = run
    old.save(root / "scores/summary.json", result)
    print(json.dumps({"runs":list(result["runs"]), "summary":str(root / "scores/summary.json")}))
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    analyze(parser.parse_args().root)
