#!/usr/bin/env python3
"""Small, read-only progress receipt for C10b's serial serving comparisons."""
import json
from pathlib import Path
import time

ROOT = Path("/root/task_c10")


def main():
    waiters = {}
    for process in Path("/proc").iterdir():
        if not process.name.isdigit():
            continue
        try:
            argv = [a.decode() for a in (process / "cmdline").read_bytes().split(bytes([0])) if a]
            if str(ROOT / "task_c10b_sequence_20261012.py") in argv:
                name = Path(argv[argv.index("--config") + 1]).stem
                waiters[name] = {"waiter_pid": int(process.name), "after": argv[argv.index("--after") + 1]}
        except (OSError, UnicodeError, ValueError, IndexError):
            pass  # process may exit during this read-only inventory
    results = []
    for name in ("a_tp4_n24_fp8", "c_tp4_n16_bf16", "c_true_bf16_tp4_n16", "best_tp4_n24_fp8_flashinfer",
                 "c_bf16_scale_fix_tp4_n16",
                 "flashinfer_mtp1_followup"):
        directory = ROOT / "runs" / name
        if not (directory / "status.json").exists():
            results.append({"name": name, "phase": "queued" if name in waiters else "not_launched",
                            **waiters.get(name, {})})
            continue
        status = json.loads((directory / "status.json").read_text())
        row = {"name": name, "phase": status["status"]}
        if "ready_unix" in status:
            row["elapsed_minutes"] = (status.get("finished_unix", time.time()) - status["ready_unix"]) / 60
        summary_path = directory / "summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text())
            row["timed_tok_s"] = summary.get("generated_tok_s")
            row["timed_preemptions"] = summary.get("counter_deltas", {}).get("vllm:num_preemptions_total")
            if row["phase"] == "running":
                row["phase"] = "separate_profile"
        metrics = directory / "metrics.jsonl"
        if metrics.exists():
            samples = []
            for line in metrics.read_text().splitlines():
                try:
                    sample = json.loads(line)
                    if "counters_and_counts" in sample:
                        samples.append(sample)
                except json.JSONDecodeError:
                    pass  # an in-progress last write is not terminal evidence
            if len(samples) > 1:
                last = samples[-1]
                first = next((s for s in reversed(samples) if last["unix"] - s["unix"] >= 60), samples[0])
                a, b = first["counters_and_counts"], last["counters_and_counts"]
                row.update(recent_tok_s=(b["vllm:generation_tokens_total"] - a["vllm:generation_tokens_total"])
                           / (last["unix"] - first["unix"]),
                           running=b.get("vllm:num_requests_running"), waiting=b.get("vllm:num_requests_waiting"),
                           preemptions=b.get("vllm:num_preemptions_total"), kv=last["kv_per_engine"])
        for path in directory.glob("probes/*/profile.json"):
            profile = json.loads(path.read_text())
            row["profile"] = {"requested_seconds": profile["requested_seconds"],
                              "started_unix": profile["started_unix"],
                              "finished_unix": profile.get("finished_unix")}
        native = ROOT / "profiles" / name / "native_timing_rank0.json"
        if native.exists():
            data = json.loads(native.read_text())
            row["native_drafter_samples"] = len(data.get("samples", []))
        if status.get("error"):
            row["error"] = status["error"]
        results.append(row)
    print(json.dumps({"unix": time.time(), "runs": results}, sort_keys=True))


if __name__ == "__main__":
    main()
