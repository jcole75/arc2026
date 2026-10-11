#!/usr/bin/env python3
"""Read-only live generation accounting; append CPU snapshots and exit on its terminal guard."""
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.opsd.common import now, read_json
from scripts.direct_arm import parse_grid
from scripts.opsd.hinted_dataset import lengths

ROOT = Path("/home/ubuntu/runs/opsd_c1c_hinted147_20261011")
DIRECT = ROOT / "generation/run/direct"


def sample():
    rows = []
    path = DIRECT / "records.jsonl"
    if path.exists():
        rows = [json.loads(line) for line in path.read_text().splitlines(keepends=True) if line.endswith("\n") and line.strip()]
    solutions = read_json("/home/ubuntu/runs/opsd_c1b_teacher147_20261011/data/panel/host/solutions.json")
    submission = read_json(DIRECT / "submission.json") if (DIRECT / "submission.json").exists() else {}
    correct = [r for r in rows if r.get("finish") == "stop" and r.get("parsed") is True
               and (r.get("usage") or {}).get("completion_tokens", 65536) < 65536
               and submission.get(r["task"], [{}] * (r["test_index"] + 1))[r["test_index"]].get("attempt_" + str(r["attempt"])) == solutions[r["task"]][r["test_index"]]]
    metrics = {}
    try:
        with urllib.request.urlopen("http://127.0.0.1:18083/metrics", timeout=5) as response:
            text = response.read().decode()
        for line in text.splitlines():
            if line.startswith(("vllm:generation_tokens_total", "vllm:prompt_tokens_total", "vllm:num_requests_running")):
                name, value = line.rsplit(" ", 1)
                key = name.split("{")[0]
                metrics[key] = metrics.get(key, 0) + float(value)
    except OSError:
        pass
    value = {"created_ct": now(), "records": len(rows), "errors": sum(bool(r.get("error")) for r in rows),
             "finish_length": sum(r.get("finish") == "length" for r in rows),
             "completed_tokens": sum((r.get("usage") or {}).get("completion_tokens", 0) for r in rows),
             "host_exact_uncapped_rows": len(correct), "host_exact_tasks": len({r["task"] for r in correct}),
             "kept_completion_lengths": lengths([r["usage"]["completion_tokens"] for r in correct]),
             "server_metrics": metrics, "terminal_guard": (ROOT / "generation/guard.json").exists()}
    with (ROOT / "generation_progress.jsonl").open("a") as out:
        out.write(json.dumps(value) + "\n")
    print(json.dumps(value), flush=True)
    return value


if __name__ == "__main__":
    while not sample()["terminal_guard"]:
        time.sleep(30)
