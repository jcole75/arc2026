#!/usr/bin/env python3
"""Publish a small live dashboard for the queued Qwen3.8 OPSD dev8 screen."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time
from typing import Any


def _ssh(host: str, command: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, command],
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )


def _remote_json(host: str, path: str) -> dict[str, Any] | None:
    result = _ssh(host, f"cat -- {path}")
    if result.returncode != 0:
        return None
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def _remote_exists(host: str, path: str) -> bool:
    return _ssh(host, f"test -e {path}").returncode == 0


def _summary(
    row: dict[str, Any] | None,
    *,
    cumulative_training_seconds: float = 0.0,
) -> dict[str, Any] | None:
    if not row:
        return None
    summary = {
        key: row.get(key)
        for key in (
            "tasks",
            "exact_tasks",
            "rows",
            "exact_rows",
            "parse_rows",
            "elapsed_seconds",
            "generated_tokens",
            "capped_rows",
        )
    }
    eval_seconds = float(summary.get("elapsed_seconds") or 0.0)
    selection_seconds = cumulative_training_seconds + eval_seconds
    summary["cumulative_training_seconds"] = cumulative_training_seconds
    summary["selection_wall_seconds"] = selection_seconds
    summary["exact_tasks_per_hour"] = (
        float(summary.get("exact_tasks") or 0) * 3600.0 / selection_seconds
        if selection_seconds > 0
        else 0.0
    )
    return summary


def snapshot(host: str, root: str) -> dict[str, Any]:
    protocol = _remote_json(host, f"{root}/protocol.json")
    progress = _remote_json(host, f"{root}/progress.json")
    run = _remote_json(host, f"{root}/run.json")
    evaluations = (run or progress or {}).get("evaluations") or {}
    if not isinstance(evaluations, dict):
        evaluations = {}
    base = _remote_json(host, f"{root}/base_dev8.json")
    if base is not None and "0" not in evaluations:
        evaluations = {"0": base, **evaluations}
    failed = _remote_exists(host, f"{root}/FAILED")
    audit_complete = _remote_exists(host, f"{root}/AUDIT_COMPLETE")
    started = _remote_exists(host, f"{root}/STARTED")
    queued = _remote_exists(host, f"{root}/QUEUED")
    if failed:
        state = "failed"
    elif audit_complete:
        state = "audited"
    elif run and run.get("status") == "complete":
        state = "complete"
    elif started:
        state = "running"
    elif queued:
        state = "queued"
    else:
        state = "waiting for Kaggle submission"
    gpu = _ssh(
        host,
        "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total "
        "--format=csv,noheader,nounits",
    )
    trace = (run or progress or {}).get("trace") or []
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "host": host,
        "remote_root": root,
        "state": state,
        "protocol": protocol,
        "updates": (progress or {}).get("updates", 0),
        "evaluations": {
            str(step): _summary(
                value if isinstance(value, dict) else None,
                cumulative_training_seconds=sum(
                    float(item.get("seconds", 0.0))
                    for item in trace
                    if int(item.get("update", 0)) <= int(step)
                ),
            )
            for step, value in sorted(evaluations.items(), key=lambda pair: int(pair[0]))
        },
        "trace": trace,
        "gpu": gpu.stdout.strip() if gpu.returncode == 0 else None,
        "audit_complete": audit_complete,
        "failed": failed,
    }


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as handle:
        handle.write(text)
        temporary = Path(handle.name)
    temporary.replace(path)


def render(data: dict[str, Any]) -> str:
    rows = []
    for step, result in data["evaluations"].items():
        if result is None:
            continue
        rows.append(
            "<tr>"
            f"<td>{html.escape(step)}</td>"
            f"<td>{result.get('exact_tasks')} / {result.get('tasks')}</td>"
            f"<td>{result.get('exact_rows')} / {result.get('rows')}</td>"
            f"<td>{result.get('parse_rows')} / {result.get('rows')}</td>"
            f"<td>{float(result.get('elapsed_seconds') or 0) / 60:.1f}</td>"
            f"<td>{float(result.get('cumulative_training_seconds') or 0) / 60:.1f}</td>"
            f"<td>{float(result.get('exact_tasks_per_hour') or 0):.2f}</td>"
            f"<td>{result.get('capped_rows')}</td>"
            "</tr>"
        )
    body = "".join(rows) or '<tr><td colspan="8">No evaluation checkpoint yet</td></tr>'
    protocol = data.get("protocol") or {}
    args = protocol.get("args") or {}
    rollout_cap = args.get("rollout_max_new_tokens")
    if rollout_cap is None:
        cap_match = re.search(r"(?:^|[_-])cap(\d+)(?:[_-]|$)", str(data.get("remote_root") or ""))
        if cap_match:
            rollout_cap = int(cap_match.group(1))
    checkpoints = args.get("checkpoints") or protocol.get("checkpoints") or []
    cap_suffix = (
        f" · rollout cap {html.escape(str(rollout_cap))}"
        if rollout_cap is not None
        else ""
    )
    checkpoint_text = ", ".join(str(step) for step in checkpoints) or "not reported"
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><meta http-equiv="refresh" content="15">
<title>Qwen3.8 OPSD dev8</title><style>
body{{font:15px system-ui;background:#0b1020;color:#e8edf7;margin:2rem;max-width:1100px}}
.card{{background:#151d32;border:1px solid #2a3655;border-radius:12px;padding:1rem;margin:1rem 0}}
table{{border-collapse:collapse;width:100%}}th,td{{padding:.55rem;border-bottom:1px solid #33405f;text-align:left}}
.state{{font-size:1.5rem;color:#7dd3fc}}code{{color:#c4b5fd}}
</style></head><body>
<h1>Qwen3.8-27B OPSD · public task-disjoint dev8{cap_suffix}</h1>
<div class="card"><div class="state">{html.escape(str(data['state']))}</div>
<p>Updates: {data['updates']} · GPU: <code>{html.escape(str(data.get('gpu') or 'unavailable'))}</code></p>
<p>Fresh-base cumulative checkpoints: <strong>{html.escape(checkpoint_text)}</strong></p>
<p>Query labels used for training:
<strong>{html.escape(str(protocol.get('query_labels_used_for_training')))}</strong></p></div>
<div class="card"><table><thead><tr><th>Steps</th><th>Exact tasks</th><th>Exact rows</th>
<th>Parsed rows</th><th>Eval min</th><th>Train min</th><th>Exact tasks/hour</th>
<th>Capped</th></tr></thead><tbody>{body}</tbody></table></div>
<p>Updated {html.escape(data['generated_at'])}</p>
</body></html>"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--remote-root", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--refresh", type=float, default=15.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    while True:
        data = snapshot(args.host, args.remote_root)
        _atomic_text(args.output.with_suffix(".json"), json.dumps(data, indent=2, sort_keys=True) + "\n")
        _atomic_text(args.output.with_suffix(".html"), render(data))
        if args.once or data["state"] in {"audited", "failed"}:
            return 0
        time.sleep(max(5.0, args.refresh))


if __name__ == "__main__":
    raise SystemExit(main())
