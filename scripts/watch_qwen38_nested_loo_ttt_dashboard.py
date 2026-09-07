#!/usr/bin/env python3
"""Render a live dashboard for task-specific nested-LOO TTT/AIRV4."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import html
import json
from pathlib import Path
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
    if result.returncode:
        return None
    try:
        value = json.loads(result.stdout)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _exists(host: str, path: str) -> bool:
    return _ssh(host, f"test -e {path}").returncode == 0


def snapshot(host: str, root: str) -> dict[str, Any]:
    run = _remote_json(host, f"{root}/generation/run.json")
    protocol = _remote_json(host, f"{root}/generation/protocol.json")
    score = _remote_json(host, f"{root}/independent_score.json")
    failed = _exists(host, f"{root}/FAILED")
    audited = _exists(host, f"{root}/AUDIT_COMPLETE")
    complete = _exists(host, f"{root}/COMPLETE")
    if failed:
        state = "failed"
    elif audited:
        state = "audited"
    elif complete:
        state = "complete"
    elif run:
        state = "running"
    else:
        state = "queued"
    gpu = _ssh(
        host,
        "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total "
        "--format=csv,noheader,nounits",
    )
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "host": host,
        "remote_root": root,
        "state": state,
        "run": run,
        "protocol": protocol,
        "score": score,
        "gpu": gpu.stdout.strip() if gpu.returncode == 0 else None,
    }


def render(data: dict[str, Any]) -> str:
    run = data.get("run") or {}
    protocol = data.get("protocol") or {}
    base = ((run.get("arms") or {}).get("base_airv4") or {})
    nested = ((run.get("arms") or {}).get("nested_loo_airv4") or {})
    tasks = run.get("tasks") or {}
    rows = []
    for task_id, result in tasks.items():
        budgets = result.get("budgets") or []
        selected = result.get("selected_budget")
        compact = ", ".join(
            f"{row.get('updates')}:{row.get('exact_folds')}/{row.get('total_folds')}"
            for row in budgets
        )
        rows.append(
            "<tr>"
            f"<td><code>{html.escape(str(task_id))}</code></td>"
            f"<td>{html.escape(str(selected))}</td>"
            f"<td>{html.escape(compact)}</td>"
            f"<td>{float(result.get('elapsed_seconds') or 0) / 60:.1f}</td>"
            "</tr>"
        )
    task_rows = "".join(rows) or '<tr><td colspan="4">No completed task selection yet</td></tr>'
    score = data.get("score") or {}
    score_text = html.escape(json.dumps(score, indent=2, sort_keys=True)) if score else "pending"
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><meta http-equiv="refresh" content="15">
<title>Qwen3.8 nested LOO TTT/AIRV4</title><style>
body{{font:15px system-ui;background:#0b1020;color:#e8edf7;margin:2rem;max-width:1100px}}
.card{{background:#151d32;border:1px solid #2a3655;border-radius:12px;padding:1rem;margin:1rem 0}}
table{{border-collapse:collapse;width:100%}}th,td{{padding:.55rem;border-bottom:1px solid #33405f;text-align:left}}
.state{{font-size:1.5rem;color:#7dd3fc}}code{{color:#c4b5fd}}pre{{white-space:pre-wrap}}
</style></head><body>
<h1>Qwen3.8-27B · task-specific nested LOO TTT/AIRV4</h1>
<div class="card"><div class="state">{html.escape(str(data['state']))}</div>
<p>GPU: <code>{html.escape(str(data.get('gpu') or 'unavailable'))}</code></p>
<p>Base rows: {base.get('completed_rows', 0)} / {base.get('expected_rows', 24)} ·
Nested tasks: {nested.get('completed_tasks', len(tasks))} / {nested.get('expected_tasks', 4)}</p>
<p>Query labels used for training:
<strong>{html.escape(str(protocol.get('query_labels_used_for_training')))}</strong></p></div>
<div class="card"><table><thead><tr><th>Task</th><th>Selected updates</th>
<th>LOO exact folds by updates</th><th>Total min</th></tr></thead><tbody>{task_rows}</tbody></table></div>
<div class="card"><h2>Offline score</h2><pre>{score_text}</pre></div>
<p>Updated {html.escape(data['generated_at'])}</p></body></html>"""


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as handle:
        handle.write(value)
        temporary = Path(handle.name)
    temporary.replace(path)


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
