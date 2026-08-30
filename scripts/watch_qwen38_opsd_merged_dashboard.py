#!/usr/bin/env python3
"""Publish a live dashboard for the merged OPSD step-1 dev8 confirmation."""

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
    if result.returncode != 0:
        return None
    try:
        value = json.loads(result.stdout)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _exists(host: str, path: str) -> bool:
    return _ssh(host, f"test -e {path}").returncode == 0


def snapshot(host: str, root: str) -> dict[str, Any]:
    run = _remote_json(host, f"{root}/run.json")
    failed = _exists(host, f"{root}/FAILED")
    audited = _exists(host, f"{root}/AUDIT_COMPLETE")
    started = _exists(host, f"{root}/STARTED")
    queued = _exists(host, f"{root}/QUEUED")
    if failed:
        state = "failed"
    elif audited:
        state = "audited"
    elif run and run.get("status") == "complete":
        state = "complete"
    elif started:
        state = "running merged evaluation"
    elif queued:
        state = "queued"
    else:
        state = "priority queued after current GH200A arm"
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
        "gpu": gpu.stdout.strip() if gpu.returncode == 0 else None,
        "run": run,
        "failed": failed,
        "audit_complete": audited,
    }


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as handle:
        handle.write(value)
        temporary = Path(handle.name)
    temporary.replace(path)


def render(data: dict[str, Any]) -> str:
    run = data.get("run") or {}
    reference = run.get("reference") or {}
    merged = run.get("merged_evaluation") or {}
    speedup = run.get("evaluation_speedup_vs_reference")
    speedup_text = f"{float(speedup):.2f}x" if speedup is not None else "pending"
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><meta http-equiv="refresh" content="15">
<title>Qwen3.8 merged OPSD dev8</title><style>
body{{font:15px system-ui;background:#0b1020;color:#e8edf7;margin:2rem;max-width:1000px}}
.card{{background:#151d32;border:1px solid #2a3655;border-radius:12px;padding:1rem;margin:1rem 0}}
.state{{font-size:1.5rem;color:#7dd3fc}}table{{border-collapse:collapse;width:100%}}
th,td{{padding:.55rem;border-bottom:1px solid #33405f;text-align:left}}code{{color:#c4b5fd}}
</style></head><body><h1>Qwen3.8-27B OPSD · merged step-1 adapter</h1>
<div class="card"><div class="state">{html.escape(str(data['state']))}</div>
<p>GPU: <code>{html.escape(str(data.get('gpu') or 'unavailable'))}</code></p>
<p>Frozen public task-disjoint panel: 8 tasks / 11 queries. Development labels are scorer-only.</p></div>
<div class="card"><table><thead><tr><th>Path</th><th>Exact tasks</th><th>Exact queries</th>
<th>Eval minutes</th></tr></thead><tbody>
<tr><td>Original adapter</td><td>{reference.get('exact_tasks', 'pending')} / 8</td>
<td>{reference.get('exact_rows', 'pending')} / 11</td>
<td>{float(reference.get('elapsed_seconds') or 0) / 60:.1f}</td></tr>
<tr><td>Merged adapter</td><td>{merged.get('exact_tasks', 'pending')} / 8</td>
<td>{merged.get('exact_rows', 'pending')} / 11</td>
<td>{float(merged.get('elapsed_seconds') or 0) / 60:.1f}</td></tr>
</tbody></table><p>Evaluation speedup: <strong>{speedup_text}</strong></p></div>
<p>Updated {html.escape(data['generated_at'])}</p></body></html>"""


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
