#!/usr/bin/env python3
"""Maintain a live HTML dashboard for a remote sandboxed ARC evaluation."""

# Most E501 hits in this renderer are intentionally indivisible HTML/JavaScript
# template lines; keeping the markup contiguous makes its browser output easier
# to audit against the generated artifact.
# ruff: noqa: E501

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from html import escape
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import qwen38_arc_session_report as session_report  # noqa: E402


DEFAULT_CHALLENGES = (
    ROOT
    / "dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json"
)
DEFAULT_SOLUTIONS = (
    ROOT
    / "dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json"
)


def grids_equal(left: Any, right: Any) -> bool:
    return isinstance(left, list) and isinstance(right, list) and left == right


def visible_agent_narrative(content: Any) -> str:
    """Extract saved OpenCode text while dropping event-name bookkeeping lines."""
    if not isinstance(content, str):
        return ""
    event_names = {"step_start", "step_finish", "tool_use", "text"}
    lines = [line for line in content.splitlines() if line.strip() not in event_names]
    return "\n".join(lines).strip()


def score_checkpoint(
    payload: dict[str, Any],
    solutions: dict[str, list[Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Score saved attempts and return a report-ready payload plus live metrics."""
    records: list[dict[str, Any]] = []
    seen: dict[tuple[str, int], dict[str, Any]] = {}
    for source in payload.get("records") or []:
        record = dict(source)
        task_id = str(record.get("task_id") or "")
        test_index = int(record.get("test_index") or 0)
        gold = solutions[task_id][test_index]
        attempt_1 = record.get("attempt_1")
        attempt_2 = record.get("attempt_2")
        top1 = grids_equal(attempt_1, gold)
        top2_only = not top1 and grids_equal(attempt_2, gold)
        top2 = top1 or top2_only
        best = attempt_1 if top1 or not top2_only else attempt_2
        if not str(record.get("reasoning") or "").strip():
            record["reasoning"] = visible_agent_narrative(record.get("content"))
        record.update(
            {
                "correct": top2,
                "top1_correct": top1,
                "top2_correct": top2,
                "pred": best,
                "gold": gold,
                "gold_shape": session_report.grid_shape(gold),
                "pred_shape": session_report.grid_shape(best),
            }
        )
        records.append(record)
        seen[task_id, test_index] = record

    task_count = len(solutions)
    expected_queries = sum(len(outputs) for outputs in solutions.values())
    top1_points = 0.0
    top2_points = 0.0
    completed_task_ids: list[str] = []
    completed_top1_points = 0.0
    completed_top2_points = 0.0
    for task_id, outputs in solutions.items():
        total = len(outputs)
        task_records = [seen.get((task_id, idx)) for idx in range(total)]
        task_top1 = sum(bool(record and record.get("top1_correct")) for record in task_records) / total
        task_top2 = sum(bool(record and record.get("top2_correct")) for record in task_records) / total
        top1_points += task_top1
        top2_points += task_top2
        if all(record is not None for record in task_records):
            completed_task_ids.append(task_id)
            completed_top1_points += task_top1
            completed_top2_points += task_top2

    top1_queries = sum(bool(record.get("top1_correct")) for record in records)
    top2_queries = sum(bool(record.get("top2_correct")) for record in records)
    completed_tasks = len(completed_task_ids)
    metrics = {
        "completed_queries": len(records),
        "expected_queries": expected_queries,
        "completed_tasks": completed_tasks,
        "expected_tasks": task_count,
        "query_top1": top1_queries,
        "query_top2": top2_queries,
        "official_top1_points": top1_points,
        "official_top2_points": top2_points,
        "official_task_macro_top1": top1_points / task_count if task_count else 0.0,
        "official_task_macro_top2": top2_points / task_count if task_count else 0.0,
        "completed_task_macro_top1": (
            completed_top1_points / completed_tasks if completed_tasks else 0.0
        ),
        "completed_task_macro_top2": (
            completed_top2_points / completed_tasks if completed_tasks else 0.0
        ),
        "completed_task_ids": completed_task_ids,
        "errors": sum(bool(record.get("error")) for record in records),
    }
    scored_payload = {
        "summary": {**(payload.get("summary") or {}), **metrics},
        "records": records,
    }
    return scored_payload, metrics


def ssh_text(
    host: str,
    command: str,
    *,
    timeout: float = 20.0,
    ssh_port: int | None = None,
    ssh_key: Path | None = None,
) -> str | None:
    argv = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
    if ssh_port is not None:
        argv.extend(["-p", str(ssh_port)])
    if ssh_key is not None:
        argv.extend(["-i", str(ssh_key)])
    argv.extend([host, command])
    completed = subprocess.run(
        argv,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return completed.stdout if completed.returncode == 0 else None


def remote_json(
    host: str,
    path: str,
    *,
    timeout: float = 90.0,
    ssh_port: int | None = None,
    ssh_key: Path | None = None,
) -> dict[str, Any] | None:
    # Trace-rich grouped records routinely exceed 10 MiB while the GH200 is
    # saturated. A short control-plane timeout made the dashboard silently stale.
    text = ssh_text(
        host,
        f"cat -- {shlex.quote(path)}",
        timeout=timeout,
        ssh_port=ssh_port,
        ssh_key=ssh_key,
    )
    if not text:
        return None
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def remote_state(
    host: str,
    *,
    pid_path: str,
    final_path: str,
    ssh_port: int | None = None,
    ssh_key: Path | None = None,
    metrics_url: str = "http://127.0.0.1:8000/metrics",
) -> dict[str, Any]:
    # A scoped early-stop finalizer writes a sibling COMPLETE marker after
    # copying the last progressive records checkpoint. That marker is an
    # explicit terminal signal for a deliberately partial run; the records
    # themselves correctly do not contain ``finished_unix`` because the
    # evaluator did not drain naturally.
    complete_marker = str(Path(final_path).parent / "COMPLETE")
    queued_marker = str(Path(final_path).parent / "QUEUED")
    command = f"""
pid=$(cat -- {shlex.quote(pid_path)} 2>/dev/null || true)
if test -n "$pid" && kill -0 "$pid" 2>/dev/null; then
  echo active=1
  ps -o etimes= -p "$pid" | awk '{{print "wall_seconds=" $1}}'
else
  echo active=0
fi
test -s {shlex.quote(final_path)} && echo final=1 || echo final=0
test -e {shlex.quote(complete_marker)} && echo complete_marker=1 || echo complete_marker=0
test -e {shlex.quote(queued_marker)} && echo queued=1 || echo queued=0
curl -fsS --max-time 5 {shlex.quote(metrics_url)} 2>/dev/null |
  awk '/vllm:num_requests_running{{/ {{print "vllm_running=" $2}} /vllm:num_requests_waiting{{/ {{print "vllm_waiting=" $2}} /vllm:num_preemptions_total{{/ {{print "vllm_preemptions=" $2}}'
"""
    text = ssh_text(
        host, command, ssh_port=ssh_port, ssh_key=ssh_key
    ) or ""
    state: dict[str, Any] = {}
    for line in text.splitlines():
        if "=" not in line:
            continue
        key, value = line.strip().split("=", 1)
        try:
            state[key] = float(value)
        except ValueError:
            state[key] = value
    return state


def _duration(seconds: float | int | None) -> str:
    total = max(0, int(seconds or 0))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:d}:{minutes:02d}:{secs:02d}"


def _pct(value: float) -> str:
    return f"{100 * float(value):.2f}%"


def inject_live_summary(
    html: str,
    *,
    metrics: dict[str, Any],
    state: dict[str, Any],
    updated_at: str,
    refresh_seconds: int,
) -> str:
    active = bool(state.get("active"))
    final = bool(state.get("final"))
    queued = bool(state.get("queued")) and not active and not final
    status = "Complete" if final else ("Running" if active else ("Queued" if queued else "Stopped"))
    status_class = "live" if active and not final else ("done" if final else ("queued" if queued else "stopped"))
    progress = metrics["completed_queries"] / max(metrics["expected_queries"], 1)
    live_html = f"""
    <section class="live-summary">
      <div class="run-line">
        <span class="run-status {status_class}"><i></i>{escape(status)}</span>
        <span>Updated {escape(updated_at)}</span>
        <span>Wall {_duration(state.get("wall_seconds"))}</span>
        <span>vLLM {int(state.get("vllm_running") or 0)} running / {int(state.get("vllm_waiting") or 0)} waiting</span>
      </div>
      <div class="progress"><span style="width:{100 * progress:.1f}%"></span></div>
      <div class="score-grid">
        <div><small>Progress</small><strong>{metrics['completed_queries']}/{metrics['expected_queries']}</strong></div>
        <div><small>Kaggle top-1 lower bound</small><strong>{_pct(metrics['official_task_macro_top1'])}</strong><em>{metrics['official_top1_points']:.2f}/{metrics['expected_tasks']} task points</em></div>
        <div><small>Kaggle top-2 lower bound</small><strong>{_pct(metrics['official_task_macro_top2'])}</strong><em>{metrics['official_top2_points']:.2f}/{metrics['expected_tasks']} task points</em></div>
        <div><small>Completed query hits top-1</small><strong>{metrics['query_top1']}/{metrics['completed_queries']}</strong><em>diagnostic, not Kaggle score</em></div>
        <div><small>Completed query hits top-2</small><strong>{metrics['query_top2']}/{metrics['completed_queries']}</strong><em>diagnostic, not Kaggle score</em></div>
        <div><small>Completed-task slice</small><strong>{_pct(metrics['completed_task_macro_top2'])}</strong><em>{metrics['completed_tasks']} complete tasks; biased</em></div>
      </div>
      <p class="score-note"><strong>Why query hits differ from task points:</strong> a task with N test items gives 1/N point for each exact item, with at most one point per task. Therefore {metrics['query_top2']} exact query rows currently contribute {metrics['official_top2_points']:.2f} task points, not {metrics['query_top2']} points. The lower bound also counts every unfinished query as zero. The completed-task slice is diagnostic only and strongly completion-order biased. This is a single-rollout run; its program-view vote is not independent-rollout AIRV.</p>
    </section>
"""
    live_css = """
    header { position: static !important; backdrop-filter: none !important; }
    .run-nav { display:flex; flex-wrap:wrap; gap:8px; padding:12px 20px 0; max-width:1600px; margin:0 auto; }
    .run-nav a { color:var(--muted); text-decoration:none; border:1px solid var(--line); border-radius:999px; padding:7px 11px; background:#111923; font-size:13px; }
    .run-nav a:hover { color:var(--text); border-color:#466386; }
    .run-nav a.active { color:#dfeaff; border-color:var(--accent); background:#162842; }
    .live-summary { margin-top: 14px; padding: 14px; border: 1px solid var(--line); border-radius: 12px; background: linear-gradient(135deg,#172230,#131a23); }
    .run-line { display:flex; flex-wrap:wrap; gap:10px 18px; align-items:center; color:var(--muted); font-size:13px; }
    .run-status { display:inline-flex; gap:7px; align-items:center; color:var(--text); font-weight:700; }
    .run-status i { width:9px; height:9px; border-radius:50%; background:#8a94a3; }
    .run-status.live i { background:var(--hit); box-shadow:0 0 0 5px rgba(61,214,140,.12); }
    .run-status.done i { background:var(--accent); }
    .run-status.queued i { background:#f2bf5e; box-shadow:0 0 0 5px rgba(242,191,94,.12); }
    .run-status.stopped i { background:var(--miss); }
    .progress { height:6px; background:#0d131b; border-radius:999px; margin:12px 0; overflow:hidden; }
    .progress span { display:block; height:100%; border-radius:inherit; background:linear-gradient(90deg,#5f9dff,#3dd68c); }
    .score-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(155px,1fr)); gap:9px; }
    .score-grid div { padding:10px; border-radius:9px; background:rgba(8,13,20,.5); border:1px solid #283548; }
    .score-grid small,.score-grid em { display:block; color:var(--muted); font-style:normal; }
    .score-grid strong { display:block; margin:2px 0; font-size:21px; }
    .score-note { margin:11px 0 0; color:var(--muted); font-size:12px; line-height:1.45; }
"""
    run_nav = """
  <nav class="run-nav" aria-label="ARC evaluation dashboards">
    <a class="active" href="./">Original query-split run</a>
    <a href="grouped.html">Grouped precommit + code + reconcile</a>
  </nav>
"""
    html = html.replace(
        '<meta name="viewport" content="width=device-width, initial-scale=1" />',
        '<meta name="viewport" content="width=device-width, initial-scale=1" />\n'
        f'  <meta http-equiv="refresh" content="{int(refresh_seconds)}" />',
        1,
    )
    html = html.replace("  </style>", live_css + "\n  </style>", 1)
    html = html.replace("<body>", "<body>\n" + run_nav, 1)
    marker = '<div class="cards" id="cards">'
    html = html.replace(marker, live_html + "\n    " + marker, 1)
    html = html.replace(
        "<h3>Reasoning</h3>",
        "<h3>Visible agent narrative</h3><p class='sub'>OpenCode saved these model-visible text events. Hidden chain-of-thought was not emitted by this backend; the tool timeline above is the auditable execution trace.</p>",
    )
    html = html.replace("<h3>Final text</h3>", "<h3>Raw OpenCode event text</h3>")
    restore_script = r"""
  <script>
  (function () {
    const storageKey = "arc-sandbox-dashboard-view-v1";
    history.scrollRestoration = "manual";
    function selectedKey() {
      const item = filtered[active];
      return item ? String(item.task_id) + ":" + String(item.test_index) : "";
    }
    function saveView() {
      try {
        sessionStorage.setItem(storageKey, JSON.stringify({
          selected: selectedKey(),
          filter: document.getElementById("status-filter").value,
          scrollY: window.scrollY
        }));
      } catch (_) {}
    }
    function restoreView() {
      let saved = null;
      try { saved = JSON.parse(sessionStorage.getItem(storageKey) || "null"); } catch (_) {}
      if (!saved) return;
      const filter = document.getElementById("status-filter");
      if (["all", "hit", "miss", "shape"].includes(saved.filter)) {
        filter.value = saved.filter;
        applyFilter();
      }
      const selectedIndex = filtered.findIndex(function (item) {
        return String(item.task_id) + ":" + String(item.test_index) === saved.selected;
      });
      if (selectedIndex >= 0) {
        active = selectedIndex;
        renderRows();
        renderDetail();
      }
      requestAnimationFrame(function () { window.scrollTo(0, Number(saved.scrollY) || 0); });
    }
    window.addEventListener("pagehide", saveView);
    window.addEventListener("beforeunload", saveView);
    document.addEventListener("click", function () { setTimeout(saveView, 0); });
    document.getElementById("status-filter").addEventListener("change", saveView);
    restoreView();
  })();
  </script>
"""
    html = html.replace("</body>", restore_script + "\n</body>", 1)
    return html


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            handle.write(text)
            temporary_path = Path(handle.name)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def update_dashboard(args: argparse.Namespace) -> dict[str, Any]:
    ssh_port = getattr(args, "ssh_port", None)
    ssh_key = getattr(args, "ssh_key", None)
    remote_metrics_url = getattr(
        args, "remote_metrics_url", "http://127.0.0.1:8000/metrics"
    )
    state = remote_state(
        args.host,
        pid_path=args.pid,
        final_path=args.final,
        ssh_port=ssh_port,
        ssh_key=ssh_key,
        metrics_url=remote_metrics_url,
    )
    def read_json(path: str) -> dict[str, Any] | None:
        return remote_json(
            args.host,
            path,
            ssh_port=ssh_port,
            ssh_key=ssh_key,
        )

    payload = read_json(args.final) if state.get("final") else None
    source = args.final
    if payload is None:
        payload = read_json(args.checkpoint)
        source = args.checkpoint
    if payload is None:
        raise RuntimeError("remote checkpoint is unavailable or invalid")

    challenges = json.loads(args.challenges.read_text())
    solutions = json.loads(args.solutions.read_text())
    scored, metrics = score_checkpoint(payload, solutions)
    scored["summary"].update(
        {
            "model": "Qwen3.8-27B NVFP4 + OpenCode",
            "split": "ARC-2 holdout30 sandbox c30",
            "elapsed_s": state.get("wall_seconds") or scored["summary"].get("elapsed_s"),
            "source": f"{args.host}:{source}",
            "run_active": bool(state.get("active")),
            "run_final": bool(state.get("final")),
        }
    )
    session = session_report.build_session(
        scored,
        challenges=challenges,
        solutions=solutions,
        source=f"{args.host}:{source}",
    )
    updated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    html = session_report.render_html(session)
    html = inject_live_summary(
        html,
        metrics=metrics,
        state=state,
        updated_at=updated_at,
        refresh_seconds=args.refresh,
    )
    atomic_write(args.output, html)
    atomic_write(args.output.with_suffix(".json"), json.dumps(session, indent=2))
    return {"metrics": metrics, "state": state, "updated_at": updated_at}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="ubuntu@192.222.50.245")
    parser.add_argument("--ssh-port", type=int)
    parser.add_argument("--ssh-key", type=Path)
    parser.add_argument(
        "--remote-metrics-url", default="http://127.0.0.1:8000/metrics"
    )
    parser.add_argument(
        "--checkpoint",
        default="/home/ubuntu/arc2026/eval_out/arc_holdout30_opencode_nvfp4_sandbox_c30_20260825.checkpoint.json",
    )
    parser.add_argument(
        "--final",
        default="/home/ubuntu/arc2026/eval_out/arc_holdout30_opencode_nvfp4_sandbox_c30_20260825.json",
    )
    parser.add_argument(
        "--pid",
        default="/home/ubuntu/arc2026/eval_out/arc_holdout30_opencode_nvfp4_sandbox_c30_20260825.pid",
    )
    parser.add_argument("--challenges", type=Path, default=DEFAULT_CHALLENGES)
    parser.add_argument("--solutions", type=Path, default=DEFAULT_SOLUTIONS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--refresh", type=int, default=30)
    parser.add_argument("--once", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    while True:
        try:
            snapshot = update_dashboard(args)
            print(json.dumps(snapshot, sort_keys=True), flush=True)
        except Exception as exc:
            print(f"dashboard update failed: {exc!r}", file=sys.stderr, flush=True)
            if args.once:
                return 1
        if args.once:
            return 0
        time.sleep(max(5, args.refresh))


if __name__ == "__main__":
    raise SystemExit(main())
