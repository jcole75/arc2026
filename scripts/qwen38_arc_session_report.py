#!/usr/bin/env python3
"""Build per-item stats, a session log, and an HTML viewer for Qwen3.8 ARC evals."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from html import escape
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from src.modules.tempo_arc_parse import (  # noqa: E402
        parse_explicit_grid_attempts,
        parse_grid_from_text,
    )
except (ImportError, AttributeError):  # Standalone GH200 evaluation bundle.
    from arc_eval_parse import (  # type: ignore[no-redef]  # noqa: E402
        parse_explicit_grid_attempts,
        parse_grid_from_text,
    )

DEFAULT_CHALLENGES = ROOT / "data" / "arc-agi-1-5_eval_set_100_hard_challenges.json"
DEFAULT_SOLUTIONS = ROOT / "data" / "arc-agi-1-5_eval_set_100_hard_solutions.json"

ARC_COLORS = [
    "#000000",
    "#0074D9",
    "#FF4136",
    "#2ECC40",
    "#FFDC00",
    "#AAAAAA",
    "#F012BE",
    "#FF851B",
    "#7FDBFF",
    "#870C25",
]


def grid_shape(grid: Any) -> list[int] | None:
    if not isinstance(grid, list) or not grid:
        return None
    if not isinstance(grid[0], list) or not grid[0]:
        return [len(grid), 0]
    return [len(grid), len(grid[0])]


def cell_stats(pred: Any, gold: Any) -> dict[str, Any]:
    gold_shape = grid_shape(gold) or [0, 0]
    pred_shape = grid_shape(pred)
    gold_cells = int(gold_shape[0] * gold_shape[1]) if gold_shape[1] else 0
    shape_match = pred_shape == gold_shape and pred_shape is not None
    if not isinstance(pred, list) or not isinstance(gold, list) or not gold:
        return {
            "shape_match": False,
            "cell_correct": 0,
            "cell_total": gold_cells,
            "overlap_cells": 0,
            "cell_accuracy": 0.0,
            "exact": False,
        }
    rows = min(len(pred), len(gold))
    cols = 0
    if rows and isinstance(pred[0], list) and isinstance(gold[0], list):
        cols = min(len(pred[0]), len(gold[0]))
    overlap = rows * cols
    correct = 0
    for row_idx in range(rows):
        pred_row = pred[row_idx]
        gold_row = gold[row_idx]
        if not isinstance(pred_row, list) or not isinstance(gold_row, list):
            continue
        for col_idx in range(min(len(pred_row), len(gold_row), cols)):
            if int(pred_row[col_idx]) == int(gold_row[col_idx]):
                correct += 1
    exact = bool(shape_match and gold_cells and correct == gold_cells)
    return {
        "shape_match": bool(shape_match),
        "cell_correct": correct,
        "cell_total": gold_cells,
        "overlap_cells": overlap,
        "cell_accuracy": (correct / gold_cells) if gold_cells else 0.0,
        "exact": exact,
    }


def _usage_int(usage: dict[str, Any], *names: str) -> int:
    for name in names:
        value = usage.get(name)
        if value is None:
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return 0


def submission_status(record: dict[str, Any]) -> str:
    """Classify whether a prediction came from an auditable submission channel."""
    if record.get("committed_candidate") is True:
        return "committed_candidate"
    for trace in record.get("tool_trace") or []:
        if "CANDIDATE_BASE_OK=true" in str((trace or {}).get("output") or ""):
            return "committed_candidate"
    if parse_explicit_grid_attempts(record.get("content"))[0] is not None:
        return "explicit_json"
    content = str(record.get("content") or "").lstrip()
    if content.startswith("\\boxed{") and parse_grid_from_text(content) is not None:
        return "explicit_grid"
    for view in record.get("airv_views") or []:
        if isinstance(view, dict) and submission_status(view) != "no_submission":
            return "aggregate_valid"
    if not content:
        for name in ("pred", "attempt_1", "canonical_att1", "raw_att1"):
            if grid_shape(record.get(name)) is not None:
                return "aggregate_valid"
    return "no_submission"


def enrich_item(
    record: dict[str, Any],
    *,
    task: dict[str, Any] | None,
    gold: Any,
) -> dict[str, Any]:
    status = submission_status(record)
    explicit_attempt_1, explicit_attempt_2 = parse_explicit_grid_attempts(record.get("content"))
    if explicit_attempt_1 is None and status == "explicit_grid":
        explicit_attempt_1 = parse_grid_from_text(record.get("content"))
        explicit_attempt_2 = explicit_attempt_1
    explicit_top1 = bool(explicit_attempt_1 is not None and cell_stats(explicit_attempt_1, gold)["exact"])
    explicit_top2 = bool(
        explicit_top1
        or (explicit_attempt_2 is not None and cell_stats(explicit_attempt_2, gold)["exact"])
    )
    if status in {"explicit_json", "explicit_grid"}:
        pred = explicit_attempt_1 if explicit_top1 else (
            explicit_attempt_2 if explicit_top2 else explicit_attempt_1
        )
    elif status == "no_submission":
        pred = None
    else:
        pred = record.get("pred")
    stats = cell_stats(pred, gold)
    usage = record.get("usage") or {}
    seconds = float(record.get("seconds") or 0.0)
    prompt_tokens = _usage_int(usage, "prompt_tokens")
    completion_tokens = _usage_int(usage, "completion_tokens")
    total_tokens = _usage_int(usage, "total_tokens") or (prompt_tokens + completion_tokens)
    test_examples = (task or {}).get("test") or []
    test_index = int(record.get("test_index") or 0)
    test_input = None
    if 0 <= test_index < len(test_examples) and isinstance(test_examples[test_index], dict):
        test_input = test_examples[test_index].get("input")
    train_pairs = []
    for pair in (task or {}).get("train") or []:
        if isinstance(pair, dict):
            train_pairs.append({"input": pair.get("input"), "output": pair.get("output")})
    content = str(record.get("content") or "")
    reasoning = str(record.get("reasoning") or "")
    finish_reason = str(record.get("finish_reason") or "").lower()
    return {
        "task_id": record.get("task_id"),
        "test_index": test_index,
        "correct": bool(status != "no_submission" and stats["exact"]),
        "shape_match": stats["shape_match"],
        "cell_correct": stats["cell_correct"],
        "cell_total": stats["cell_total"],
        "overlap_cells": stats["overlap_cells"],
        "cell_accuracy": round(float(stats["cell_accuracy"]), 4),
        "seconds": round(seconds, 2),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "tokens_per_sec": round(completion_tokens / seconds, 2) if seconds else 0.0,
        "reasoning_chars": len(reasoning),
        "content_chars": len(content),
        "hit_max_tokens": finish_reason in {"length", "max_tokens"},
        "error": record.get("error") or (
            "no committed candidate or explicit final JSON grid"
            if status == "no_submission"
            else None
        ),
        "submission_status": status,
        "pred_shape": None if status == "no_submission" else (
            grid_shape(pred) or record.get("pred_shape")
        ),
        "gold_shape": grid_shape(gold) or record.get("gold_shape"),
        "test_input_shape": grid_shape(test_input),
        "train_count": len(train_pairs),
        "train": train_pairs,
        "test_input": test_input,
        "pred": pred,
        "gold": gold,
        "attempt_1": explicit_attempt_1 if status in {"explicit_json", "explicit_grid"} else (
            None if status == "no_submission" else record.get("attempt_1")
        ),
        "attempt_2": explicit_attempt_2 if status in {"explicit_json", "explicit_grid"} else (
            None if status == "no_submission" else record.get("attempt_2")
        ),
        "top1_correct": explicit_top1 if status in {"explicit_json", "explicit_grid"} else bool(
            status != "no_submission" and record.get("top1_correct")
        ),
        "top2_correct": explicit_top2 if status in {"explicit_json", "explicit_grid"} else bool(
            status != "no_submission" and (record.get("top2_correct") or stats["exact"])
        ),
        "airv_views": record.get("airv_views"),
        "voting_info": record.get("voting_info"),
        "content": content,
        "reasoning": reasoning,
        "prompt": record.get("prompt"),
        "tool_trace": record.get("tool_trace") or [],
        "tool_calls": len(record.get("tool_trace") or []),
    }


def summarize_items(items: list[dict[str, Any]], base: dict[str, Any] | None = None) -> dict[str, Any]:
    summary = dict(base or {})
    n = len(items)
    exact = sum(1 for item in items if item.get("correct"))
    top1_exact = sum(1 for item in items if item.get("top1_correct"))
    shape = sum(1 for item in items if item.get("shape_match"))
    cells_ok = sum(int(item.get("cell_correct") or 0) for item in items)
    cells_total = sum(int(item.get("cell_total") or 0) for item in items)
    seconds = sum(float(item.get("seconds") or 0.0) for item in items)
    prompt_tokens = sum(int(item.get("prompt_tokens") or 0) for item in items)
    completion_tokens = sum(int(item.get("completion_tokens") or 0) for item in items)
    task_queries: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        task_queries.setdefault(str(item.get("task_id") or ""), []).append(item)
    task_exact = sum(1 for queries in task_queries.values() if all(q.get("correct") for q in queries))
    no_submission = sum(1 for item in items if item.get("submission_status") == "no_submission")
    summary.update(
        {
            "items": n,
            "tasks": len(task_queries),
            "task_exact": task_exact,
            "task_accuracy": task_exact / len(task_queries) if task_queries else 0.0,
            "query_exact": exact,
            "query_accuracy": exact / n if n else 0.0,
            "query_exact_top1": top1_exact,
            "query_accuracy_top1": top1_exact / n if n else 0.0,
            "shape_match": shape,
            "shape_accuracy": shape / n if n else 0.0,
            "cell_correct": cells_ok,
            "cell_total": cells_total,
            "cell_accuracy": cells_ok / cells_total if cells_total else 0.0,
            "elapsed_s": round(float(summary.get("elapsed_s") or seconds), 2),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "tokens_per_sec": round(completion_tokens / seconds, 2) if seconds else 0.0,
            "no_submission": no_submission,
        }
    )
    return summary


def build_session(
    payload: dict[str, Any],
    *,
    challenges: dict[str, Any],
    solutions: dict[str, Any],
    source: str | None = None,
) -> dict[str, Any]:
    summary = dict(payload.get("summary") or {})
    items: list[dict[str, Any]] = []
    for record in payload.get("records") or []:
        task_id = str(record.get("task_id") or "")
        test_index = int(record.get("test_index") or 0)
        task = challenges.get(task_id) if isinstance(challenges.get(task_id), dict) else None
        gold_list = solutions.get(task_id) or []
        gold = gold_list[test_index] if 0 <= test_index < len(gold_list) else None
        item = enrich_item(
            {**record, "max_tokens": summary.get("max_tokens")},
            task=task,
            gold=gold,
        )
        items.append(item)
    session_summary = summarize_items(items, summary)
    session_summary["generated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if source:
        session_summary["source"] = source
    return {"summary": session_summary, "items": items}


def format_item_line(item: dict[str, Any]) -> str:
    status = "HIT" if item.get("correct") else "MISS"
    shape = "shapeY" if item.get("shape_match") else "shapeN"
    return (
        f"{item.get('task_id')}[{item.get('test_index')}] {status} {shape} "
        f"cells={item.get('cell_correct')}/{item.get('cell_total')} "
        f"acc={float(item.get('cell_accuracy') or 0):.3f} "
        f"{item.get('seconds')}s pred={item.get('pred_shape')} gold={item.get('gold_shape')} "
        f"tok={item.get('prompt_tokens')}+{item.get('completion_tokens')} "
        f"{item.get('tokens_per_sec')} t/s"
    )


def write_session_log(session: dict[str, Any], log_path: Path, jsonl_path: Path) -> None:
    summary = session["summary"]
    started = str(summary.get("generated_at") or "")
    lines = [
        f"{started} START model={summary.get('model')} split={summary.get('split')} "
        f"effort={summary.get('reasoning_effort')} budget={summary.get('reasoning_budget')} "
        f"max_tokens={summary.get('max_tokens')} ctx_source={summary.get('source')}",
    ]
    events = [
        {"event": "session_start", "summary": {k: v for k, v in summary.items() if k != "task_ids"}},
    ]
    for item in session["items"]:
        compact = {
            key: item.get(key)
            for key in (
                "task_id",
                "test_index",
                "correct",
                "shape_match",
                "cell_correct",
                "cell_total",
                "cell_accuracy",
                "seconds",
                "prompt_tokens",
                "completion_tokens",
                "tokens_per_sec",
                "pred_shape",
                "gold_shape",
                "error",
            )
        }
        events.append({"event": "item", **compact})
        lines.append(format_item_line(item))
    events.append(
        {
            "event": "session_end",
            "query_exact": summary.get("query_exact"),
            "shape_match": summary.get("shape_match"),
            "cell_accuracy": summary.get("cell_accuracy"),
            "elapsed_s": summary.get("elapsed_s"),
        }
    )
    lines.append(
        f"{started} END exact={summary.get('query_exact')}/{summary.get('items')} "
        f"shape={summary.get('shape_match')}/{summary.get('items')} "
        f"cell_acc={float(summary.get('cell_accuracy') or 0):.3f} "
        f"elapsed={summary.get('elapsed_s')}s"
    )
    log_path.write_text("\n".join(lines) + "\n")
    jsonl_path.write_text("\n".join(json.dumps(event) for event in events) + "\n")


_VIEWER_JS = r"""
    const COLORS = __COLORS__;
    const session = JSON.parse(document.getElementById("session-data").textContent);
    const items = session.items || [];
    const summary = session.summary || {};
    let filtered = items.slice();
    let active = 0;

    function pct(value) {
      return (100 * Number(value || 0)).toFixed(1) + "%";
    }
    function esc(text) {
      return String(text == null ? "" : text).replace(/[&<>]/g, function (ch) {
        return ({"&": "&amp;", "<": "&lt;", ">": "&gt;"})[ch];
      });
    }
    function color(value) {
      const n = Number(value);
      return Number.isFinite(n) && n >= 0 && n < COLORS.length ? COLORS[n] : "#222";
    }
    function formatTools(trace) {
      if (!trace || !trace.length) return "(none)";
      return trace.map(function (call, i) {
        return "#" + (i + 1) + " " + (call.name || "") + "\n" +
          (call.arguments || "") + "\n---\n" + (call.output || "");
      }).join("\n\n");
    }
    function gridTable(grid, compare, small) {
      if (!Array.isArray(grid) || !grid.length) return "<div class='sub'>none</div>";
      const rows = grid.map(function (row, r) {
        const cells = (row || []).map(function (value, c) {
          const mismatch = compare && compare[r] && Number(compare[r][c]) !== Number(value);
          return '<td class="' + (mismatch ? "bad" : "") + '" title="' + r + "," + c + ": " +
            value + '" style="background:' + color(value) + '"></td>';
        }).join("");
        return "<tr>" + cells + "</tr>";
      }).join("");
      return '<table class="arc' + (small ? " small" : "") + '">' + rows + "</table>";
    }
    function renderCards() {
      const cards = [
        ["Exact", (summary.query_exact || 0) + "/" + (summary.items || 0), summary.query_exact ? "hit" : "miss"],
        ["Shape", (summary.shape_match || 0) + "/" + (summary.items || 0), ""],
        ["Cell acc", pct(summary.cell_accuracy), ""],
        ["Seconds", summary.elapsed_s == null ? "—" : summary.elapsed_s, ""],
        ["Gen tok", summary.completion_tokens == null ? "—" : summary.completion_tokens, ""],
        ["t/s", summary.tokens_per_sec == null ? "—" : summary.tokens_per_sec, ""]
      ];
      document.getElementById("cards").innerHTML = cards.map(function (card) {
        return '<div class="card ' + card[2] + '"><span class="stat">' + card[0] +
          "</span><b>" + card[1] + "</b></div>";
      }).join("");
      document.getElementById("title").textContent = (summary.split || "ARC session") + " / Qwen3.8-27B";
      document.getElementById("subtitle").textContent = [
        summary.model || "",
        "effort " + (summary.reasoning_effort || ""),
        "budget " + (summary.reasoning_budget || ""),
        "max " + (summary.max_tokens || ""),
        summary.generated_at || ""
      ].filter(Boolean).join(" · ");
    }
    function renderRows() {
      const body = document.getElementById("rows");
      body.innerHTML = filtered.map(function (item, idx) {
        const pred = (item.pred_shape || []).join("x") || "none";
        const gold = (item.gold_shape || []).join("x") || "none";
        return '<tr data-idx="' + idx + '" class="' + (idx === active ? "active" : "") + '">' +
          "<td>" + esc(item.task_id) + "[" + item.test_index + "]</td>" +
          '<td><span class="badge ' + (item.correct ? "hit" : "miss") + '">' +
          (item.correct ? "HIT" : "MISS") + "</span></td>" +
          "<td>" + esc(item.submission_status || "unknown") + "</td>" +
          "<td>" + (item.shape_match ? "Y" : "N") + " " + pred + " / " + gold + "</td>" +
          "<td>" + item.cell_correct + "/" + item.cell_total + " (" + pct(item.cell_accuracy) + ")</td>" +
          "<td>" + item.seconds + "</td>" +
          "<td>" + (item.prompt_tokens || 0) + "</td>" +
          "<td>" + (item.completion_tokens || 0) + "</td>" +
          "<td>" + (item.tool_calls || 0) + "</td>" +
          "<td>" + (item.tokens_per_sec || 0) + "</td></tr>";
      }).join("");
      body.querySelectorAll("tr").forEach(function (row) {
        row.addEventListener("click", function () {
          active = Number(row.dataset.idx);
          renderRows();
          renderDetail();
        });
      });
    }
    function renderDetail() {
      const item = filtered[active];
      const el = document.getElementById("detail");
      if (!item) {
        el.innerHTML = "<p class='sub'>No item selected.</p>";
        return;
      }
      const trains = (item.train || []).map(function (pair, i) {
        return '<div class="pair"><div class="grids">' +
          '<div class="grid-wrap"><h3>Train ' + (i + 1) + " in</h3>" +
          gridTable(pair.input, null, true) + "</div>" +
          '<div class="grid-wrap"><h3>Train ' + (i + 1) + " out</h3>" +
          gridTable(pair.output, null, true) + "</div></div></div>";
      }).join("");
      el.innerHTML =
        "<div><h2 style='margin:0 0 8px'>" + esc(item.task_id) + "[" + item.test_index + "] " +
        '<span class="badge ' + (item.correct ? "hit" : "miss") + '">' +
        (item.correct ? "HIT" : "MISS") + "</span></h2>" +
        '<p class="sub">cells ' + item.cell_correct + "/" + item.cell_total +
        " · submission " + esc(item.submission_status || "unknown") +
        " · " + item.seconds + "s · " + (item.prompt_tokens || 0) + "+" +
        (item.completion_tokens || 0) + " tok · " + (item.tokens_per_sec || 0) +
        " t/s · tools " + (item.tool_calls || 0) + "</p></div>" +
        trains +
        '<div class="grids">' +
        '<div class="grid-wrap"><h3>Test input</h3>' + gridTable(item.test_input, null, false) + "</div>" +
        '<div class="grid-wrap"><h3>Prediction</h3>' + gridTable(item.pred, item.gold, false) + "</div>" +
        '<div class="grid-wrap"><h3>Gold</h3>' + gridTable(item.gold, item.pred, false) + "</div></div>" +
        "<div><h3>Tool calls (" + ((item.tool_trace || []).length) + ")</h3>" +
        '<div class="text">' + esc(formatTools(item.tool_trace)) + "</div></div>" +
        "<div><h3>Reasoning</h3><div class='text'>" + esc(item.reasoning) + "</div></div>" +
        "<div><h3>Final text</h3><div class='text'>" + esc(item.content) + "</div></div>";
    }
    function applyFilter() {
      const mode = document.getElementById("status-filter").value;
      filtered = items.filter(function (item) {
        if (mode === "hit") return item.correct;
        if (mode === "miss") return !item.correct;
        if (mode === "shape") return item.shape_match;
        return true;
      });
      active = 0;
      renderRows();
      renderDetail();
    }
    document.getElementById("status-filter").addEventListener("change", applyFilter);
    document.getElementById("prev").addEventListener("click", function () {
      active = (active + filtered.length - 1) % Math.max(filtered.length, 1);
      renderRows();
      renderDetail();
    });
    document.getElementById("next").addEventListener("click", function () {
      active = (active + 1) % Math.max(filtered.length, 1);
      renderRows();
      renderDetail();
    });
    renderCards();
    applyFilter();
"""


def _static_rows(items: list[dict[str, Any]]) -> str:
    rows: list[str] = []
    for item in items:
        status = "HIT" if item.get("correct") else "MISS"
        badge = "hit" if item.get("correct") else "miss"
        pred = "x".join(str(v) for v in (item.get("pred_shape") or [])) or "none"
        gold = "x".join(str(v) for v in (item.get("gold_shape") or [])) or "none"
        rows.append(
            "<tr>"
            f"<td>{escape(str(item.get('task_id')))}[{item.get('test_index')}]</td>"
            f"<td><span class='badge {badge}'>{status}</span></td>"
            f"<td>{escape(str(item.get('submission_status') or 'unknown'))}</td>"
            f"<td>{'Y' if item.get('shape_match') else 'N'} {escape(pred)} / {escape(gold)}</td>"
            f"<td>{item.get('cell_correct')}/{item.get('cell_total')} "
            f"({100 * float(item.get('cell_accuracy') or 0):.1f}%)</td>"
            f"<td>{item.get('seconds')}</td>"
            f"<td>{item.get('prompt_tokens') or 0}</td>"
            f"<td>{item.get('completion_tokens') or 0}</td>"
            f"<td>{item.get('tool_calls') or 0}</td>"
            f"<td>{item.get('tokens_per_sec') or 0}</td>"
            "</tr>"
        )
    return "\n".join(rows)


def render_html(session: dict[str, Any]) -> str:
    payload = json.dumps(session, ensure_ascii=False).replace("</", "<\\/")
    summary = session.get("summary") or {}
    title = escape(str(summary.get("split") or "Qwen3.8 ARC session"))
    colors = json.dumps(ARC_COLORS)
    exact = f"{summary.get('query_exact') or 0}/{summary.get('items') or 0}"
    shape = f"{summary.get('shape_match') or 0}/{summary.get('items') or 0}"
    cell = f"{100 * float(summary.get('cell_accuracy') or 0):.1f}%"
    subtitle = escape(
        " · ".join(
            str(part)
            for part in (
                summary.get("model"),
                f"effort {summary.get('reasoning_effort')}",
                f"budget {summary.get('reasoning_budget')}",
                f"max {summary.get('max_tokens')}",
                summary.get("generated_at"),
            )
            if part not in {None, ""}
        )
    )
    js = _VIEWER_JS.replace("__COLORS__", colors)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{title} — Qwen3.8 session</title>
  <style>
    :root {{
      color-scheme: dark;
      --bg: #10141b;
      --panel: #1a212c;
      --text: #e8edf4;
      --muted: #93a0b3;
      --line: #2c3645;
      --hit: #3dd68c;
      --miss: #ff6b6b;
      --accent: #7cbcff;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Inter, ui-sans-serif, system-ui, sans-serif;
      background: var(--bg);
      color: var(--text);
    }}
    header, main {{ max-width: 1480px; margin: 0 auto; padding: 18px; }}
    header {{
      position: sticky; top: 0; z-index: 5;
      background: rgba(16,20,27,0.94);
      border-bottom: 1px solid var(--line);
      backdrop-filter: blur(8px);
    }}
    h1 {{ margin: 0 0 6px; font-size: 22px; }}
    .sub, .stat {{ color: var(--muted); }}
    .cards, .meta {{ display: grid; gap: 10px; }}
    .cards {{ grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); margin: 12px 0; }}
    .card, .item, .panel {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 10px;
    }}
    .card {{ padding: 12px; }}
    .card b {{ display: block; font-size: 22px; }}
    .hit b {{ color: var(--hit); }}
    .miss b {{ color: var(--miss); }}
    table.items {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    table.items th, table.items td {{
      padding: 8px 7px; border-bottom: 1px solid var(--line); text-align: left; white-space: nowrap;
    }}
    table.items tbody tr {{ cursor: pointer; }}
    table.items tbody tr:hover, table.items tbody tr.active {{ background: #243041; }}
    .badge {{
      display: inline-block; min-width: 46px; text-align: center;
      border-radius: 999px; padding: 2px 8px; font-weight: 700; font-size: 12px;
    }}
    .badge.hit {{ background: #163526; color: var(--hit); }}
    .badge.miss {{ background: #3a1717; color: var(--miss); }}
    .filters {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0 14px; }}
    button, select {{
      background: #121821; color: var(--text); border: 1px solid var(--line);
      border-radius: 7px; padding: 6px 10px;
    }}
    .grids {{ display: flex; flex-wrap: wrap; gap: 14px; }}
    .grid-wrap h3 {{ margin: 0 0 6px; font-size: 13px; color: var(--muted); font-weight: 600; }}
    table.arc {{ border-collapse: collapse; }}
    table.arc td {{
      width: 14px; height: 14px; border: 1px solid #111; padding: 0;
    }}
    table.arc.small td {{ width: 10px; height: 10px; }}
    table.arc td.bad {{ outline: 1px solid #fff; outline-offset: -2px; }}
    .pair {{ margin-bottom: 12px; }}
    .text {{
      white-space: pre-wrap; overflow: auto; max-height: 320px;
      background: #10161f; border: 1px solid var(--line); border-radius: 8px;
      padding: 10px; font: 12px/1.45 ui-monospace, SFMono-Regular, Menlo, monospace;
    }}
    .detail {{ padding: 14px; display: grid; gap: 12px; }}
    a {{ color: var(--accent); }}
  </style>
</head>
<body>
  <header>
    <h1 id="title">{title} / Qwen3.8-27B</h1>
    <p class="sub" id="subtitle">{subtitle}</p>
    <div class="cards" id="cards">
      <div class="card hit"><span class="stat">Exact</span><b>{exact}</b></div>
      <div class="card"><span class="stat">Shape</span><b>{shape}</b></div>
      <div class="card"><span class="stat">Cell acc</span><b>{cell}</b></div>
      <div class="card"><span class="stat">Seconds</span><b>{summary.get("elapsed_s") or "—"}</b></div>
      <div class="card"><span class="stat">Gen tok</span><b>{summary.get("completion_tokens") or "—"}</b></div>
      <div class="card"><span class="stat">t/s</span><b>{summary.get("tokens_per_sec") or "—"}</b></div>
    </div>
    <div class="filters">
      <select id="status-filter">
        <option value="all">All items</option>
        <option value="hit">Hits only</option>
        <option value="miss">Misses only</option>
        <option value="shape">Shape match</option>
      </select>
      <button id="prev">Prev</button>
      <button id="next">Next</button>
    </div>
  </header>
  <main>
    <div class="panel" style="overflow:auto">
      <table class="items">
        <thead>
          <tr>
            <th>Task</th><th>Result</th><th>Submission</th><th>Shape</th><th>Cells</th>
            <th>Sec</th><th>Prompt</th><th>Gen</th><th>Tools</th><th>t/s</th>
          </tr>
        </thead>
        <tbody id="rows">
{_static_rows(session.get("items") or [])}
        </tbody>
      </table>
    </div>
    <section class="item detail" id="detail"></section>
  </main>
  <script id="session-data" type="application/json">{payload}</script>
  <script>
{js}
  </script>
</body>
</html>
"""


def write_report(
    payload: dict[str, Any],
    *,
    challenges: dict[str, Any],
    solutions: dict[str, Any],
    output_json: Path,
    source: str | None = None,
) -> dict[str, Path]:
    session = build_session(payload, challenges=challenges, solutions=solutions, source=source)
    stem = output_json.with_suffix("")
    items_path = Path(str(stem) + ".items.json")
    log_path = Path(str(stem) + ".session.log")
    jsonl_path = Path(str(stem) + ".session.jsonl")
    html_path = Path(str(stem) + ".html")
    items_path.write_text(json.dumps(session, indent=2))
    write_session_log(session, log_path, jsonl_path)
    html_path.write_text(render_html(session))
    return {
        "items": items_path,
        "session_log": log_path,
        "session_jsonl": jsonl_path,
        "html": html_path,
    }


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eval_json", nargs="+", type=Path)
    parser.add_argument("--challenges", type=Path, default=DEFAULT_CHALLENGES)
    parser.add_argument("--solutions", type=Path, default=DEFAULT_SOLUTIONS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    challenges = load_json(args.challenges)
    solutions = load_json(args.solutions)
    for eval_json in args.eval_json:
        payload = load_json(eval_json)
        paths = write_report(
            payload,
            challenges=challenges,
            solutions=solutions,
            output_json=eval_json,
            source=str(eval_json),
        )
        print(f"{eval_json}")
        for key, path in paths.items():
            print(f"  {key}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
