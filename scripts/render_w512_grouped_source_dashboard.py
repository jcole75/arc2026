#!/usr/bin/env python3
"""Render the frozen W512 grouped-source deployment gate."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", type=Path, required=True)
    parser.add_argument("--promotion", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-html", type=Path, required=True)
    args = parser.parse_args()
    score, promotion = load(args.score), load(args.promotion)
    selected = score["selected"]
    rows = []
    for panel in ("dev15", "confirm15", "full30"):
        primary = selected[panel]["primary_top1"]
        hybrid = selected[panel]["hybrid_top2"]
        rows.append(
            {
                "panel": panel,
                "primary_points": primary["official_points"],
                "hybrid_points": hybrid["official_points"],
                "delta_points": hybrid["official_points"] - primary["official_points"],
                "primary_exact_tasks": primary["fully_solved_tasks"],
                "hybrid_exact_tasks": hybrid["fully_solved_tasks"],
                "hybrid_query_hits": hybrid["query_hits"],
            }
        )
    payload = {
        "format_version": 1,
        "title": "W512 capped-24K additive-coverage gate",
        "status": "promoted" if promotion["promoted"] else "rejected",
        "fixed_formula": score["fixed_formula"],
        "fixed_source_group": score["fixed_source_group"],
        "ranking_frozen_before_solution_access": score["rankings_frozen_before_solution_access"],
        "rows": rows,
        "promotion": promotion,
    }
    args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    tr = "".join(
        "<tr>" + "".join(
            f"<td>{html.escape(str(row[key]))}</td>"
            for key in (
                "panel", "primary_points", "hybrid_points", "delta_points",
                "primary_exact_tasks", "hybrid_exact_tasks", "hybrid_query_hits",
            )
        ) + "</tr>"
        for row in rows
    )
    page = f"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>W512 capped-24K gate</title>
<style>body{{font:16px system-ui;margin:2rem;background:#10141c;color:#eef2f8}}table{{border-collapse:collapse}}th,td{{padding:.55rem .8rem;border:1px solid #526077}}.ok{{color:#75e6a4}}.bad{{color:#ff9a9a}}code{{color:#9dc1ff}}</style></head>
<body><h1>W512 capped-24K additive-coverage gate</h1>
<p class="{'ok' if promotion['promoted'] else 'bad'}">{html.escape(payload['status'].upper())}</p>
<p>Attempt 1 remains the 32K primary. Attempt 2 is selected only from the frozen 1,800-second 24K source group.</p>
<table><thead><tr><th>Panel</th><th>Primary points</th><th>Hybrid points</th><th>Delta</th><th>Primary exact</th><th>Hybrid exact</th><th>Hybrid query hits</th></tr></thead><tbody>{tr}</tbody></table>
<p>Formula: <code>{html.escape(score['fixed_formula'])}</code>; group: <code>{html.escape(score['fixed_source_group'])}</code>.</p>
</body></html>"""
    args.output_html.write_text(page)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
