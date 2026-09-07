#!/usr/bin/env python3
"""Render the audited W512 source-budget frontier as a static dashboard."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def render(payload: dict) -> str:
    rows = payload["receipt"]["selected_rows"]
    table_rows = "".join(
        "<tr>"
        f"<td>{row['extra_source_budget']}</td>"
        f"<td>{html.escape(', '.join(row['selected_sources']) or 'none')}</td>"
        f"<td>{row['dev15']['official_points']:.3f}/15</td>"
        f"<td>{row['confirm15']['official_points']:.3f}/15</td>"
        f"<td>{row['full30']['official_points']:.3f}/30</td>"
        f"<td>{row['full30']['fully_solved_tasks']}/30</td>"
        f"<td>{row['full30']['query_hits']}/50</td>"
        "</tr>"
        for row in rows
    )
    primary = rows[0]["full30"]
    one = rows[1]["full30"]
    two = rows[2]["full30"]
    one_gain = one["official_points"] - primary["official_points"]
    two_gain = two["official_points"] - primary["official_points"]
    hashes_html = html.escape(json.dumps(payload["hashes"], indent=2, sort_keys=True))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>W512 conjoint verifier · source-budget frontier</title>
<style>
body{{font-family:system-ui,sans-serif;background:#0b1020;color:#e8edf8;margin:0;padding:24px}}
main{{max-width:1120px;margin:auto}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px}}
.card,section{{background:#151d33;border:1px solid #2b385d;border-radius:12px;padding:16px;margin:14px 0}}
.big{{font-size:1.8rem;font-weight:700}} .gain{{color:#73e2a7}} .muted{{color:#9fb0d3}}
table{{width:100%;border-collapse:collapse}} th,td{{text-align:left;border-bottom:1px solid #2b385d;padding:9px}}
code,pre{{overflow-wrap:anywhere;white-space:pre-wrap}}
</style></head><body><main>
<h1>W512 conjoint verifier · source-budget frontier</h1>
<p class="muted">Candidate rankings were frozen without query-output labels.
Source subsets were selected on dev15; confirm15 was opened only for reporting.</p>
<div class="cards">
<div class="card"><div class="muted">Preserved primary</div>
<div class="big">{primary['official_points']:.2f}/30</div>
<div>{primary['fully_solved_tasks']} exact · {primary['query_hits']}/50 hits</div></div>
<div class="card"><div class="muted">+ one source</div>
<div class="big gain">{one['official_points']:.2f}/30</div>
<div>+{one_gain:.2f} points · {one['fully_solved_tasks']} exact</div></div>
<div class="card"><div class="muted">+ two sources</div>
<div class="big gain">{two['official_points']:.2f}/30</div>
<div>+{two_gain:.2f} points · {two['fully_solved_tasks']} exact</div></div>
</div>
<section><h2>Dev-selected frontier</h2><table><thead><tr>
<th>Extra sources</th><th>Selected sources</th><th>Dev</th><th>Confirm</th>
<th>Full30</th><th>Exact</th><th>Query hits</th></tr></thead>
<tbody>{table_rows}</tbody></table></section>
<section><h2>Decision</h2><p>{html.escape(payload['receipt']['decision'])}</p>
<p class="muted">{html.escape(payload['receipt']['deployment_warning'])}</p></section>
<section><h2>Integrity</h2>
<p>Audit: <b>{html.escape(payload['receipt']['status'])}</b> · selection panel <b>dev15</b>
· confirmation labels used for selection: <b>false</b></p>
<p class="muted">Rendered {html.escape(payload['rendered_at'])}</p>
<details><summary>Artifact hashes</summary><pre>{hashes_html}</pre></details></section>
</main></body></html>"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frontier", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-html", type=Path, required=True)
    args = parser.parse_args()

    frontier = load(args.frontier)
    receipt = load(args.receipt)
    if receipt.get("status") != "complete":
        raise ValueError("frontier audit is not complete")
    if receipt.get("confirmation_labels_used_for_selection") is not False:
        raise ValueError("confirmation labels were used for selection")
    if receipt.get("frontier_sha256") != sha256(args.frontier):
        raise ValueError("frontier hash differs from audit receipt")
    if frontier.get("selection_panel") != "dev15":
        raise ValueError("frontier selection panel drift")

    payload = {
        "format_version": 1,
        "protocol": "w512-source-budget-frontier-dashboard-v1",
        "rendered_at": datetime.now(timezone.utc).isoformat(),
        "frontier": frontier,
        "receipt": receipt,
        "hashes": {
            "frontier": sha256(args.frontier),
            "receipt": sha256(args.receipt),
        },
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    args.output_html.write_text(render(payload), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
