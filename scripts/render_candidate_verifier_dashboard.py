#!/usr/bin/env python3
"""Render an immutable static dashboard for the candidate verifier gate."""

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


def fmt(value: object) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def render_html(payload: dict) -> str:
    selected = payload["score"]["selected"]
    oracle = payload["score"]["candidate_bank_oracle"]
    diagnostics = payload["score"]["ranking_diagnostics"]
    source_rows = "".join(
        "<tr>"
        f"<td>{html.escape(name)}</td>"
        f"<td>{fmt(row['official_top1_points'])}</td>"
        f"<td>{fmt(row['official_top2_points'])}</td>"
        f"<td>{row['candidate_queries']}/{row['query_count']}</td>"
        "</tr>"
        for name, row in payload["score"]["source_controls"].items()
    )
    task_rows = "".join(
        "<tr>"
        f"<td>{html.escape(row['task_id'])}</td>"
        f"<td>{fmt(row['top1_points'])}</td>"
        f"<td>{fmt(row['top2_points'])}</td>"
        f"<td>{row['query_top1']}</td>"
        f"<td>{row['query_top2']}</td>"
        "</tr>"
        for row in selected["tasks"]
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>W512 candidate verifier · independent8</title>
<style>
body{{font-family:system-ui,sans-serif;background:#0b1020;color:#e8edf8;margin:0;padding:24px}}
main{{max-width:1100px;margin:auto}} .cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}}
.card,section{{background:#151d33;border:1px solid #2b385d;border-radius:12px;padding:16px;margin:14px 0}}
.big{{font-size:1.8rem;font-weight:700}} .muted{{color:#9fb0d3}} table{{width:100%;border-collapse:collapse}}
th,td{{text-align:left;border-bottom:1px solid #2b385d;padding:8px}} code{{overflow-wrap:anywhere}}
</style></head><body><main>
<h1>W512 conjoint candidate verifier · independent8</h1>
<p class="muted">Candidate ordering was frozen without query-output labels. Independent scoring occurred only after the ranking receipt was sealed.</p>
<div class="cards">
<div class="card"><div class="muted">Verifier top-1</div><div class="big">{fmt(selected['official_top1_points'])}/8</div></div>
<div class="card"><div class="muted">Verifier top-2</div><div class="big">{fmt(selected['official_top2_points'])}/8</div></div>
<div class="card"><div class="muted">Candidate-bank oracle</div><div class="big">{fmt(oracle['official_top2_points'])}/8</div></div>
<div class="card"><div class="muted">Selection accuracy</div><div class="big">{fmt(diagnostics['top1_selection_accuracy'])}</div><div class="muted">{diagnostics['discriminating_queries']} discriminating queries</div></div>
</div>
<section><h2>Source controls</h2><table><thead><tr><th>Source</th><th>Top-1</th><th>Top-2</th><th>Coverage</th></tr></thead><tbody>{source_rows}</tbody></table></section>
<section><h2>Verifier task results</h2><table><thead><tr><th>Task</th><th>Top-1 points</th><th>Top-2 points</th><th>Query top-1</th><th>Query top-2</th></tr></thead><tbody>{task_rows}</tbody></table></section>
<section><h2>Protocol receipts</h2>
<p>Ranking receipt: <b>{html.escape(payload['receipt']['status'])}</b></p>
<p>Checkpoint audit: <b>{html.escape(payload['training_audit']['status'])}</b>; trained step {payload['training_audit']['fresh_stage_step']}; inherited generator/support tensors bit-identical: {payload['training_audit']['generator_and_support_bit_identical']}</p>
<p class="muted">Updated {html.escape(payload['rendered_at'])}</p>
<details><summary>Artifact hashes</summary><pre>{html.escape(json.dumps(payload['artifact_sha256'], indent=2, sort_keys=True))}</pre></details>
</section></main></body></html>"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--details", type=Path, required=True)
    parser.add_argument("--training-audit", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-html", type=Path, required=True)
    args = parser.parse_args()

    score = load(args.score)
    receipt = load(args.receipt)
    details = load(args.details)
    training_audit = load(args.training_audit)
    if score.get("ranking_frozen_before_solution_access") is not True:
        raise ValueError("score lacks frozen-ranking proof")
    if receipt.get("status") != "ranking_frozen_without_query_labels":
        raise ValueError("ranking receipt is not terminal")
    if receipt.get("ranking_details_sha256") != sha256(args.details):
        raise ValueError("ranking details hash differs from receipt")
    if details.get("selection_used_solution_labels") is not False:
        raise ValueError("ranking details are not explicitly label-safe")
    if training_audit.get("status") != "pass":
        raise ValueError("training checkpoint audit did not pass")

    payload = {
        "format_version": 1,
        "protocol": "w512-candidate-verifier-independent8-dashboard-v1",
        "rendered_at": datetime.now(timezone.utc).isoformat(),
        "score": score,
        "receipt": receipt,
        "training_audit": training_audit,
        "artifact_sha256": {
            "score": sha256(args.score),
            "receipt": sha256(args.receipt),
            "details": sha256(args.details),
            "training_audit": sha256(args.training_audit),
        },
    }
    args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    args.output_html.write_text(render_html(payload), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
