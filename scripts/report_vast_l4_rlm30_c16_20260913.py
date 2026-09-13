#!/usr/bin/env python3
"""Report the budget-censored physical four-L4 RLM calibration, host scored."""
from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path("/home/jcole75/arc2026")
ARCHIVE = Path("/media/jcole75/8T/arc2026-runs")
L4 = "opencode_rlm30_c16_l4_vast_20260913_v2"
GH = "opencode_rlm27_ctx65k_n30_c16_disjoint_20260913_v4"


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    out = ARCHIVE / L4
    final_path = out / "FINAL_RECEIPT.json"
    stop_path = out / "STOP_RECEIPT.json"
    l4_score_path = ROOT / "eval_out" / L4 / "live_score/LIVE_SCORE.json"
    gh_score_path = ROOT / "eval_out" / GH / "live_score/OFFICIAL_QUERY_SCORE.json"
    l4, gh = load(l4_score_path), load(gh_score_path)
    final, stop = load(final_path), load(stop_path)
    if l4.get("state") != "terminal" or stop.get("status") != "stopped":
        raise SystemExit("host score or provider stop not terminal")
    if final.get("status") != "failed" or "terminal receipt" not in final.get("error", ""):
        raise SystemExit("unexpected runner terminal state")
    if l4.get("full_panel_query_count") != 43 or l4.get("full_panel_task_count") != 30:
        raise SystemExit("unexpected panel size")
    l4_plan = load(ROOT / "eval_out" / L4 / "PLAN.json")
    gh_plan = load(ROOT / "eval_out" / GH / "PLAN.json")
    if l4_plan["challenge_sha256"] != gh_plan["challenge_sha256"]:
        raise SystemExit("panels differ")
    if (out / "REPORT_RECEIPT.json").exists():
        raise SystemExit("refusing to overwrite report")

    fig, ax = plt.subplots(figsize=(9, 4.6), facecolor="#102033")
    ax.set_facecolor("#102033")
    for source, xkey, label, color in (
        (l4, "startup_inclusive_seconds", "Physical 4× L4 c16", "#efab54"),
        (gh, "elapsed_seconds", "GH200 c16, challenge order", "#6ab6ff"),
    ):
        rows = source["curve"]
        x = [0.0] + [float(row[xkey]) / 60 for row in rows]
        y = [0] + [int(row["top2_query_hits"]) for row in rows]
        ax.step(x, y, where="post", linewidth=2.6, color=color, label=label)
    elapsed = float(final["elapsed_seconds"])
    ax.axvline(elapsed / 60, color="#efab54", linestyle="--", alpha=.7)
    ax.set_xlim(0, 62)
    ax.set_ylim(0, 9)
    ax.set_xlabel("Startup-inclusive wall-clock minutes", color="#edf4fb")
    ax.set_ylabel("Correct top-2 test outputs / 43", color="#edf4fb")
    ax.grid(alpha=.19, color="white")
    ax.tick_params(colors="#c3d4e2")
    for spine in ax.spines.values():
        spine.set_color("#60768a")
    leg = ax.legend(facecolor="#173247", edgecolor="#60768a")
    for label in leg.get_texts():
        label.set_color("#edf4fb")
    fig.tight_layout()
    chart = out / "score_timeline_top2.png"
    fig.savefig(chart, dpi=155, facecolor=fig.get_facecolor())
    plt.close(fig)

    current = l4["current"]
    hits = int(current["top2_query_hits"])
    tasks = int(current["completed_tasks"])
    same_clock_gh = max((int(row["top2_query_hits"]) for row in gh["curve"]
                         if float(row["elapsed_seconds"]) <= elapsed), default=0)
    body = (
        "<h1>Physical four-L4 OpenCode RLM calibration</h1>"
        f'<p class="score">Host-scored official-equivalent top-2: {hits}/43 = {100*hits/43:.1f}%</p>'
        f"<p>{tasks}/30 task groups completed in {elapsed/60:.1f} charged minutes. "
        "This run was <strong>budget-censored</strong>: its one-hour deadline stopped the "
        "runner before it published a terminal receipt. The exact Vast instance was "
        "confirmed stopped. All 43 query outputs remain in the denominator; this is "
        "host-side public-evaluation scoring, not a Kaggle leaderboard score.</p>"
        '<img src="cid:score-chart" alt="Top-2 output hits over wall-clock time">'
        "<h2>What the comparison says</h2>"
        f"<p>The matched GH200 c16 challenge-order run had {same_clock_gh}/43 hits "
        "at the same clock. The only task completed on L4, 38007db0, took about "
        "2,475 task seconds there versus 588 on GH200 (4.21×). Both returned two "
        "correct query outputs. One paired task cannot establish a general runtime "
        "conversion or predict 30-task throughput.</p>"
        "<p>This four-L4 run used the actual four-way 27B tensor-parallel setup, "
        "16 task workers and work-conserving admission. It is more representative "
        "of Kaggle L4x4 than partitioning the GH200 into MIG devices. The current "
        "GH200 visible-SJF arm is still running and is excluded from this terminal comparison.</p>"
        "<h2>Measurement limit</h2>"
        "<p>The model ran and the host scorer observed a valid completed task, "
        "but the runner terminal contract failed at the hard deadline; the result "
        "is a censored speed observation, not a completed 30-task quality evaluation. "
        "The archive sync reported rsync code 24 because a temporary file changed "
        "during live capture. The completed task's records and submission were preserved.</p>"
        f'<p class="muted">Run ID: {html.escape(L4)}. Query labels stayed with the host scorer.</p>'
    )
    style = ('body{font:16px/1.5 system-ui;background:#102033;color:#edf4fb;max-width:880px;'
             'margin:24px auto;padding:0 18px}h1{font-size:25px}.score{background:#47341f;'
             'border-left:6px solid #efab54;padding:15px 20px;font-size:25px;font-weight:bold}'
             '.muted{color:#b6c8d9}img{max-width:100%;border:1px solid #53677a}')
    email_html = ('<!doctype html><html><head><meta charset="utf-8"><title>L4 RLM30 result</title>'
                  '<style>' + style + '</style></head><body>' + body + '</body></html>')
    (out / "EMAIL.html").write_text(email_html)
    (out / "REPORT.html").write_text(email_html.replace("cid:score-chart", "score_timeline_top2.png"))
    receipt = {
        "run_id": L4, "status": "budget_censored_runner_terminal_missing",
        "instance_status": "stopped", "elapsed_seconds": elapsed,
        "completed_task_groups": tasks, "top2_hits": hits, "query_count": 43,
        "same_clock_gh200_hits": same_clock_gh,
        "challenge_sha256": l4_plan["challenge_sha256"],
        "host_score_sha256": digest(l4_score_path), "final_sha256": digest(final_path),
        "provider_stop_sha256": digest(stop_path), "chart_sha256": digest(chart),
        "html_sha256": digest(out / "EMAIL.html"),
    }
    (out / "REPORT_RECEIPT.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
