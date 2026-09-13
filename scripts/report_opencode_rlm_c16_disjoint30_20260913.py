#!/usr/bin/env python3
"""Render the terminal, host-scored RLM c16 disjoint30 calibration report."""
from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path("/home/jcole75/arc2026")
ARCHIVE = Path("/media/jcole75/8T/arc2026-runs")
CURRENT = "opencode_rlm27_ctx65k_n30_c16_disjoint_20260913_v4"
BASELINE = "opencode_rlm27_ctx65k_n30_c15_disjoint_seed20260912_20260912"
ORIGINAL = "opencode_original_n30_challengeorder_20260913"


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(run_id: str) -> dict:
    return read(ROOT / "eval_out" / run_id / "live_score/OFFICIAL_QUERY_SCORE.json")


def at_clock(ledger: dict, seconds: float) -> int:
    return max((int(row["top2_query_hits"]) for row in ledger["curve"]
                if float(row["elapsed_seconds"]) <= seconds), default=0)


def telemetry_summary(path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows = [row for row in rows if row.get("status") == "live"
            and isinstance(row.get("metrics", {}).get("vllm:num_requests_running"), (int, float))]
    if not rows:
        return {"sample_count": 0}
    def median(values):
        return round(statistics.median(values), 2) if values else None
    decode = [row["interval_generation_tokens_per_second"] for row in rows
              if isinstance(row.get("interval_generation_tokens_per_second"), (int, float))]
    running = [row["metrics"]["vllm:num_requests_running"] for row in rows]
    kv = [100 * row["metrics"]["vllm:kv_cache_usage_perc"] for row in rows
          if isinstance(row["metrics"].get("vllm:kv_cache_usage_perc"), (int, float))]
    gpu = []
    for row in rows:
        try:
            gpu.append(statistics.mean(float(part.split(",")[0])
                                       for part in row["gpu_utilization_memory_csv"].splitlines()))
        except (KeyError, ValueError, ZeroDivisionError):
            pass
    return {
        "sample_count": len(rows),
        "span_seconds": round(rows[-1]["observed_unix"] - rows[0]["observed_unix"], 2),
        "median_generation_tokens_per_second": median(decode),
        "median_running_requests": median(running),
        "median_kv_percent": median(kv),
        "median_gpu_utilization_percent": median(gpu),
        "last_preemptions": rows[-1]["metrics"].get("vllm:num_preemptions_total"),
    }


def main() -> None:
    out = ARCHIVE / CURRENT
    if not (out / "TERMINAL").is_file():
        raise SystemExit("refusing report before archived TERMINAL")
    ledger, baseline, original = (score(run_id) for run_id in (CURRENT, BASELINE, ORIGINAL))
    final = ledger.get("current") or {}
    if not (ledger.get("run_terminal") and ledger.get("submission_consistent_with_records")
            and final.get("terminal")):
        raise SystemExit("refusing unverified terminal host score")
    if any(x.get("query_count") != 43 or x.get("task_count") != 30
           for x in (ledger, baseline, original)):
        raise SystemExit("panel cardinality differs")
    plans = [read(ROOT / "eval_out" / run_id / "PLAN.json")
             for run_id in (CURRENT, BASELINE, ORIGINAL)]
    if len({plan["challenge_sha256"] for plan in plans}) != 1:
        raise SystemExit("challenge hashes differ")
    admission_path = ROOT / "eval_out" / CURRENT / "live_score/ADMISSION_STATE.json"
    admission = read(admission_path)
    if admission.get("run_id") != CURRENT or not admission.get("terminal"):
        raise SystemExit("admission observer has not finalized")
    telemetry_path = ROOT / "eval_out" / CURRENT / "RUNTIME_TELEMETRY.jsonl"
    telemetry = telemetry_summary(telemetry_path)
    if (out / "REPORT_RECEIPT.json").exists():
        raise SystemExit("refusing to overwrite a prior report")

    fig, ax = plt.subplots(figsize=(9, 4.6), facecolor="#102033")
    ax.set_facecolor("#102033")
    for source, label, color, width in (
        (original, "Original c15 · challenge order", "#a4b4c4", 1.8),
        (baseline, "RLM c15 · challenge order", "#6ab6ff", 2.0),
        (ledger, "RLM c16 · challenge order", "#49d5a0", 3.2),
    ):
        x = [0.0] + [float(row["elapsed_seconds"]) / 60 for row in source["curve"]]
        y = [0] + [int(row["top2_query_hits"]) for row in source["curve"]]
        ax.step(x, y, where="post", label=label, color=color, linewidth=width)
    ax.set_xlabel("Startup-inclusive GH200 minutes", color="#edf4fb")
    ax.set_ylabel("Correct top-2 test outputs / 43", color="#edf4fb")
    ax.set_xlim(0, max(float(x["current"]["elapsed_seconds"]) for x in (ledger, baseline, original)) / 60 + 2)
    ax.set_ylim(0, max(15, int(final["top2_query_hits"]) + 2))
    ax.grid(alpha=.19, color="white")
    ax.tick_params(colors="#c3d4e2")
    for spine in ax.spines.values():
        spine.set_color("#60768a")
    legend = ax.legend(facecolor="#173247", edgecolor="#60768a")
    for label in legend.get_texts():
        label.set_color("#edf4fb")
    fig.tight_layout()
    chart = out / "score_timeline_top2.png"
    fig.savefig(chart, dpi=155, facecolor=fig.get_facecolor())
    plt.close(fig)

    elapsed = float(final["elapsed_seconds"])
    hits = int(final["top2_query_hits"])
    starts = admission["starts"]
    complete = admission["completed_first_seen"]
    first_start = min(starts.values())
    queued = [row for row in admission["observations"]
              if row["observed_unix"] >= first_start and row.get("queued", 0) > 0]
    full = sum(row.get("active") == 16 for row in queued)
    status = html.escape(str(final["terminal_status"]))
    baseline_hits = at_clock(baseline, elapsed)
    original_hits = at_clock(original, elapsed)
    body = (
        "<h1>RLM c16 · GH200 disjoint30</h1>"
        f'<p class="score">Official-equivalent top-2: {hits}/43 = {100 * hits / 43:.1f}%</p>'
        f"<p>{len(complete)}/30 task groups recorded; {status} in {elapsed / 60:.1f} "
        "startup-inclusive minutes. All 43 outputs stay in the denominator. "
        "This is host-side public-evaluation scoring, not a Kaggle leaderboard score.</p>"
        '<img src="cid:score-chart" alt="Top-2 output hits over startup-inclusive time">'
        "<h2>Matched comparisons</h2>"
        f"<p>At this run's charged endpoint, c15 RLM had {baseline_hits}/43 and "
        f"original c15 challenge-order OpenCode had {original_hits}/43. "
        f"The c15 RLM terminal result was {baseline['current']['top2_query_hits']}/43 "
        f"at {baseline['current']['elapsed_seconds'] / 60:.1f} minutes. "
        "These repeated runs on one exposed panel do not isolate stochastic variance.</p>"
        f"<p>{len(starts)}/30 groups admitted. During {len(queued)} observations after the "
        f"first worker started while jobs remained queued, all 16 worker slots were "
        f"occupied in {full} observations. This is worker admission, not GPU occupancy.</p>"
        f"<p>Read-only server telemetry covered {telemetry.get('span_seconds', 0) / 60:.1f} "
        f"minutes across {telemetry['sample_count']} samples: median sampled generation "
        f"{telemetry.get('median_generation_tokens_per_second')} tokens/s, "
        f"{telemetry.get('median_running_requests')} model requests, "
        f"KV {telemetry.get('median_kv_percent')}%, GPU utilization "
        f"{telemetry.get('median_gpu_utilization_percent')}%, "
        f"last preemption counter {telemetry.get('last_preemptions')}. "
        "These are server-wide sampled values.</p>"
        "<h2>Four-L4 implication</h2>"
        "<p>The concurrently running physical four-L4 c16 retry must be scored "
        "and timed before an end-to-end points/hour conversion can be claimed. "
        "Its first attempt failed before model inference and is excluded as a quality result.</p>"
        "<h2>Next question</h2>"
        "<p>The queued c16 RLM visible-SJF arm tests whether task admission order "
        "changes points per hour at the same concurrency. Any promotion still needs "
        "the random15 quality gate, separate confirmation15 and physical-L4 evidence.</p>"
        f'<p class="muted">Run ID: {html.escape(CURRENT)}. Query answers stayed on the host scorer.</p>'
    )
    style = ('body{font:16px/1.5 system-ui;background:#102033;color:#edf4fb;max-width:880px;'
             'margin:24px auto;padding:0 18px}h1{font-size:25px}.score{background:#173c42;'
             'border-left:6px solid #49d5a0;padding:15px 20px;font-size:25px;font-weight:bold}'
             '.muted{color:#b6c8d9}img{max-width:100%;border:1px solid #53677a}')
    email_html = ('<!doctype html><html><head><meta charset="utf-8">'
                  '<title>RLM c16 disjoint30 result</title><style>' + style +
                  '</style></head><body>' + body + '</body></html>')
    (out / "EMAIL.html").write_text(email_html)
    (out / "REPORT.html").write_text(email_html.replace("cid:score-chart", "score_timeline_top2.png"))
    receipt = {
        "run_id": CURRENT, "challenge_sha256": plans[0]["challenge_sha256"],
        "terminal_status": final["terminal_status"], "elapsed_seconds": elapsed,
        "completed_task_groups": len(complete), "top2_hits": hits, "query_count": 43,
        "same_clock_c15_rlm_hits": baseline_hits, "same_clock_original_hits": original_hits,
        "queued_observations": len(queued), "full_slot_observations": full,
        "score_sha256": sha(ROOT / "eval_out" / CURRENT / "live_score/OFFICIAL_QUERY_SCORE.json"),
        "admission_sha256": sha(admission_path), "telemetry_sha256": sha(telemetry_path),
        "chart_sha256": sha(chart), "html_sha256": sha(out / "EMAIL.html"),
        "telemetry_summary": telemetry,
    }
    (out / "REPORT_RECEIPT.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
