#!/usr/bin/env python3
"""Build a host-scored HTML report only after challenge-order original terminates."""
from __future__ import annotations

import difflib
import hashlib
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


ROOT = Path('/home/jcole75/arc2026')
ARCHIVE = Path('/media/jcole75/8T/arc2026-runs')
CURRENT = 'opencode_original_n30_challengeorder_20260913'
SJF = 'opencode_original_n30_disjoint_seed20260913_20260913'
RLM = 'opencode_rlm27_ctx65k_n30_c15_disjoint_seed20260912_20260912'


def read(path: Path):
    return json.loads(path.read_text())


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(run_id: str) -> dict:
    return read(ROOT / 'eval_out' / run_id / 'live_score/OFFICIAL_QUERY_SCORE.json')


def clean_command(run_id: str) -> list[str]:
    command = read(ARCHIVE / run_id / 'original/command.json')
    return [str(value).replace('/lambda/nfs/east-3/arc2026-drm/runs/' + run_id, '<RUN>')
            for value in command]


def main() -> None:
    out = ARCHIVE / CURRENT
    if not (out / 'TERMINAL').is_file():
        raise SystemExit('refusing nonterminal report')
    current, sjf, rlm = score(CURRENT), score(SJF), score(RLM)
    if not (current.get('run_terminal') and current.get('submission_consistent_with_records')
            and current.get('current', {}).get('terminal')):
        raise SystemExit('refusing incomplete host score')
    plans = [read(ROOT / 'eval_out' / run_id / 'PLAN.json') for run_id in (CURRENT, SJF, RLM)]
    if len({p['challenge_sha256'] for p in plans}) != 1:
        raise SystemExit('panel hash differs')
    if any(p['query_count'] != 43 or p['task_count'] != 30 for p in plans):
        raise SystemExit('panel cardinality differs')
    actual, baseline = clean_command(CURRENT), clean_command(SJF)
    if baseline[-2:] != ['--job-order', 'visible-sjf'] or actual != baseline[:-2]:
        diff = '\n'.join(difflib.unified_diff(baseline, actual))
        raise SystemExit('solver command differs beyond job order: ' + diff[:500])
    admission_path = ROOT / 'eval_out' / CURRENT / 'live_score/ADMISSION_STATE.json'
    admission = read(admission_path)
    if admission.get('run_id') != CURRENT or not admission.get('terminal'):
        raise SystemExit('admission observer has not finalized')
    telemetry_path = ROOT / 'eval_out' / CURRENT / 'RUNTIME_TELEMETRY_SUMMARY.json'
    telemetry = read(telemetry_path) if telemetry_path.is_file() else None
    if (out / 'REPORT_RECEIPT.json').exists():
        raise SystemExit('refusing to replace prior report')
    fig, ax = plt.subplots(figsize=(9, 4.6), facecolor='#102033')
    ax.set_facecolor('#102033')
    for ledger, label, color, width in (
        (rlm, 'RLM c15 · challenge order', '#6ab6ff', 1.8),
        (sjf, 'Original c15 · visible SJF', '#9aaabe', 2.1),
        (current, 'Original c15 · challenge order', '#49d5a0', 3.2),
    ):
        curve = ledger['curve']
        x = [0.0] + [float(point['elapsed_seconds']) / 60 for point in curve]
        y = [0] + [int(point['top2_query_hits']) for point in curve]
        ax.step(x, y, where='post', label=label, color=color, linewidth=width)
    ax.set_xlabel('Startup-inclusive GH200 minutes', color='#edf4fb')
    ax.set_ylabel('Correct top-2 test outputs / 43', color='#edf4fb')
    ax.set_xlim(0, max(float(ledger['current']['elapsed_seconds']) / 60 for ledger in (current, sjf, rlm)) + 2)
    ax.set_ylim(0, 15)
    ax.grid(alpha=.19, color='white')
    ax.tick_params(colors='#c3d4e2')
    for spine in ax.spines.values(): spine.set_color('#60768a')
    legend = ax.legend(facecolor='#173247', edgecolor='#60768a')
    for text in legend.get_texts(): text.set_color('#edf4fb')
    fig.tight_layout()
    chart = out / 'score_timeline_top2.png'
    fig.savefig(chart, dpi=155, facecolor=fig.get_facecolor())
    plt.close(fig)
    final = current['current']
    hits = int(final['top2_query_hits'])
    elapsed = float(final['elapsed_seconds'])
    natural = final['terminal_status'] == 'natural_complete'
    starts = admission['starts']
    complete = admission['completed_first_seen']
    first_worker_start = min(starts.values())
    queued_obs = [row for row in admission['observations']
                  if row['observed_unix'] >= first_worker_start
                  and row.get('queued', 0) > 0]
    full_slots = sum(row.get('active') == 15 for row in queued_obs)
    telemetry_html = (
        f"<p>Read-only telemetry covered {telemetry['observed_span_seconds']/60:.1f} of "
        f"{elapsed/60:.1f} run minutes: median sampled GPU utilization "
        f"{telemetry['gpu_utilization_percent']['median']:.0f}%, median KV usage "
        f"{100*telemetry['kv_cache_usage_fraction']['median']:.1f}%, "
        f"preemptions {telemetry['vllm_preemptions_total_first_last'][-1]:.0f}. "
        "These are sampled, server-wide measurements, not per-task GPU occupancy.</p>"
        if telemetry and telemetry.get('kv_cache_usage_fraction') else
        '<p>GPU telemetry summary was unavailable at report time.</p>'
    )
    summary = (
        f'<p class="score">Official-equivalent top-2: {hits}/43 = {100*hits/43:.1f}%</p>'
        f'<p>{len(complete)}/30 task groups recorded; {"natural completion" if natural else "budget-censored"} '
        f'in {elapsed/60:.1f} startup-inclusive GH200 minutes at concurrency 15. '
        'All 43 outputs remain in the denominator. This is host-side public-evaluation scoring, '
        'not a Kaggle leaderboard score.</p>'
    )
    comparison = (
        f'<p>The matched original visible-SJF run scored {sjf["current"]["top2_query_hits"]}/43 '
        f'in {sjf["current"]["elapsed_seconds"]/60:.1f} minutes. Its command differs only by '
        '<code>--job-order visible-sjf</code>; the current run uses challenge order. '
        f'The RLM c15 challenge-order comparator scored {rlm["current"]["top2_query_hits"]}/43 '
        f'in {rlm["current"]["elapsed_seconds"]/60:.1f} minutes, but completed only '
        f'{rlm["current"]["complete_tasks"]} groups before its budget. '
        'Compare the curves at equal charged time; these are repeated runs on one exposed panel.</p>'
    )
    body = (
        '<h1>Original OpenCode · challenge-order disjoint30 control</h1>' + summary +
        '<img src="cid:score-chart" alt="Official top-2 output hits over startup-inclusive time">' +
        '<h2>Matched score and admission</h2>' + comparison +
        f'<p>{len(starts)}/30 groups admitted. After the first worker started, '
        'while tasks remained queued, all 15 worker slots '
        f'were occupied in {full_slots}/{len(queued_obs)} sampled admission observations. '
        'This measures worker admission, not GPU utilization.</p>' + telemetry_html +
        '<h2>Four-L4 implication</h2><p>The GH200 curve still cannot be converted into '
        'four-L4 points/hour. The earlier physical c8 run used a different context and '
        'panel and scored 1/40 after about 56 minutes; it is evidence of a major '
        'deployment gap, not a scalar conversion factor. A same-policy physical L4 '
        'measurement remains necessary.</p>' +
        '<h2>Next question</h2><p>The queued RLM c16 challenge-order run will measure '
        'whether one extra worker improves saved points per hour. Its queued visible-SJF '
        'successor will isolate admission order within RLM at c16. A positive GH200 '
        'result still needs the fixed random15 quality gate, a separate confirmation15 '
        'and a real four-L4 run.</p>' +
        f'<p class="muted">Run ID: {html.escape(CURRENT)}. Challenge inputs alone were '
        'staged on the GH200; query answers were scored on the workstation.</p>'
    )
    style = ('body{font:16px/1.5 system-ui;background:#102033;color:#edf4fb;max-width:880px;'
             'margin:24px auto;padding:0 18px}h1{font-size:25px}.score{background:#173c42;'
             'border-left:6px solid #49d5a0;padding:15px 20px;font-size:25px;font-weight:bold}'
             '.muted{color:#b6c8d9}img{max-width:100%;border:1px solid #53677a}'
             'a{color:#8cd5ff}')
    email_html = '<!doctype html><html><head><meta charset="utf-8"><title>Original challenge-order disjoint30 result</title><style>' + style + '</style></head><body>' + body + '</body></html>'
    (out / 'EMAIL.html').write_text(email_html)
    (out / 'REPORT.html').write_text(email_html.replace('cid:score-chart', 'score_timeline_top2.png'))
    receipt = {
        'run_id': CURRENT, 'challenge_sha256': plans[0]['challenge_sha256'],
        'terminal_status': final['terminal_status'], 'elapsed_seconds': elapsed,
        'query_count': 43, 'top2_hits': hits,
        'command_diff_only_job_order': True,
        'score_sha256': sha(ROOT / 'eval_out' / CURRENT / 'live_score/OFFICIAL_QUERY_SCORE.json'),
        'admission_sha256': sha(admission_path),
        'chart_sha256': sha(chart), 'html_sha256': sha(out / 'EMAIL.html'),
        'telemetry_sha256': sha(telemetry_path) if telemetry else None,
    }
    (out / 'REPORT_RECEIPT.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
