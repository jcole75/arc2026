#!/usr/bin/env python3
"""Render the completed direct-grid ARC-1.5 mechanism run and score curve."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


DEFAULT_ROOT = Path('/media/jcole75/8T/arc2026-runs/diffusiongemma-direct-arc15-multisample256-20260913')
PANEL = Path('/home/jcole75/arc2026/eval_out/diffusiongemma_direct_arc15_canvas15_20260913/PANEL.json')


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render(root: Path) -> dict:
    score_path = root / 'HOST_FINAL_SCORE.json'
    score = json.loads(score_path.read_text())
    plan = json.loads((root / 'PLAN.json').read_text())
    assert score['run_id'] == plan['run_id']
    assert score['status'] == 'completed'
    assert score['samples_seen'] == plan['planned_samples'] == 3840
    assert score['query_denominator'] == plan['query_count'] == 15
    assert score['task_ids'] == plan['task_ids']
    assert score['records_sha256'] == sha(root / 'records.jsonl')
    assert plan['panel_sha256'] == sha(PANEL)
    curve = score['curve']
    assert curve and curve[0]['samples_seen'] == 0
    assert curve[-1]['samples_seen'] == 3840
    assert curve[-1]['top2_query_hits'] == score['top2_query_hits']
    assert all(a['elapsed_seconds_since_generator_start'] <= b['elapsed_seconds_since_generator_start']
               for a, b in zip(curve, curve[1:]))

    minutes = [p['elapsed_seconds_since_generator_start'] / 60 for p in curve]
    top1 = [p['top1_query_hits'] for p in curve]
    top2 = [p['top2_query_hits'] for p in curve]
    top2_final = score['top2_query_hits']
    oracle = score['oracle_query_hits_diagnostic']
    total_min = minutes[-1]

    fig, ax = plt.subplots(figsize=(8.5, 4.1), dpi=140)
    fig.patch.set_facecolor('#f8fbff')
    ax.set_facecolor('#f8fbff')
    ax.step(minutes, top2, where='post', color='#b4232d' if top2_final == 0 else '#087b57',
            linewidth=3, label=f'Selected top-2: {top2_final}/15')
    ax.step(minutes, top1, where='post', color='#4562a3', linewidth=1.7,
            alpha=0.85, label=f'Selected top-1: {score["top1_query_hits"]}/15')
    ax.scatter([total_min], [top2_final], s=85,
               color='#b4232d' if top2_final == 0 else '#087b57', zorder=5)
    ax.set_xlim(0, max(1, total_min * 1.04))
    ax.set_ylim(-0.3, 15.5)
    ax.set_xlabel('Minutes since generator start')
    ax.set_ylabel('Exact ARC-1.5 queries (15-task denominator)')
    ax.set_title('Direct-grid DiffusionGemma: selected top-2 score over time')
    ax.grid(color='#dbe4ee', linewidth=0.8)
    ax.legend(loc='upper left', frameon=False)
    fig.tight_layout()
    chart = root / 'score_timeline_top2.png'
    fig.savefig(chart)
    plt.close(fig)

    message = (
        'This source-disjoint ARC-1.5 mechanism test produced no exact candidate. The current '
        'direct-grid adapter does not justify an ARC-2 or four-L4 points/hour projection.'
        if oracle == 0 else
        'Exact candidates appeared, but the selected score must be compared with the oracle and '
        'generator time before projecting four-L4 points/hour; no physical-L4 calibration exists for this arm.'
    )
    score_hash = sha(score_path)
    report = f'''<!doctype html><html><body style="font:16px/1.5 Arial,sans-serif;color:#1b2632;max-width:760px;margin:auto;padding:20px">
<h1 style="font-size:24px">DiffusionGemma direct-grid ARC-1.5: {top2_final}/15 selected top-2</h1>
<p style="background:#fee8e8;border-left:5px solid #bb2f3a;padding:14px"><strong>Selected exact top-1: {score['top1_query_hits']}/15 · top-2: {top2_final}/15 · sampled oracle: {oracle}/15</strong><br>15 source-disjoint ARC-1.5 tasks, one query each; 256 raw generations per task. This is not an ARC-2 or competition score.</p>
<p><img src="cid:score-chart" alt="Selected top-2 ARC-1.5 score over {total_min:.1f} generator minutes" style="width:100%;max-width:720px"></p>
<p>The four-epoch direct adapter drew {score['samples_seen']:,} samples in {total_min:.1f} minutes from generator start, excluding container launch and host scoring. It used batch 12, selected by a separate short/long-prompt throughput sweep. Two distinct parsed grids per task were selected by frequency and first occurrence without query labels. Oracle-at-256 is a host-only diagnostic, not the submitted top-2 score.</p>
<p><strong>Four-L4 implication:</strong> {html.escape(message)}</p>
<p><strong>Next question:</strong> Can this checkpoint reconstruct 15 short episodes it saw during training? That host-scored in-sample diagnostic is queued immediately after this run. A separate queued benchmark will then measure training microbatch sizes 1/2/4 for an EOS-filled full-canvas-loss correction before any retraining. Keep the ARC-2 no-TTT smoke paused.</p>
<p style="font-size:12px;color:#607080">Run: {html.escape(score['run_id'])} · host score SHA-256: {score_hash} · records SHA-256: {score['records_sha256']} · chart SHA-256: {sha(chart)} · panel SHA-256: {plan['panel_sha256']}</p>
</body></html>'''
    report_path = root / 'REPORT.html'
    report_path.write_text(report)
    result = {'run_id': score['run_id'], 'top2_query_hits': top2_final,
              'oracle_query_hits': oracle, 'query_denominator': 15,
              'generator_minutes': total_min, 'score_sha256': score_hash,
              'report_sha256': sha(report_path), 'chart_sha256': sha(chart)}
    (root / 'REPORT_RECEIPT.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-root', type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    print(json.dumps(render(args.run_root), indent=2))


if __name__ == '__main__':
    main()
