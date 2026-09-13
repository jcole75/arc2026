#!/usr/bin/env python3
"""Render the terminal expanded-code mechanism result and its score/time chart."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


DEFAULT_ROOT = Path('/media/jcole75/8T/arc2026-runs/diffusiongemma-code-expanded-arc1eval15-20260913')


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render(root: Path) -> None:
    score_path = root / 'HOST_SCORE.json'
    score = json.loads(score_path.read_text())
    assert score['schema'] == 'diffusiongemma-code-multisample-host-score-v1'
    assert score['sample_count'] == score['task_count'] * score['samples_per_task'] == 3840
    assert score['verification_records_sha256'] == sha256(root / 'VERIFICATION.jsonl')
    assert score['generator_records_sha256'] == sha256(root / 'generation/records.jsonl')
    assert (root / 'generation/COMPLETED').is_file()
    verification = [json.loads(line) for line in (root / 'VERIFICATION.jsonl').read_text().splitlines()]
    assert len(verification) == score['sample_count']
    assert sum(row['training_ok'] for row in verification) == score['training_verified_samples']
    counts = Counter(row.get('error') for row in verification)
    total_minutes = score['generation_seconds'] / 60
    top2 = score['top2_query_hits']
    denominator = score['query_count']

    fig, ax = plt.subplots(figsize=(8.5, 4.0), dpi=140)
    fig.patch.set_facecolor('#f8fbff')
    ax.set_facecolor('#f8fbff')
    ax.plot([0, total_minutes], [0, top2], color='#b4232d', linewidth=3,
            marker='o', markevery=[-1], label=f'Top-2: {top2}/{denominator}')
    ax.set_xlim(0, max(1, total_minutes * 1.05))
    ax.set_ylim(-0.5, max(1, denominator))
    ax.set_xlabel('Minutes since generator start')
    ax.set_ylabel('Correct queries, official-equivalent top-2')
    ax.set_title('Expanded DiffusionGemma code search: score over generation time')
    ax.grid(color='#dbe4ee', linewidth=0.8)
    ax.legend(loc='upper left', frameon=False)
    fig.tight_layout()
    chart = root / 'score_timeline_top2.png'
    fig.savefig(chart)
    plt.close(fig)

    run_id = html.escape(score['run_id'])
    score_hash = sha256(score_path)
    report = f'''<!doctype html><html><body style="font:16px/1.5 Arial,sans-serif;color:#1b2632;max-width:760px;margin:auto;padding:20px">
<h1 style="font-size:24px">DiffusionGemma code search: {top2}/{denominator} top-2 on disjoint ARC-1</h1>
<p style="background:#fee8e8;border-left:5px solid #bb2f3a;padding:14px"><strong>Official-equivalent top-1: {score['top1_query_hits']}/{denominator} · top-2: {top2}/{denominator}</strong><br>15 source-disjoint ARC-1 evaluation tasks, 16 test queries, 256 generated programs per task.</p>
<p><img src="cid:score-chart" alt="Top-2 score remained {top2} of {denominator} across {total_minutes:.1f} minutes of generation" style="width:100%;max-width:720px"></p>
<p>The four-epoch expanded-code adapter produced {score['sample_count']:,} candidates in {total_minutes:.1f} minutes from generator start to completion, excluding Docker launch and terminal host scoring. {score['parseable_samples']:,} parsed as Python transforms, but <strong>{score['training_verified_samples']} passed all visible training pairs</strong>. The first two distinct training-verified outputs would have been selected without query labels; none qualified. Query answers remained on the host.</p>
<p>The host scorer was repaired during this exploratory run after two generated programs each consumed the old 120-second execution timeout. Later candidates had a 20-second sandbox cap, and returnless transforms were rejected statically. The original and corrected verification journals and source-hash recovery receipt are preserved. This operational intervention means the run is a <strong>mechanism diagnostic, not a clean frozen-policy comparison</strong>; it did not create any verified program or top-2 hit.</p>
<p><strong>L4 implication:</strong> With no visible-training fit on this easier disjoint ARC-1 panel, no positive four-L4 points/hour projection is justified for this code adapter. Faster generation alone does not rescue the current sample quality.</p>
<p><strong>Next question:</strong> Does the broader direct-grid adapter produce exact candidates on source-disjoint ARC-1.5 when sampled at the batch size measured on its own prompt lengths? That GH200 batch sweep is the next queued step. Any ARC-2 quality test should include a meaningful search or TTT/AIRV budget only after the easier mechanism gate shows useful candidates.</p>
<p style="font-size:12px;color:#607080">Run: {run_id} · host-score SHA-256: {score_hash} · generation records SHA-256: {score['generator_records_sha256']} · chart SHA-256: {sha256(chart)} · candidate timeouts: {sum(n for err,n in counts.items() if err=='candidate_execution_timeout')} · statically rejected returnless transforms: {counts['missing_return_statement']}</p>
</body></html>'''
    (root / 'REPORT.html').write_text(report)
    print(json.dumps({'run_id': score['run_id'], 'top2': f'{top2}/{denominator}',
                      'report_sha256': sha256(root / 'REPORT.html'),
                      'chart_sha256': sha256(chart)}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-root', type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    render(args.run_root)


if __name__ == '__main__':
    main()
