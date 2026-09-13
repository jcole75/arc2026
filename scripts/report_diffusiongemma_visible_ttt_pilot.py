#!/usr/bin/env python3
"""Render the terminal paired TTT mechanism result with a score-time chart."""

from __future__ import annotations

import hashlib
from html import escape
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from diagnose_diffusiongemma_visible_ttt_shapes import diagnose


ROOT = Path('/media/jcole75/8T/arc2026-runs/diffusiongemma-visible-ttt-paired3-20260913')


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    score_path = ROOT / 'HOST_FINAL_SCORE.json'
    assert score_path.is_file() and (ROOT / 'WATCH_TERMINAL').is_file()
    assert not (ROOT / 'REPORT_RECEIPT.json').exists()
    score = json.loads(score_path.read_text())
    plan = json.loads((ROOT / 'PLAN.json').read_text())
    assert score['schema'] == 'diffusiongemma-visible-ttt-paired-host-v1'
    assert score['run_id'] == plan['run_id'] and score['partial'] is False
    assert score['plan_sha256'] == sha(ROOT / 'PLAN.json')
    baseline, adapted = (score['arms'][name] for name in ('baseline', 'ttt512'))
    assert baseline['samples'] == adapted['samples'] == 768
    assert all(arm['query_denominator'] == 3 for arm in (baseline, adapted))
    started = float((ROOT / 'generation/STARTED').read_text())
    completed = float((ROOT / 'generation/COMPLETED').read_text())
    wall = completed - started
    assert wall > 0
    shape = diagnose(ROOT, ROOT / 'generation')
    assert len(shape['items']) == 6
    shape_path = ROOT / 'SHAPE_DIAGNOSTIC.json'
    shape_path.write_text(json.dumps(shape, indent=2) + '\n')

    fig, ax = plt.subplots(figsize=(8.2, 3.8), dpi=150)
    fig.patch.set_facecolor('#101a29')
    ax.set_facecolor('#172338')
    for name, color, label in (('baseline', '#42d392', 'Baseline'),
                               ('ttt512', '#7dd3fc', 'Visible-pair TTT, 512 updates')):
        points = score['arms'][name]['curve']
        x = [row['elapsed_seconds'] / 60 for row in points]
        y = [row['top2_query_hits'] for row in points]
        if points and points[-1]['elapsed_seconds'] < wall:
            x.append(wall / 60)
            y.append(y[-1])
        ax.step(x, y, where='post', color=color, linewidth=2.5, label=label)
        ax.scatter([x[-1]], [y[-1]], color=color, s=26, zorder=3)
    ax.set_xlim(0, wall / 60 * 1.02)
    ax.set_ylim(-.12, 3.15)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_xlabel('Minutes since GPU run start, including TTT', color='#e0eaf5')
    ax.set_ylabel('Selected top-2 exact queries / 3', color='#e0eaf5')
    ax.tick_params(colors='#b4c4d5')
    for spine in ax.spines.values():
        spine.set_color('#647891')
    ax.grid(alpha=.23, color='#9aaabe')
    ax.legend(facecolor='#172338', edgecolor='#647891', labelcolor='#e0eaf5', loc='upper left')
    fig.tight_layout()
    chart_path = ROOT / 'score_timeline_top2.png'
    fig.savefig(chart_path, facecolor=fig.get_facecolor())
    plt.close(fig)

    rows = []
    for name, arm in (('Baseline', baseline), ('Visible-pair TTT, 512 updates', adapted)):
        rows.append('<tr><td>' + escape(name) + '</td><td>' +
                    f"{arm['top1_query_hits']}/3</td><td>{arm['top2_query_hits']}/3</td><td>" +
                    f"{arm['oracle_at_256_query_hits']}/3</td><td>{arm['samples']}</td></tr>")
    changed = adapted['top2_query_hits'] - baseline['top2_query_hits']
    if changed > 0:
        decision = ('The adapted arm improves selected top-2 on this small mechanism panel. '
                    'Confirm on the remaining source-disjoint ARC-1.5 tasks, then test a '
                    'larger ARC-2 development panel before any L4 projection.')
    else:
        decision = ('The adapted arm does not improve selected top-2 on this small mechanism '
                    'panel. Inspect oracle and visible-pair fit before spending a larger '
                    'ARC-2 or four-L4 budget; prioritize the stronger OpenCode/RLM path '
                    'unless a corrected training objective produces a new mechanism gain.')
    per_item = ''.join(
        '<tr><td>' + escape(task_id) + '</td>' +
        ''.join(f"<td>{'yes' if next(row for row in score['arms'][arm]['per_item'] if row['task_id']==task_id)['selected_top2_hit'] else 'no'}</td>"
                for arm in ('baseline', 'ttt512')) + '</tr>'
        for task_id in plan['task_ids'])
    shape_by_item = {(row['task_id'], row['arm']): row for row in shape['items']}
    def best_cells(task_id: str, arm: str) -> str:
        row = shape_by_item[(task_id, arm)]
        value = row['best_same_shape_cell_accuracy']
        foreground = row['best_same_shape_foreground_recall']
        if value is None:
            return 'n/a'
        return f'{value:.1%} cells; {foreground:.1%} foreground' if foreground is not None else f'{value:.1%} cells'

    shape_rows = ''.join(
        '<tr><td>' + escape(task_id) + '</td>' + ''.join(
            f"<td>{shape_by_item[(task_id, arm)]['same_shape']}/256</td>"
            f"<td>{best_cells(task_id, arm)}</td>"
            for arm in ('baseline', 'ttt512')) + '</tr>'
        for task_id in plan['task_ids'])
    report = f'''<!doctype html><html><body style="font:16px/1.5 Arial,sans-serif;color:#1b2632;max-width:780px;margin:auto;padding:20px">
<h1 style="font-size:24px">DiffusionGemma paired visible-pair TTT: {adapted['top2_query_hits']}/3 adapted vs {baseline['top2_query_hits']}/3 baseline</h1>
<p style="background:#fff0d8;border-left:5px solid #c27b14;padding:14px"><strong>Source-disjoint ARC-1.5 mechanism pilot, not ARC-2 or a competition score.</strong> Three tasks, one query each; 256 candidates per task per arm. Query answers were scored on the workstation only.</p>
<p><img src="cid:score-chart" alt="Selected top-2 score over GPU-run time" style="width:100%;max-width:760px"></p>
<table cellpadding="7" cellspacing="0" border="1"><thead><tr><th>Arm</th><th>Top-1</th><th>Selected top-2</th><th>Oracle @ 256</th><th>Samples</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
<p>GPU run wall time: <strong>{wall/60:.1f} minutes</strong>, including model load, both generation arms, and 512 optimizer updates per task. Host scoring time is separate. Measured TTT optimizer microbatch was 2; batches of 12 plus 4 generated each set of 16 samples under one prompt.</p>
<table cellpadding="7" cellspacing="0" border="1"><thead><tr><th>ARC-1.5 task</th><th>Baseline top-2</th><th>TTT top-2</th></tr></thead><tbody>{per_item}</tbody></table>
<p>The table below is a host-only near-miss diagnostic. Shape agreement and accuracy use the query answer for analysis after generation; they were not available to candidate selection. Foreground means cells differing from the answer's most frequent color.</p>
<table cellpadding="7" cellspacing="0" border="1"><thead><tr><th>ARC-1.5 task</th><th>Baseline correct shape</th><th>Baseline best cells</th><th>TTT correct shape</th><th>TTT best cells</th></tr></thead><tbody>{shape_rows}</tbody></table>
<p><strong>Four-L4 points/hour implication:</strong> This three-task GH200 mechanism pilot does not supply a validated L4 conversion or ARC-2 solve-rate estimate. Do not extrapolate its task fraction to the competition.</p>
<p><strong>Next experiment:</strong> {escape(decision)}</p>
<p style="font-size:12px;color:#607080">Run {escape(plan['run_id'])} · plan SHA-256 {sha(ROOT/'PLAN.json')} · host score SHA-256 {sha(score_path)} · shape diagnostic SHA-256 {sha(shape_path)} · chart SHA-256 {sha(chart_path)}</p>
</body></html>'''
    report_path = ROOT / 'REPORT.html'
    report_path.write_text(report)
    receipt = {'schema': 'diffusiongemma-visible-ttt-paired-report-v1',
               'run_id': plan['run_id'], 'wall_seconds': wall,
               'host_score_sha256': sha(score_path), 'report_sha256': sha(report_path),
               'chart_sha256': sha(chart_path), 'shape_diagnostic_sha256': sha(shape_path),
               'selected_top2_delta': changed,
               'not_an_arc2_evaluation_score': True}
    (ROOT / 'REPORT_RECEIPT.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
