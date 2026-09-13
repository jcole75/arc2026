#!/usr/bin/env python3
"""Host-score and render the paired in-sample adaptive-stop ablation."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from html import escape
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


DEFAULT_ROOT = Path('/media/jcole75/8T/arc2026-runs/diffusiongemma-exact2-stop-ablation5-20260913')


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selected(rows: list[dict]) -> list[list[list[int]]]:
    votes = Counter(json.dumps(row['prediction'], separators=(',', ':'))
                    for row in rows if row['prediction'] is not None)
    first = {key: next(row['sample_index'] for row in rows
                       if json.dumps(row['prediction'], separators=(',', ':')) == key)
             for key in votes}
    return [json.loads(key) for key in sorted(votes, key=lambda key: (-votes[key], first[key]))[:2]]


def main(root: Path) -> None:
    plan_path = root / 'PLAN.json'
    plan = json.loads(plan_path.read_text())
    assert plan['schema'] == 'diffusiongemma-exact2-stop-ablation5-v1'
    assert (root / 'output/COMPLETED').is_file()
    assert not (root / 'HOST_DIAGNOSTIC.json').exists()
    assert sha(root / 'data/PROMPTS.json') == plan['prompts_sha256']
    assert sha(root / 'HOST_TARGETS_ONLY.json') == plan['host_targets_sha256']
    provenance = json.loads((root / 'REMOTE_ARCHIVE.json').read_text())
    records_path = root / 'output/records.jsonl'
    assert sha(records_path) == provenance['remote_records_sha256']
    targets = json.loads((root / 'HOST_TARGETS_ONLY.json').read_text())
    assert set(targets) == set(plan['item_ids'])
    records = [json.loads(line) for line in records_path.read_text().splitlines()]
    assert len(records) == 160
    assert [(row['item_id'], row['arm'], row['sample_index']) for row in records] == [
        (item, arm, sample)
        for item in plan['item_ids'] for arm in plan['arms'] for sample in range(16)]
    arm_results = {}
    for arm in plan['arms']:
        per_item = []
        for item in plan['item_ids']:
            rows = [row for row in records if row['arm'] == arm and row['item_id'] == item]
            target = targets[item]
            predictions = selected(rows)
            same_shape = [row['prediction'] for row in rows
                          if isinstance(row['prediction'], list)
                          and len(row['prediction']) == len(target)
                          and all(isinstance(candidate, list) and len(candidate) == len(label)
                                  for candidate, label in zip(row['prediction'], target))]
            per_item.append({
                'item_id': item,
                'top1_exact': bool(predictions and predictions[0] == target),
                'top2_exact': target in predictions,
                'oracle_exact_at_16': any(row['prediction'] == target for row in rows),
                'parsed_samples': sum(row['prediction'] is not None for row in rows),
                'same_shape_samples': len(same_shape),
            })
        seen = {item: [] for item in plan['item_ids']}
        curve = [{'elapsed_seconds': 0.0, 'top2_hits': 0}]
        for row in records:
            if row['arm'] != arm:
                continue
            seen[row['item_id']].append(row)
            hits = sum(targets[item] in selected(seen[item]) for item in plan['item_ids'])
            if hits != curve[-1]['top2_hits']:
                curve.append({'elapsed_seconds': row['elapsed_seconds_since_start'],
                              'top2_hits': hits})
        final_elapsed = max(row['elapsed_seconds_since_start'] for row in records if row['arm'] == arm)
        curve.append({'elapsed_seconds': final_elapsed,
                      'top2_hits': sum(item['top2_exact'] for item in per_item)})
        arm_results[arm] = {
            'top1_exact': sum(item['top1_exact'] for item in per_item),
            'top2_exact': sum(item['top2_exact'] for item in per_item),
            'oracle_exact_at_16': sum(item['oracle_exact_at_16'] for item in per_item),
            'parsed_samples': sum(item['parsed_samples'] for item in per_item),
            'same_shape_samples': sum(item['same_shape_samples'] for item in per_item),
            'per_item': per_item, 'curve': curve,
        }
    pairs = {(row['item_id'], row['arm'], row['sample_index']): row for row in records}
    identical = sum(
        pairs[item, plan['arms'][0], sample]['raw_text'] ==
        pairs[item, plan['arms'][1], sample]['raw_text']
        for item in plan['item_ids'] for sample in range(16))
    wall = float((root / 'output/COMPLETED').read_text()) - float((root / 'output/STARTED').read_text())
    assert wall > 0
    result = {
        'schema': 'diffusiongemma-exact2-stop-ablation5-host-v1',
        'run_id': plan['run_id'], 'plan_sha256': sha(plan_path),
        'records_sha256': sha(records_path), 'targets_sha256_host_only': sha(root / 'HOST_TARGETS_ONLY.json'),
        'not_an_arc_evaluation_score': True, 'previously_trained_item_count': 5,
        'samples_per_item_per_arm': 16, 'identical_paired_raw_outputs': identical,
        'paired_raw_outputs': 80, 'wall_seconds': wall, 'arms': arm_results,
    }
    score_path = root / 'HOST_DIAGNOSTIC.json'
    score_path.write_text(json.dumps(result, indent=2) + '\n')

    fig, ax = plt.subplots(figsize=(8.2, 3.7), dpi=150)
    fig.patch.set_facecolor('#101a29')
    ax.set_facecolor('#172338')
    for arm, color, label in (('default_stop', '#42d392', 'Default adaptive stop'),
                              ('full_64_steps', '#7dd3fc', 'Stop disabled; full 64 steps')):
        curve = arm_results[arm]['curve']
        ax.step([point['elapsed_seconds'] for point in curve],
                [point['top2_hits'] for point in curve], where='post',
                linewidth=2.5, color=color, label=label)
    ax.set_xlim(0, wall * 1.02)
    ax.set_ylim(-.12, 5.15)
    ax.set_yticks(range(6))
    ax.set_xlabel('Seconds since GPU run start, including model load', color='#e0eaf5')
    ax.set_ylabel('Selected top-2 exact training items / 5', color='#e0eaf5')
    ax.tick_params(colors='#b4c4d5')
    for spine in ax.spines.values():
        spine.set_color('#647891')
    ax.grid(alpha=.23, color='#9aaabe')
    ax.legend(facecolor='#172338', edgecolor='#647891', labelcolor='#e0eaf5')
    fig.tight_layout()
    chart_path = root / 'score_timeline_top2.png'
    fig.savefig(chart_path, facecolor=fig.get_facecolor())
    plt.close(fig)

    rows_html = ''.join(
        f'<tr><td>{escape(arm)}</td><td>{data["top1_exact"]}/5</td>'
        f'<td>{data["top2_exact"]}/5</td><td>{data["oracle_exact_at_16"]}/5</td>'
        f'<td>{data["same_shape_samples"]}/80</td></tr>'
        for arm, data in arm_results.items())
    report = f'''<!doctype html><html><body style="font:16px/1.5 Arial,sans-serif;color:#1b2632;max-width:780px;margin:auto;padding:20px">
<h1 style="font-size:24px">DiffusionGemma stopping ablation: {identical}/80 paired outputs identical</h1>
<p style="background:#fff0d8;border-left:5px solid #c27b14;padding:14px"><strong>In-sample training-episode mechanism check, not ARC-1.5, ARC-2, or competition points.</strong> Five previously trained episodes selected by visible prompt length; query targets stayed on the workstation.</p>
<p><img src="cid:score-chart" alt="Selected top-2 exact items over GPU-run time" style="width:100%;max-width:760px"></p>
<table cellpadding="7" cellspacing="0" border="1"><thead><tr><th>Generation arm</th><th>Top-1</th><th>Selected top-2</th><th>Oracle @16</th><th>Correct shape</th></tr></thead><tbody>{rows_html}</tbody></table>
<p>Run wall: <strong>{wall:.1f} seconds</strong>, including model load. Both arms used the same prompt, seed and 64-step cap; one removed the default stability/confidence stopping rule. All {identical} of 80 paired raw outputs were byte-identical.</p>
<p><strong>Decision:</strong> Early stopping did not explain poor exact reconstruction on this five-item check. The direct-grid model remains below the mechanism gate after four SFT epochs, 256-candidate ARC-1.5 sampling, and visible-only TTT. Redirect GH200 effort to a stronger OpenCode/RLM points-per-hour experiment unless a revised content-training objective has independent fit evidence.</p>
<p><strong>Four-L4 implication:</strong> No ARC-2 solve-rate or L4 conversion follows from this in-sample ablation. The current direct-grid checkpoint has no measured basis for an L4 submission.</p>
<p style="font-size:12px;color:#607080">Run {escape(plan['run_id'])} · plan SHA-256 {sha(plan_path)} · score SHA-256 {sha(score_path)} · chart SHA-256 {sha(chart_path)}</p>
</body></html>'''
    report_path = root / 'REPORT.html'
    report_path.write_text(report)
    receipt = {
        'schema': 'diffusiongemma-exact2-stop-ablation5-report-v1',
        'run_id': plan['run_id'], 'host_diagnostic_sha256': sha(score_path),
        'chart_sha256': sha(chart_path), 'report_sha256': sha(report_path),
        'not_an_arc_evaluation_score': True,
    }
    (root / 'REPORT_RECEIPT.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'identical_paired_raw_outputs': identical,
                      'wall_seconds': wall,
                      'scores': {arm: (score['top2_exact'], score['oracle_exact_at_16'])
                                 for arm, score in arm_results.items()}}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    main(parser.parse_args().root)
