#!/usr/bin/env python3
"""Score the frozen nonzero-pixel LOO gate on task-disjoint dev16."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def auc(values: list[float], labels: list[int]) -> float | None:
    pos = [v for v, y in zip(values, labels) if y]
    neg = [v for v, y in zip(values, labels) if not y]
    if not pos or not neg:
        return None
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))


def fisher_greater(a: int, b: int, c: int, d: int) -> float | None:
    row, col, total = a + b, a + c, a + b + c + d
    if row == 0 or row == total:
        return None
    den = math.comb(total, row)
    return sum(
        math.comb(col, x) * math.comb(total - col, row - x) / den
        for x in range(a, min(row, col) + 1)
        if 0 <= row - x <= total - col
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--screen', type=Path, required=True)
    p.add_argument('--pair-result', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--markdown', type=Path, required=True)
    args = p.parse_args()
    screen = json.loads(args.screen.read_text())
    pair = json.loads(args.pair_result.read_text())
    attempts = [json.loads(line) for line in (args.screen.parent / 'scored_attempts.jsonl').read_text().splitlines()]
    arm_rows = {name: pair[name]['task_rows'] for name in ('repair_off', 'repair_on')}
    rows = []
    for attempt in attempts:
        task = attempt['task_id']
        v = attempt['normalized']['verification']
        pixel = float((v.get('test_query_pixel_accuracy') or [0.0])[0])
        off_hits = int(arm_rows['repair_off'][task].get('top2_hits') or 0)
        on_hits = int(arm_rows['repair_on'][task].get('top2_hits') or 0)
        rows.append({
            'task_id': task,
            'heldout_training_pixel_accuracy': pixel,
            'selected_nonzero_pixel': pixel > 0.0,
            'repair_off_top2_outputs': off_hits,
            'repair_on_top2_outputs': on_hits,
            'repair_off_task_solved': int(off_hits > 0),
            'repair_on_task_solved': int(on_hits > 0),
            'either_arm_task_solved': int(off_hits > 0 or on_hits > 0),
            'completion_tokens': int((attempt.get('usage') or {}).get('completion_tokens') or 0),
            'request_seconds': float(attempt['request_seconds']),
        })
    associations = {}
    gates = {}
    for label in ('repair_off_task_solved', 'repair_on_task_solved', 'either_arm_task_solved'):
        labels = [r[label] for r in rows]
        selected = [r for r in rows if r['selected_nonzero_pixel']]
        rejected = [r for r in rows if not r['selected_nonzero_pixel']]
        a = sum(r[label] for r in selected)
        c = sum(r[label] for r in rejected)
        associations[label] = auc([r['heldout_training_pixel_accuracy'] for r in rows], labels)
        gates[label] = {
            'selected_tasks': len(selected),
            'selected_solves': a,
            'selected_rate': a / len(selected) if selected else None,
            'rejected_tasks': len(rejected),
            'rejected_solves': c,
            'rejected_rate': c / len(rejected) if rejected else None,
            'fisher_greater_p': fisher_greater(a, len(selected)-a, c, len(rejected)-c),
        }
    primary = gates['repair_on_task_solved']
    passes = bool(
        primary['selected_tasks'] >= 2
        and primary['selected_solves'] >= 1
        and primary['selected_rate'] > primary['rejected_rate']
        and primary['fisher_greater_p'] is not None
        and primary['fisher_greater_p'] <= 0.20
    )
    result = {
        'schema': 'qwen27-loo-code-screen-dev16-confirmation-v1',
        'status': 'complete',
        'frozen_gate': 'heldout_training_pixel_accuracy > 0',
        'task_count': len(rows),
        'screen_wall_seconds': float(screen['generation']['wall_seconds']),
        'screen_completion_tokens': int(screen['generation']['completion_tokens']),
        'associations_auc': associations,
        'gates': gates,
        'promotion_gate_passes': passes,
        'decision': 'advance_to_prospective_priority_routing' if passes else 'reject_one_shot_loo_proxy',
        'rows': rows,
    }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    lines = [
        '# Qwen-27B one-shot LOO dev16 confirmation', '',
        f"Screened {len(rows)} tasks in {result['screen_wall_seconds']:.1f}s; "
        f"{result['screen_completion_tokens']:,} completion tokens.", '',
        '| Outcome | AUC | Selected | Rejected | Fisher p |',
        '|---|---:|---:|---:|---:|',
    ]
    for label, gate in gates.items():
        pval = gate['fisher_greater_p']
        lines.append(
            f"| `{label}` | {associations[label]:.3f} | {gate['selected_solves']}/{gate['selected_tasks']} | "
            f"{gate['rejected_solves']}/{gate['rejected_tasks']} | " + ('n/a' if pval is None else f'{pval:.3f}') + ' |'
        )
    lines += ['', f"**Frozen promotion gate: {'PASS' if passes else 'FAIL'}**", '',
              f"Decision: `{result['decision']}`.", '']
    args.markdown.write_text('\n'.join(lines))


if __name__ == '__main__':
    main()
