#!/usr/bin/env python3
"""Render the host-only code-fit gate and its generation-time curve."""

from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


ROOT = Path('/media/jcole75/8T/arc2026-runs/diffusiongemma-code-insample5-256-20260913')


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    plan = json.loads((ROOT / 'PLAN.json').read_text())
    path = ROOT / 'HOST_DIAGNOSTIC.json'
    diagnostic = json.loads(path.read_text())
    assert diagnostic['not_an_arc_evaluation_score'] is True
    assert diagnostic['run_id'] == plan['run_id']
    assert diagnostic['generator_records_sha256'] == sha(ROOT / 'generation/records.jsonl')
    assert diagnostic['host_target_code_sha256'] == sha(ROOT / 'HOST_TARGET_CODE.json')
    curve = diagnostic['curve']
    assert curve[-1]['terminal'] is True
    assert curve[-1]['training_verified_samples'] == diagnostic['training_verified_samples']
    fig, ax = plt.subplots(figsize=(8.5, 4.1), dpi=140)
    fig.patch.set_facecolor('#f8fbff')
    ax.set_facecolor('#f8fbff')
    x = [row['elapsed_seconds_since_generator_start'] / 60 for row in curve]
    y = [row['items_with_verified_program'] for row in curve]
    ax.step(x, y, where='post', color='#b4232d', linewidth=3,
            label=f'In-sample items with verified code: {diagnostic["items_with_verified_program"]}/5')
    ax.scatter([x[-1]], [y[-1]], color='#b4232d', s=90, zorder=5)
    ax.set_xlim(0, max(1, x[-1] * 1.05))
    ax.set_ylim(-0.15, 5.4)
    ax.set_xlabel('Minutes since generation began (model load and host verification excluded)')
    ax.set_ylabel('Previously trained items (of 5)')
    ax.set_title('DiffusionGemma code fit: verified items over generation time')
    ax.grid(color='#dbe4ee', linewidth=0.8)
    ax.legend(loc='upper left', frameon=False)
    fig.tight_layout()
    chart = ROOT / 'score_timeline_training_verified.png'
    fig.savefig(chart)
    plt.close(fig)
    implication = ('The code checkpoint reproduced verified programs on its own training episodes. '
                   'A source-disjoint mechanism test remains necessary before any ARC-2 or L4 projection.'
                   if diagnostic['items_with_verified_program'] else
                   'Even these short previously trained episodes produced no verified program. '
                   'Scaling unadapted ARC-2 sampling would not address this fitting failure.')
    report = ROOT / 'REPORT.html'
    report.write_text(f'''<!doctype html><html><body style="font:16px/1.5 Arial,sans-serif;color:#1b2632;max-width:760px;margin:auto;padding:20px">
<h1 style="font-size:24px">DiffusionGemma code in-sample gate: {diagnostic['items_with_verified_program']}/5 items verified</h1>
<p style="background:#fee8e8;border-left:5px solid #bb2f3a;padding:14px"><strong>{diagnostic['training_verified_samples']:,}/1,280 generated programs passed all visible training pairs on {diagnostic['items_with_verified_program']}/5 previously trained items.</strong><br>This is a training-fit diagnostic, not an ARC-1, ARC-2, or competition score.</p>
<p><img src="cid:score-chart" alt="In-sample verified-program items over generator time" style="width:100%;max-width:720px"></p>
<p>{diagnostic['parseable_samples']:,}/1,280 samples parsed as Python transforms. {diagnostic['target_ast_equal_samples']} matched the trained target program's normalized AST. The prompt-only generator had no target code or hidden query labels; code and visible-pair verification stayed on the host.</p>
<p><strong>Four-L4 implication:</strong> {html.escape(implication)} The earlier source-disjoint ARC-1 mechanism panel yielded 0 verified programs in 3,840 candidates.</p>
<p><strong>Next question:</strong> {'Why did training fit fail despite four epochs? Audit the diffusion objective, self-conditioning and target formatting before another ARC-2 run.' if not diagnostic['items_with_verified_program'] else 'Can verified-code rate carry over to a source-disjoint panel with test-time adaptation or more efficient sampling?'}</p>
<p style="font-size:12px;color:#607080">Run {html.escape(plan['run_id'])} · diagnostic SHA-256 {sha(path)} · records SHA-256 {diagnostic['generator_records_sha256']} · chart SHA-256 {sha(chart)} · target code host-side only</p>
</body></html>''')
    receipt = {'run_id': plan['run_id'], 'diagnostic_sha256': sha(path),
               'chart_sha256': sha(chart), 'report_sha256': sha(report),
               'items_with_verified_program': diagnostic['items_with_verified_program'],
               'not_an_arc_evaluation_score': True}
    (ROOT / 'REPORT_RECEIPT.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
