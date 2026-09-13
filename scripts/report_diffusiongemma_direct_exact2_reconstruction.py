#!/usr/bin/env python3
"""Host-only score-time report for the corrected direct-grid SFT fit gate."""

from __future__ import annotations

from collections import Counter
import hashlib
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


ROOT = Path('/media/jcole75/8T/arc2026-runs/diffusiongemma-direct-eos-exact2-recon15-20260913')
BASELINE = Path('/media/jcole75/8T/arc2026-runs/diffusiongemma-direct-insample-recon15-20260913/HOST_DIAGNOSTIC.json')


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(grid) -> str:
    return json.dumps(grid, separators=(',', ':'))


def main() -> None:
    plan = json.loads((ROOT / 'PLAN.json').read_text())
    diagnostic_path = ROOT / 'HOST_DIAGNOSTIC.json'
    diagnostic = json.loads(diagnostic_path.read_text())
    baseline = json.loads(BASELINE.read_text())
    records_path = ROOT / 'generation/records.jsonl'
    records = [json.loads(line) for line in records_path.read_text().splitlines()]
    targets_path = ROOT / 'TARGETS_HOST_ONLY.json'
    targets = json.loads(targets_path.read_text())
    assert diagnostic['not_an_arc_evaluation_score'] is True
    assert diagnostic['run_id'] == plan['run_id']
    assert diagnostic['records_sha256'] == sha(records_path)
    assert diagnostic['target_sha256_host_only'] == sha(targets_path)
    assert len(records) == 240 and len(targets) == 15
    assert baseline['not_an_arc_evaluation_score'] is True
    assert baseline['item_count'] == diagnostic['item_count'] == 15
    assert baseline['samples_per_item'] == diagnostic['samples_per_item'] == 16
    votes = {item_id: Counter() for item_id in targets}
    first = {item_id: {} for item_id in targets}
    seen = {item_id: [] for item_id in targets}
    curve = [(0.0, 0, 0)]
    for row in records:
        item_id = row['item_id']
        assert item_id in targets
        prediction = row['prediction']
        seen[item_id].append(prediction)
        if prediction is not None:
            encoded = key(prediction)
            votes[item_id][encoded] += 1
            first[item_id].setdefault(encoded, row['sample_index'])
        top2_hits = 0
        oracle_hits = 0
        for candidate_id, target in targets.items():
            order = sorted(votes[candidate_id],
                           key=lambda encoded: (-votes[candidate_id][encoded],
                                                first[candidate_id][encoded]))
            top2_hits += key(target) in order[:2]
            oracle_hits += target in seen[candidate_id]
        curve.append((row['elapsed_seconds_since_start'] / 60,
                      top2_hits, oracle_hits))
    assert curve[-1][1] == diagnostic['selected_top2_exact']
    assert curve[-1][2] == diagnostic['oracle_exact_at_16']

    fig, ax = plt.subplots(figsize=(8.5, 4.1), dpi=140)
    fig.patch.set_facecolor('#f8fbff')
    ax.set_facecolor('#f8fbff')
    ax.step([x for x, _, _ in curve], [y for _, y, _ in curve], where='post',
            color='#b4232d', linewidth=3,
            label=f'Selected top-2: {diagnostic["selected_top2_exact"]}/15')
    ax.step([x for x, _, _ in curve], [z for _, _, z in curve], where='post',
            color='#4562a3', linestyle='--', linewidth=2,
            label=f'Oracle at 16: {diagnostic["oracle_exact_at_16"]}/15')
    ax.scatter([curve[-1][0]], [curve[-1][1]], color='#b4232d', s=85, zorder=5)
    ax.set_xlim(0, max(1, curve[-1][0] * 1.05))
    ax.set_ylim(-0.15, max(2, diagnostic['oracle_exact_at_16'] + 1,
                           diagnostic['selected_top2_exact'] + 1))
    ax.set_xlabel('Minutes since generation began (model load excluded)')
    ax.set_ylabel('Exact training items (of 15)')
    ax.set_title('Corrected DiffusionGemma SFT: in-sample top-2 over time')
    ax.grid(color='#dbe4ee', linewidth=0.8)
    ax.legend(loc='upper left', frameon=False)
    fig.tight_layout()
    chart = ROOT / 'score_timeline_top2.png'
    fig.savefig(chart)
    plt.close(fig)

    score_hash = sha(diagnostic_path)
    html_report = f'''<!doctype html><html><body style="font:16px/1.5 Arial,sans-serif;color:#1b2632;max-width:760px;margin:auto;padding:20px">
<h1 style="font-size:24px">Corrected DiffusionGemma SFT: {diagnostic['selected_top2_exact']}/15 in-sample top-2</h1>
<p style="background:#fee8e8;border-left:5px solid #bb2f3a;padding:14px"><strong>Previously trained episodes only · selected top-1 {diagnostic['selected_top1_exact']}/15 · top-2 {diagnostic['selected_top2_exact']}/15 · sampled oracle {diagnostic['oracle_exact_at_16']}/15</strong><br>Prior four-epoch adapter: {baseline['selected_top2_exact']}/15 selected top-2 and {baseline['oracle_exact_at_16']}/15 oracle. This is an optimization diagnostic, not an ARC evaluation or competition score.</p>
<p><img src="cid:score-chart" alt="In-sample selected top-2 and sampled oracle over generation time" style="width:100%;max-width:720px"></p>
<p>The EOS-filled, full-canvas-CE four-epoch adapter drew 16 candidates for each of the same 15 short episodes from its own SFT data. {sum(row['parsed_samples'] for row in diagnostic['per_item'])}/240 parsed as grids, and {sum(row['matching_shape_samples'] for row in diagnostic['per_item'])}/240 matched target shape. Query targets stayed on the host; the generator used only the prompt-only inputs and the epoch-four adapter.</p>
<p><strong>Four-L4 implication:</strong> An in-sample result cannot be converted into ARC-2 points/hour. It only tells us whether this training objective can fit seen examples under the frozen 16-sample decoding policy.</p>
<p><strong>Next question:</strong> {('Does the fit improvement yield verified candidates on a source-disjoint ARC-1.5 mechanism panel before any ARC-2 TTT/AIRV test?' if diagnostic['selected_top2_exact'] or diagnostic['oracle_exact_at_16'] > baseline['oracle_exact_at_16'] else 'Why does the model still fail to reconstruct its own episodes? Inspect self-conditioning, encoder co-loss, target formatting and effective noise schedule before spending on ARC-2 or more unverified samples.')}</p>
<p style="font-size:12px;color:#607080">Run: {html.escape(plan['run_id'])} · diagnostic SHA-256: {score_hash} · records SHA-256: {diagnostic['records_sha256']} · chart SHA-256: {sha(chart)} · targets stored host-side only</p>
</body></html>'''
    report = ROOT / 'REPORT.html'
    report.write_text(html_report)
    receipt = {'run_id': plan['run_id'], 'diagnostic_sha256': score_hash,
               'chart_sha256': sha(chart), 'report_sha256': sha(report),
               'selected_top2_exact': diagnostic['selected_top2_exact'],
               'oracle_exact_at_16': diagnostic['oracle_exact_at_16'],
               'baseline_diagnostic_sha256': sha(BASELINE),
               'not_an_arc_evaluation_score': True}
    (ROOT / 'REPORT_RECEIPT.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
