#!/usr/bin/env python3
"""Prepare the sealed rescue package results for GPT-6 Pro adjudication."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OFF_ID = 'opencode_rlm27_ctx65k_n30_c15_rescue_off_seed20260910_20260915_v1'
ON_ID = 'opencode_rlm27_ctx65k_n30_c15_rescue_on_seed20260910_20260915_v1'
RESULT = ROOT / 'docs/experiments/opencode_c15_rescue_on_off_pair_result_20260915.json'
TRACE_MANIFEST = ROOT / 'docs/experiments/pro_reviews/20260915_rescue_pair_source_batch/manifest.json'
SOURCE_AUDIT = ROOT / 'docs/experiments/gpt6_pro_rescue_repair_source_first_audit_20260915.md'
CONTRACT_AUDIT = ROOT / 'docs/experiments/opencode_c15_rescue_only_contract_audit_20260915.json'
OUT = ROOT / 'docs/experiments/pro_reviews/20260915_rescue_pair_results_adjudication'


def read(path: Path):
    return json.loads(path.read_text())


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def curve(run_id: str) -> list[dict]:
    rows = []
    path = ROOT / 'eval_out' / run_id / 'score_curve.jsonl'
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        value = json.loads(line)
        task_rows = value.get('task_rows') or []
        official_top1 = sum(
            int(row.get('top1_hits') or 0) / int(row['query_count'])
            for row in task_rows
        )
        official_top2 = sum(
            int(row.get('top2_hits') or 0) / int(row['query_count'])
            for row in task_rows
        )
        rows.append({
            'elapsed_seconds_approx': value.get('elapsed_seconds_approx'),
            'checkpoint_unix': value.get('checkpoint_unix'),
            'complete_tasks': value.get('complete_tasks'),
            'top1_hits': value.get('top1_hits'),
            'top2_hits': value.get('top2_hits'),
            'official_top1_points': official_top1,
            'official_top2_points': official_top2,
            'submission_sha256': value.get('submission_sha256'),
        })
    return rows


def stage_census(run_id: str) -> dict:
    payload = read(ROOT / 'eval_out' / run_id / 'text/pilot/records.json')
    by_task = {}
    for row in payload.get('records') or []:
        by_task.setdefault(str(row['task_id']), row)
    names = ('solver', 'no_write_rescue', 'first_candidate_thinking_repair')
    census = {name: {'task_count': 0, 'summed_task_slot_seconds': 0.0,
                     'task_ids': []} for name in names}
    for task_id, row in by_task.items():
        for stage in row.get('stages') or []:
            name = stage.get('name')
            if name not in census:
                continue
            census[name]['task_count'] += 1
            census[name]['summed_task_slot_seconds'] += float(stage.get('seconds') or 0)
            census[name]['task_ids'].append(task_id)
    for value in census.values():
        value['summed_task_slot_seconds'] = round(value['summed_task_slot_seconds'], 3)
        value['task_ids'].sort()
    return {'returned_task_groups': len(by_task), 'stages': census}


def main() -> None:
    if OUT.exists():
        raise FileExistsError(OUT)
    result = read(RESULT)
    traces = read(TRACE_MANIFEST)
    if result.get('status') != 'terminal_host_scored_development_result':
        raise ValueError('comparison result is not sealed')
    if traces.get('review_status') != 'prepared_not_yet_semantically_reviewed':
        raise ValueError('trace batch state changed')
    if traces.get('score_files_read') is not False or traces.get('query_labels_read') is not False:
        raise ValueError('source trace packet is not outcome-blind')
    OUT.mkdir(parents=True)
    evidence = {
        'result': result,
        'score_curves': {'off': curve(OFF_ID), 'on': curve(ON_ID)},
        'stage_census': {'off': stage_census(OFF_ID), 'on': stage_census(ON_ID)},
        'trace_manifest': traces,
        'prepared_rescue_only_contract_audit': read(CONTRACT_AUDIT),
        'query_labels_deployed': False,
        'gold_grids_included': False,
    }
    evidence_path = OUT / 'sealed_evidence.json'
    evidence_path.write_text(json.dumps(evidence, indent=2, sort_keys=True) + '\n')
    off, on, delta = result['off'], result['on'], result['delta']
    prompt = f'''Continue the source-first rescue/repair audit in this conversation. The source-first response was completed before these outcomes were disclosed. Adjudicate the package result and decide whether the already-prepared rescue-enabled/repair-disabled arm is now the highest-value next experiment. Do not promote a single exposed-panel seed.

Sealed startup-through-cleanup public30 development result:
- Rescue OFF: {off['top2_correct_outputs']}/43 top-2 correct outputs; {off['official_top2_points']:.3f}/30 official-equivalent top-2 points; {off['complete_tasks']}/30 tasks complete; {off['charged_seconds']:.3f} charged seconds; {off['total_tokens']} recorded total tokens.
- Rescue ON package: {on['top2_correct_outputs']}/43 top-2 correct outputs; {on['official_top2_points']:.3f}/30 official-equivalent top-2 points; {on['complete_tasks']}/30 tasks complete; {on['charged_seconds']:.3f} charged seconds; {on['total_tokens']} recorded total tokens.
- OFF minus ON: {delta['top2_correct_outputs']:+d} correct outputs; {delta['official_top2_points']:+.3f} official-equivalent points; {delta['complete_tasks']:+d} completed tasks; {delta['top2_correct_outputs_per_charged_hour']:+.3f} correct outputs per charged hour.

Both arms used the same exposed 30-task/43-query panel, task order, seed, Qwen3.8-27B NVFP4/vLLM serving, c15 continuous admission, default compaction, prompts/tools, and one-hour external budget. The only generated command difference was rescue timeout 0 versus infinity. Query labels stayed in the host-only retrospective scorer. Unfinished tasks remain zero in the full denominator. The result is one paired seed and does not estimate seed uncertainty.

Attached sealed_evidence.json contains every task contribution, score-time curves, stage counts and task-slot seconds, plus the preregistered trace manifest. The attached trace cases contain selected chronological persisted stage content and code/verifier lineage without score fields or query labels. Treat missing or censored cases as gaps; do not substitute them.

Please return:
1. accepted, rejected or qualified source-first findings after outcomes;
2. whether full ON versus identical rescue with repair disabled is warranted now, and what result would falsify the occupancy-displacement hypothesis;
3. whether a finite repair allowance should wait for the clean isolation;
4. which selected trace observations materially affect that decision, with exact case/field references and denominators;
5. the replication decision after this single seed.

For each consequential claim separate fact from mechanism hypothesis, alternatives, smallest intervention, falsifier, and charged-time implication. Do not infer quality from training pass alone and do not calculate an oracle selector from query outcomes.
'''
    prompt_path = OUT / 'submitted_prompt.md'
    prompt_path.write_text(prompt)
    receipt = {
        'schema': 'opencode-rescue-pair-pro-results-packet-v1',
        'status': 'prepared_not_submitted',
        'conversation_url': 'https://chatgpt.com/c/6aa8b7a4-8d08-83e9-8b41-e49451c9db1a',
        'requested_model': 'GPT-6 Pro',
        'source_audit_path': str(SOURCE_AUDIT.relative_to(ROOT)),
        'source_audit_sha256': sha(SOURCE_AUDIT),
        'prepared_rescue_only_contract_audit_path': str(CONTRACT_AUDIT.relative_to(ROOT)),
        'prepared_rescue_only_contract_audit_sha256': sha(CONTRACT_AUDIT),
        'result_path': str(RESULT.relative_to(ROOT)),
        'result_sha256': sha(RESULT),
        'trace_manifest_path': str(TRACE_MANIFEST.relative_to(ROOT)),
        'trace_manifest_sha256': sha(TRACE_MANIFEST),
        'evidence_path': str(evidence_path.relative_to(ROOT)),
        'evidence_sha256': sha(evidence_path),
        'prompt_path': str(prompt_path.relative_to(ROOT)),
        'prompt_sha256': sha(prompt_path),
        'query_labels_deployed': False,
        'gold_grids_included': False,
    }
    (OUT / 'receipt.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
