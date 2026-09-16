#!/usr/bin/env python3
"""Build the results/adjudication packet after both frozen mechanisms seal."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARC_ID = 'arcgentica_qwen38_nvfp4_public6_c6_a2_20260914_v4'
ARC_RUN = ROOT / 'eval_out' / ARC_ID
OUT = ROOT / 'docs/experiments/gpt6_pro_compaction_arcgentica_results_packet_20260914.md'
RECEIPT = ROOT / 'docs/experiments/gpt6_pro_compaction_arcgentica_results_packet_20260914.json'


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_json(path: Path) -> object:
    return json.loads(path.read_text())


def fenced(label: str, text: str) -> str:
    return f'### {label}\n\n```text\n{text}\n```\n'


def main() -> None:
    compaction = ROOT / 'docs/experiments/opencode_c15_compaction_pair_result_20260914.json'
    arc_score = ARC_RUN / 'HOST_SCORE.json'
    arc_status = ARC_RUN / 'DASHBOARD_STATUS.json'
    if not compaction.exists():
        raise SystemExit('compaction pair is not sealed')
    if not arc_score.exists() or not arc_status.exists():
        raise SystemExit('Arcgentica evidence is not available')
    status = read_json(arc_status)
    if status.get('status') not in {'complete', 'infrastructure_failure'}:
        raise SystemExit(f"Arcgentica is not terminal: {status.get('status')}")

    task_rows = read_json(arc_score).get('task_rows', [])
    task_ids = [row['task_id'] for row in task_rows]
    sections = [
        '# GPT-6 Pro results adjudication: compaction and Arcgentica',
        '',
        'Continue the source-first review in this conversation. The source review was completed before these results were disclosed. Assess whether the outcomes support any proposed mechanism, identify alternative explanations, and recommend the smallest next experiment. Do not promote a one-seed result. For every decision-relevant claim give the evidence, denominator, uncertainty, falsifier, and charged-time implication. Query labels stayed with the host scorer; no gold grids are included here.',
        '',
        '## Primary reconciliation performed before results',
        '',
        (ROOT / 'docs/experiments/gpt6_pro_compaction_arcgentica_primary_reconciliation_20260914.md').read_text(),
        '',
        '## Sealed compaction comparison',
        '',
        '```json', json.dumps(read_json(compaction), indent=2, sort_keys=True), '```',
        '',
        '## Effective compaction-route payload audit',
        '',
        'This label-free receipt was regenerated after terminal. It distinguishes static configuration intent from the actual forwarded requests and shows whether the compaction override also reached resumed root-agent decoding.',
        '',
        '```json', json.dumps(read_json(ROOT / 'docs/experiments/opencode_c15_compaction_effective_payload_20260914.json'), indent=2, sort_keys=True), '```',
        '',
        '## Arcgentica host score and lifecycle state',
        '',
        '```json', json.dumps(read_json(arc_score), indent=2, sort_keys=True), '```',
        '',
        '```json', json.dumps(status, indent=2, sort_keys=True), '```',
        '',
        '## Arcgentica source-contract receipt',
        '',
        '```json', json.dumps(read_json(ROOT / 'docs/experiments/arcgentica_qwen38_source_contract_check_20260914.json'), indent=2, sort_keys=True), '```',
        '',
        '## Infrastructure-only retry provenance',
        '',
        (ROOT / 'docs/experiments/arcgentica_qwen38_pilot_v3_infrastructure_failure_20260914.md').read_text(),
        '',
        '```json', json.dumps(read_json(ROOT / 'docs/experiments/arcgentica_qwen38_pilot_v4_preparation_20260914.json'), indent=2, sort_keys=True), '```',
        '',
        '```json', json.dumps(read_json(ROOT / 'docs/experiments/arcgentica_qwen38_pilot_v4_dispatch_20260914.json'), indent=2, sort_keys=True), '```',
        '',
        '## Raw Arcgentica task evidence',
        '',
        'All six pilot tasks were selected before outcomes by the frozen hash rule. Every available attempt JSON and unique agent log is included in full below. Missing files are declared. Exact duplicate logs are represented once and mapped to every path.',
        '',
    ]
    inventory: list[dict[str, object]] = []
    unique_logs: dict[str, dict[str, object]] = {}
    for task_id in task_ids:
        attempt = ARC_RUN / 'results' / task_id / 'attempt_0.json'
        entry: dict[str, object] = {'task_id': task_id, 'attempt_present': attempt.exists(), 'logs': []}
        if attempt.exists():
            raw = attempt.read_bytes()
            entry['attempt_sha256'] = sha_bytes(raw)
            entry['attempt_bytes'] = len(raw)
            sections += ['', fenced(f'{task_id} attempt_0.json', raw.decode(errors='replace'))]
        log_dir = ARC_RUN / 'logs' / task_id / '0' / '0'
        for path in sorted(log_dir.glob('agent-*.log')) if log_dir.exists() else []:
            raw = path.read_bytes()
            digest = sha_bytes(raw)
            rel = str(path.relative_to(ROOT))
            entry['logs'].append({'path': rel, 'sha256': digest, 'bytes': len(raw)})
            unique_logs.setdefault(digest, {'paths': [], 'bytes': len(raw), 'content': raw.decode(errors='replace')})['paths'].append(rel)
        inventory.append(entry)
    sections += ['', '## Exact evidence inventory', '', '```json', json.dumps(inventory, indent=2, sort_keys=True), '```', '']
    for digest, item in unique_logs.items():
        sections += [f'### Unique agent log `{digest}`', '',
                     'Paths: ' + ', '.join(f'`{path}`' for path in item['paths']), '',
                     '```text', str(item['content']), '```', '']
    sections += ['## Declared gaps', '']
    gaps = []
    for entry in inventory:
        if not entry['attempt_present']:
            gaps.append(f"- `{entry['task_id']}` has no persisted attempt JSON.")
        if not entry['logs']:
            gaps.append(f"- `{entry['task_id']}` has no mirrored agent log.")
    sections += gaps or ['- No missing attempt or agent-log files among the six selected tasks.']
    sections += ['', 'The compaction task traces are not repeated here; the source-first phase reviewed the route and this phase supplies the complete sealed aggregate, paired task outcomes, token receipt, and score-time paths. Request a targeted trace follow-up only if one specific unresolved mechanism could change the decision.', '']
    text = '\n'.join(sections)
    OUT.write_text(text)
    receipt = {
        'schema': 'gpt6-pro-compaction-arcgentica-results-packet-v1',
        'status': 'ready_for_same_conversation_results_adjudication',
        'packet_path': str(OUT.relative_to(ROOT)),
        'packet_sha256': sha_bytes(OUT.read_bytes()),
        'packet_bytes': OUT.stat().st_size,
        'arcgentica_task_count': len(task_ids),
        'arcgentica_unique_log_count': len(unique_logs),
        'missing_evidence': gaps,
        'query_labels_included': False,
        'target_conversation_url': 'https://chatgpt.com/c/6aa8b7a4-8d08-83e9-8b41-e49451c9db1a',
    }
    RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
