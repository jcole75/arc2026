"""Prepare an explicitly exposed transfer panel without reading query answers."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/arc-agi-2_evaluation_challenges.json'
PROVENANCE = ROOT / 'docs/experiments/opencode_rlm_provenance_panel_audit_20260908.json'
CURRENT = Path('/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_challenge_seed20260911_20260914_v1_prepared/bundle/challenges.json')
OUT = ROOT / 'eval_out/opencode_exposed_transfer30_20260915_prepared'
SALT = 'opencode-exposed-transfer30-20260915-v1'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(task: dict) -> str:
    payload = {'train': task['train'], 'test': [{'input': pair['input']} for pair in task['test']]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def select(source: dict, current: dict, excluded: set[str]) -> list[str]:
    blocked_content = {fingerprint(t) for t in current.values()}
    blocked_content.update(fingerprint(source[k]) for k in excluded if k in source)
    eligible = [k for k in source if k not in current and k not in excluded
                and fingerprint(source[k]) not in blocked_content]
    ordered = sorted(eligible, key=lambda k: hashlib.sha256(f'{SALT}:{k}'.encode()).hexdigest())
    selected = []
    seen = set()
    for key in ordered:
        fp = fingerprint(source[key])
        if fp not in seen:
            selected.append(key)
            seen.add(fp)
        if len(selected) == 30:
            return selected
    raise ValueError(f'Only {len(selected)} distinct eligible tasks; need 30')


def main() -> None:
    source = json.loads(SOURCE.read_text())
    current = json.loads(CURRENT.read_text())
    provenance = json.loads(PROVENANCE.read_text())
    excluded = set().union(*(set(v['task_ids']) for v in provenance['known_exposure_sets'].values()))
    ids = select(source, current, excluded)
    panel = {k: {'train': source[k]['train'], 'test': [{'input': p['input']} for p in source[k]['test']]} for k in ids}
    OUT.mkdir(parents=True, exist_ok=False)
    path = OUT / 'challenges.json'
    path.write_text(json.dumps(panel, separators=(',', ':')) + '\n')
    receipt = {
        'schema': 'opencode-exposed-transfer30-v1', 'status': 'prepared_not_dispatched',
        'selection': 'SHA256(salt:task_id) order; first 30 distinct prompt-content fingerprints',
        'salt': SALT, 'task_ids': ids, 'task_count': len(ids),
        'query_count': sum(len(t['test']) for t in panel.values()),
        'source_sha256': sha(SOURCE), 'current_panel_sha256': sha(CURRENT),
        'exposure_receipt_sha256': sha(PROVENANCE), 'panel_sha256': sha(path),
        'current_panel_id_overlap': sorted(set(ids) & set(current)),
        'known_training_collection_id_overlap': sorted(set(ids) & excluded),
        'exact_prompt_content_overlap_excluded': True,
        'transformed_content_overlap_audited': False,
        'historically_evaluated': True, 'independent_confirmation': False,
        'selection_uses_scores_or_answers': False, 'query_answers_in_bundle': False,
        'policy_frozen': False, 'dispatch_authorized': False,
        'limit': 'Exposed transfer evidence only. Recorded training exclusions are not an exhaustive training-contamination audit. Requires a frozen policy comparison and Pro adjudication before dispatch.',
    }
    (OUT / 'PANEL_RECEIPT.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({k: receipt[k] for k in ('status', 'task_count', 'query_count', 'panel_sha256')}))


if __name__ == '__main__':
    main()
