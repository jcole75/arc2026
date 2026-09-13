#!/usr/bin/env python3
"""Host-only training-fit diagnostic for five code-SFT episodes."""

from __future__ import annotations

import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile

from scripts.score_diffusiongemma_code_multisample_holdout15 import verify_one
from scripts.score_diffusiongemma_code_shortfull_holdout15 import source_from_raw


ROOT = Path('/media/jcole75/8T/arc2026-runs/diffusiongemma-code-insample5-256-20260913')


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized_ast(code: str | None) -> str | None:
    source = source_from_raw(code or '')
    if source is None:
        return None
    return ast.dump(ast.parse(source), include_attributes=False)


def main() -> None:
    assert (ROOT / 'generation/COMPLETED').is_file()
    plan = json.loads((ROOT / 'PLAN.json').read_text())
    prompts = json.loads((ROOT / 'data/PROMPTS.json').read_text())
    challenges = json.loads((ROOT / 'data/challenges.json').read_text())
    targets = json.loads((ROOT / 'HOST_TARGET_CODE.json').read_text())
    assert plan['schema'] == 'diffusiongemma-code-insample5-256-v1'
    assert plan['target_code_available_to_generator'] is False
    assert len(prompts) == len(challenges) == len(targets) == 5
    assert sha(ROOT / 'data/PROMPTS.json') == plan['prompts_sha256']
    assert sha(ROOT / 'data/challenges.json') == plan['challenge_sha256']
    assert sha(ROOT / 'HOST_TARGET_CODE.json') == plan['host_target_code_sha256']
    records_path = ROOT / 'generation/records.jsonl'
    records = [json.loads(line) for line in records_path.read_text().splitlines()]
    ids = [row['item_id'] for row in prompts]
    assert len(records) == 1280
    assert [(row['item_id'], row['sample_index']) for row in records] == [
        (item_id, index) for item_id in ids for index in range(256)]
    outcomes_path = ROOT / 'VERIFICATION.jsonl'
    prior = [json.loads(line) for line in outcomes_path.read_text().splitlines()] if outcomes_path.exists() else []
    assert len(prior) <= len(records)
    assert all((old['item_id'], old['sample_index']) ==
               (row['item_id'], row['sample_index']) for old, row in zip(prior, records))
    cache = {}
    for old in prior:
        if old.get('source_sha256'):
            cache[(old['item_id'], old['source_sha256'])] = old
    with tempfile.TemporaryDirectory(prefix='arc-code-insample5-verify-') as scratch:
        with outcomes_path.open('a', buffering=1) as stream:
            for index, record in enumerate(records[len(prior):], len(prior)):
                item_id = record['item_id']
                source = source_from_raw(record['raw_code'])
                key = (item_id, hashlib.sha256(source.encode()).hexdigest()) if source else None
                if key is not None and key in cache:
                    outcome = dict(cache[key])
                    outcome['sample_index'] = record['sample_index']
                    outcome['elapsed_seconds_since_start'] = record['elapsed_seconds_since_start']
                    outcome['duplicate_source'] = True
                else:
                    row = dict(record, task_id=item_id)
                    outcome = verify_one(row, challenges, Path(scratch),
                                         str(Path(__file__).resolve().parent / 'bwrap_arc_python_deps.py'))
                    if key is not None:
                        cache[key] = outcome
                outcome['item_id'] = item_id
                outcome['target_ast_equal'] = normalized_ast(record['raw_code']) == normalized_ast(targets[item_id])
                stream.write(json.dumps(outcome, separators=(',', ':')) + '\n')
                prior.append(outcome)
                if (index + 1) % 64 == 0:
                    print(json.dumps({'verified_samples': index + 1,
                                      'training_verified': sum(x['training_ok'] for x in prior)}), flush=True)

    assert len(prior) == 1280
    by_item = []
    for item_id in ids:
        rows = [row for row in prior if row['item_id'] == item_id]
        verified = [row for row in rows if row['training_ok']]
        by_item.append({'item_id': item_id,
                        'source_uuid': next(row['source_uuid'] for row in prompts if row['item_id'] == item_id),
                        'parseable': sum(row['parseable_code'] for row in rows),
                        'training_verified_samples': len(verified),
                        'distinct_verified_sources': len({row['source_sha256'] for row in verified}),
                        'first_verified_sample_index': verified[0]['sample_index'] if verified else None,
                        'first_verified_elapsed_seconds': verified[0]['elapsed_seconds_since_start'] if verified else None,
                        'target_ast_equal_samples': sum(row['target_ast_equal'] for row in rows)})
    curve = [{'elapsed_seconds_since_generator_start': 0.0,
              'samples': 0, 'training_verified_samples': 0,
              'items_with_verified_program': 0}]
    seen = set()
    verified_count = 0
    for index, row in enumerate(prior, 1):
        if row['training_ok']:
            verified_count += 1
            seen.add(row['item_id'])
            curve.append({'elapsed_seconds_since_generator_start': row['elapsed_seconds_since_start'],
                          'samples': index, 'training_verified_samples': verified_count,
                          'items_with_verified_program': len(seen)})
    elapsed = float((ROOT / 'generation/COMPLETED').read_text()) - float((ROOT / 'generation/STARTED').read_text())
    curve.append({'elapsed_seconds_since_generator_start': elapsed,
                  'samples': 1280, 'training_verified_samples': verified_count,
                  'items_with_verified_program': len(seen), 'terminal': True})
    payload = {
        'schema': 'diffusiongemma-code-insample5-host-v1',
        'run_id': plan['run_id'], 'not_an_arc_evaluation_score': True,
        'item_count': 5, 'samples_per_item': 256, 'sample_count': 1280,
        'parseable_samples': sum(row['parseable_code'] for row in prior),
        'training_verified_samples': verified_count,
        'items_with_verified_program': len(seen),
        'target_ast_equal_samples': sum(row['target_ast_equal'] for row in prior),
        'verification_records_sha256': sha(outcomes_path),
        'generator_records_sha256': sha(records_path),
        'host_target_code_sha256': sha(ROOT / 'HOST_TARGET_CODE.json'),
        'generation_seconds': elapsed,
        'per_item': by_item, 'curve': curve,
    }
    assert not (ROOT / 'HOST_DIAGNOSTIC.json').exists()
    (ROOT / 'HOST_DIAGNOSTIC.json').write_text(json.dumps(payload, indent=2) + '\n')
    print(json.dumps({key: payload[key] for key in
                      ('sample_count', 'parseable_samples', 'training_verified_samples',
                       'items_with_verified_program', 'target_ast_equal_samples')}, indent=2))


if __name__ == '__main__':
    main()
