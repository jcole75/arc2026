#!/usr/bin/env python3
"""Audit failed generated programs and validate the host verifier in isolation."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import tempfile

from scripts.score_diffusiongemma_code_multisample_holdout15 import verify_one


ROOT = Path('/media/jcole75/8T/arc2026-runs/diffusiongemma-code-expanded-arc1eval15-20260913')
OUT = ROOT / 'PAIR_FAILURE_AUDIT.json'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    challenges = json.loads((ROOT / 'data/challenges.json').read_text())
    records = [json.loads(line) for line in (ROOT / 'VERIFICATION.jsonl').read_text().splitlines()]
    assert len(records) == 3840
    assert not any(row['training_ok'] for row in records)
    counts = Counter()
    individual_pairs = Counter()
    common_errors = Counter()
    for row in records:
        error = row.get('error') or ''
        if not row['parseable_code']:
            counts['unparseable_transform'] += 1
            continue
        if 'FAILED on training pairs:' not in error:
            counts['failed_before_pair_execution'] += 1
            continue
        failures = re.findall(r'training pair (\d+): (MISMATCH|ERROR)', error)
        expected = len(challenges[row['task_id']]['train'])
        assert {int(index) for index, _ in failures} == set(range(expected)), (
            row['task_id'], row['sample_index'], error[:300])
        counts['executed_programs_failing_every_pair'] += 1
        for _, status in failures:
            individual_pairs[status] += 1
        if 'ERROR' in {status for _, status in failures}:
            match = re.search(r'training pair \d+: ERROR ([^\n]+)', error)
            if match:
                common_errors[match.group(1)[:120]] += 1

    # Harness-only sentinel. It uses visible TRAIN inputs/outputs and is never
    # a model candidate, a submitted prediction, or a query-label oracle.
    sentinels = []
    with tempfile.TemporaryDirectory(prefix='arc-code-verifier-sentinel-') as scratch:
        for task_id, task in challenges.items():
            code = 'def transform(grid):\n'
            for pair in task['train']:
                code += f'    if grid == {pair["input"]!r}:\n        return {pair["output"]!r}\n'
            code += '    return grid\n'
            sentinel = verify_one({'task_id': task_id, 'sample_index': 999999,
                                   'elapsed_seconds_since_start': 0, 'raw_code': code},
                                  challenges, Path(scratch),
                                  str(Path(__file__).resolve().parent / 'bwrap_arc_python_deps.py'))
            assert sentinel['parseable_code'] and sentinel['training_ok'], task_id
            assert isinstance(sentinel['predictions'], list)
            sentinels.append({'task_id': task_id,
                              'source_sha256': hashlib.sha256(code.encode()).hexdigest(),
                              'training_ok': True})
    payload = {
        'schema': 'diffusiongemma-code-pair-failure-audit-v1',
        'run_id': 'opencode_diffusiongemma_code_expanded_arc1eval15_20260913',
        'challenge_sha256': sha(ROOT / 'data/challenges.json'),
        'verification_sha256': sha(ROOT / 'VERIFICATION.jsonl'),
        'sample_count': len(records), 'counts': dict(counts),
        'individual_pair_failures': dict(individual_pairs),
        'common_execution_errors': common_errors.most_common(10),
        'sentinel_training_ok_count': len(sentinels),
        'sentinel_count': len(challenges),
        'sentinels': sentinels,
        'sentinel_uses_visible_training_pairs_only': True,
        'sentinel_not_used_for_candidate_selection_or_query_scoring': True,
    }
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    print(json.dumps(payload, indent=2))


if __name__ == '__main__':
    main()
