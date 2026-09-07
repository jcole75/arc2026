#!/usr/bin/env python3
"""Freeze a label-blind public-training teacher pilot and minimal remote bundle."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    repo = Path(__file__).resolve().parents[1]
    out = args.output.resolve()
    if out.exists():
        raise SystemExit('refusing to overwrite bundle')
    training_path = repo / 'data/arc-agi-2_training_challenges.json'
    evaluation_path = repo / 'data/arc-agi-2_evaluation_challenges.json'
    training = json.loads(training_path.read_text())
    exclusions = set(json.loads(evaluation_path.read_text()))
    sources = {}
    metadata = sorted(set(
        list((repo / 'docs/experiments').glob('*.json'))
        + list((repo / 'docs/experiments').glob('*.md'))
        + list((repo / 'docs/experiments').glob('*.txt'))
        + list((repo / 'eval_out').glob('*/panel*.json'))
        + list((repo / 'eval_out').glob('*/manifest.json'))
    ))
    for path in metadata:
        if path.stat().st_size > 4_000_000:
            raise ValueError(f'unexpectedly large panel metadata: {path}')
        exclusions.update(re.findall(r'(?<![0-9a-f])[0-9a-f]{8}(?![0-9a-f])', path.read_text(errors='replace')))
        sources[str(path.relative_to(repo))] = sha(path)
    salt = 'opencode-pro-20260904-public-train-v1'
    eligible = sorted(set(training) - exclusions, key=lambda t: hashlib.sha256(f'{salt}:{t}'.encode()).hexdigest())
    if len(eligible) < 36:
        raise ValueError('not enough eligible IDs')
    development, confirmation, pool = eligible[:16], eligible[16:32], eligible[32:]
    selected = pool[:4]
    out.mkdir(parents=True)
    (out / 'data').mkdir()
    def dump(name, value):
        (out / name).write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    challenges = {t: {'train': training[t]['train'], 'test': [{'input': q['input']} for q in training[t]['test']]} for t in selected}
    assert not any('output' in q for task in challenges.values() for q in task['test'])
    assert not (set(selected) & (set(development) | set(confirmation) | exclusions))
    dump('data/challenges.json', challenges)
    dump('data/empty_baseline.json', {t: [{'attempt_1': [[0]], 'attempt_2': [[0]]} for q in challenges[t]['test']] for t in selected})
    dump('data/panel.json', {
        'protocol': 'arc-label-free-fixed-panels-v1',
        'source': {'sha256': sha(out / 'data/challenges.json'), 'task_count': len(challenges)},
        'dev_task_ids': selected, 'confirm_task_ids': [], 'role': 'teacher_training_collection_only',
    })
    sys.path.insert(0, str(repo / 'scripts'))
    from run_nvarc_opencode_fallback import load_task_panel
    load_task_panel(out / 'data/panel.json', panel='dev',
                    challenges_path=out / 'data/challenges.json', challenges=challenges)
    dump('split_manifest.json', {
        'schema': 'opencode-pro-public-train-split-v1', 'salt': salt,
        'selection': 'salted ID hash only; excludes official evaluation IDs and all IDs mentioned in frozen metadata',
        'source_sha256': sha(training_path), 'evaluation_source_sha256': sha(evaluation_path),
        'metadata_sha256': sources, 'excluded_ids': sorted(exclusions),
        'development_ids': development, 'confirmation_ids': confirmation,
        'training_pool_ids': pool, 'pilot_ids': selected,
        'query_labels_in_bundle': False,
        'family_disjointness': 'not established for public tasks; required for future synthetic expansion',
        'historical_coverage': 'bounded metadata inventory; no claim of an exhaustive historical trajectory audit',
    })
    files = [
        'scripts/run_nvarc_opencode_fallback.py', 'scripts/eval_opencode_precommit_reconcile_arc2.py',
        'scripts/arc_eval_parse.py', 'scripts/capture_openai_http_traffic.py',
        'scripts/build_opencode_state_action_journal.py', 'scripts/analyze_opencode_state_action_journal_efficiency.py',
        'scripts/build_opencode_full_context_verifier_awbc_corpus.py',
        'scripts/run_opencode_pro_phase0.sh',
        'src/__init__.py', 'src/modules/__init__.py', 'src/modules/opencode_arc_runner.py',
        'src/modules/nvarc_opencode_ensemble.py', 'src/modules/arc_tools.py',
        'docs/experiments/opencode_pro_research_program_20260904.md',
    ]
    for rel in files:
        target = out / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo / rel, target)
    paths = sorted(p for p in out.rglob('*') if p.is_file())
    (out / 'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(out)}\n' for p in paths))
    print(json.dumps({'bundle': str(out), 'manifest_sha256': sha(out / 'SHA256SUMS'), 'eligible': len(eligible), 'pilot_ids': selected, 'query_count': sum(len(v['test']) for v in challenges.values())}))


if __name__ == '__main__':
    main()
