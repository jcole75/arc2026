#!/usr/bin/env python3
"""Build new immutable wave-2 bundles from a verified copy of retry1 runtime."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(folder):
    (folder / 'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(folder)}\n'
        for p in sorted(folder.rglob('*')) if p.is_file() and p.name != 'SHA256SUMS' and '__pycache__' not in p.parts))


def main():
    runtime = ROOT / 'eval_out/opencode_board_encoding_wave2_runtime_20260905'
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=runtime, check=True)
    old_runtime_manifest = sha(runtime / 'SHA256SUMS')
    spec = importlib.util.spec_from_file_location('old_runner', runtime / 'src/modules/opencode_arc_runner.py')
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    spec = importlib.util.spec_from_file_location('new_runner', ROOT / 'src/modules/opencode_arc_runner.py')
    new = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(new)
    tasks = json.loads((ROOT / 'data/arc-agi-2_training_challenges.json').read_text())
    for task in tasks.values():
        for encoding in ('digits', 'lowercase', 'uppercase'):
            assert old.build_task_user_prompt(task, board_encoding=encoding) == new.build_task_user_prompt(task, board_encoding=encoding)
    for name in ('src/modules/opencode_arc_runner.py', 'scripts/observe_opencode_publications.py'):
        shutil.copyfile(ROOT / name, runtime / name)
    freeze(runtime)
    panels = ROOT / 'eval_out/opencode_board_encoding_wave2_panels_20260905'
    dev = json.loads((panels / 'development/challenges.json').read_text())
    excluded = []
    for directory in ('opencode_board_encoding_panels_20260905', 'opencode_board_encoding_panels_retry1_20260905'):
        for role in ('development', 'confirmation'):
            excluded += list(json.loads((ROOT / 'eval_out' / directory / role / 'challenges.json').read_text()).values())
    canonical = lambda t: json.dumps(t, sort_keys=True, separators=(',', ':'))
    assert not {canonical(t) for t in dev.values()} & {canonical(t) for t in excluded}
    plan = {
        'schema': 'opencode-encoding-wave2-v1', 'date': '2026-09-05',
        'encodings': ['digits', 'border_case', 'punctuation'], 'replicates': 2,
        'arm_order': [f'{enc}-r{rep}' for rep in (0, 1) for enc in ('digits', 'border_case', 'punctuation')],
        'seed': [20260905, 20260906], 'concurrency': 4, 'startup_inclusive_budget_seconds': 3600,
        'model': 'Qwen3.8-27B-NVFP4', 'policy': 'original OpenCode',
        'border_case': 'A-J on outermost rows/columns; a-j inside; case does not change color',
        'punctuation_alphabet': '.,:;!?@#$%',
        'training_source': 'data/arc-agi-2_training_challenges.json',
        'development_task_ids': list(dev), 'development_queries': sum(len(t['test']) for t in dev.values()),
        'selection': 'Fresh next 16 IDs from prior frozen eligible hash order, excluding both earlier encoding splits and prior collection/training exclusions',
        'eval_source': 'data/arc-agi-2_evaluation_challenges.json',
        'eval_panel': 'Same 15 smallest visible-cell tasks outside holdout30 as wave1; reused exploratory transfer check',
        'eval_policy': 'Both candidates plus digits, two replicates each, regardless of screen quality; no intervening prompt edits',
        'promotion': False, 'gate': 'Existing paired gate reported diagnostically; independent confirmation needed before promotion',
        'visibility': 'Local per-completed-task scores and partial reported token counters; no query labels sent to GH200',
        'observer_amendment': 'Wait for a coherent final capture after GENERATION_FROZEN before cleanup. Actual observation timestamp retained; receipts after cutoff excluded.',
        'prior_runtime_manifest_sha256': old_runtime_manifest, 'runtime_manifest_sha256': sha(runtime / 'SHA256SUMS'),
        'old_encoding_prompts_verified_unchanged_on_training_tasks': len(tasks),
        'no_exact_visible_task_duplicate_with_earlier_encoding_panels': True,
    }
    local = ROOT / 'eval_out/opencode_board_encoding_wave2_coordinator_20260905'
    local.mkdir(exist_ok=False)
    (local / 'PLAN.json').write_text(json.dumps(plan, indent=2) + '\n')
    for panel, source, slug in [('development', panels / 'development', 'wave2dev'),
                                ('confirmation', ROOT / 'eval_out/opencode_board_encoding_eval15_20260905', 'wave2eval')]:
        target = local / panel
        target.mkdir()
        for name in ('challenges.json', 'split_manifest.json', 'EVALUATION_PANEL'):
            shutil.copyfile(source / name, target / name)
        for name in ('run_opencode_champion_arm.sh', 'run_opencode_encoding_wave2.sh'):
            shutil.copyfile(ROOT / 'scripts' / name, target / name)
        shutil.copyfile(local / 'PLAN.json', target / 'PLAN.json')
        freeze(target)
    for name in ('coordinate_opencode_encoding_wave2.py', 'coordinate_opencode_board_encodings.py',
                 'score_opencode_cutoff_snapshots.py', 'assess_opencode_board_encodings.py',
                 'analyze_opencode_candidate_delivery.py'):
        shutil.copyfile(ROOT / 'scripts' / name, local / name)
    shutil.copyfile(runtime / 'src/modules/opencode_arc_runner.py', local / 'opencode_arc_runner.py')
    freeze(local)
    (ROOT / 'docs/experiments/opencode_encoding_wave2_plan_20260905.json').write_text(json.dumps(plan, indent=2) + '\n')
    print(json.dumps({'runtime_sha256': sha(runtime / 'SHA256SUMS'), 'coordinator_sha256': sha(local / 'SHA256SUMS'), 'tasks': list(dev)}))


if __name__ == '__main__':
    main()
