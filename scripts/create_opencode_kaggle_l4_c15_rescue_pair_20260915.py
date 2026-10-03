#!/usr/bin/env python3
"""Prepare, but never dispatch, the conditional physical-L4 rescue pair.

The notebooks replay the frozen GH200 transfer30 seed-20260917 ON/OFF arms on
four physical Kaggle L4s.  Each notebook owns one startup-through-cleanup hour.
They fail closed on a competition rerun and are only eligible for upload after
the preregistered GH200 transfer gate passes.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path('/media/jcole75/8T/arc2026-runs')
PREREG = ROOT / 'docs/experiments/opencode_c15_rescue_transfer30_pair_preregistration_20260915.json'
REFERENCE_BUILDER = ROOT / 'scripts/create_opencode_kaggle_l4_matched_c8_eval30_20260912.py'
BASE_BUILDER = ROOT / 'scripts/create_opencode_kaggle_l4_solver3_submission_20260909.py'
STAGE = ROOT / 'dist/kaggle-kernels-conditional-c15-rescue-l4-20260915'
RECEIPT = ROOT / 'docs/experiments/opencode_c15_rescue_l4_pair_preparation_20260915.json'
MODEL_DATASET = 'jcole75/qwen38-27b-nvfp4-hf-snapshot'
WHEEL_DATASET = 'jcole75/qwen38-vllm0271-cu130-packs-20260822bm'
RUNTIME_DATASET = 'jcole75/arc2026-qwen38-opencode-runtime'
DOCKER_IMAGE = ('gcr.io/kaggle-private-byod/python@sha256:'
                '37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461')
SEED = 20260917
PANEL_SHA = 'b5e0c135ac4932fe3a6933adba686c1d7f00897947e82d4ac323638779691ca9'
QUERY_COUNT = 49
CONCURRENCY = 15
CONTEXT_SIZE = 65536
INTERNAL_SECONDS = 3480.0
ARCHIVE_RESERVE_SECONDS = 180.0
DISPATCH_ORDER = ('off', 'on')


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'cannot import {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def source_row(prereg: dict, arm: str) -> dict:
    rows = [row for row in prereg['runs'] if row['arm'] == arm and row['seed'] == SEED]
    if len(rows) != 1:
        raise RuntimeError(f'expected one frozen {arm} seed-{SEED} source')
    return rows[0]


def prepare_transport(reference, row: dict) -> tuple[Path, dict]:
    source = Path(row['bundle'])
    if subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=source,
                      check=False).returncode:
        raise RuntimeError(f'frozen source manifest failed: {source}')
    plan = json.loads((source / 'PLAN.json').read_text())
    if (plan['run_id'] != row['run_id'] or plan['seed'] != SEED or
            plan['concurrency'] != CONCURRENCY or plan['query_count'] != QUERY_COUNT or
            sha(source / 'challenges.json') != PANEL_SHA):
        raise RuntimeError('frozen GH200 source protocol differs')
    if any(set(query) != {'input'} for task in
           json.loads((source / 'challenges.json').read_text()).values()
           for query in task['test']):
        raise RuntimeError('query label found in frozen challenge bundle')

    target = RUNS / f"{row['run_id']}_kaggle_l4_prepared/bundle"
    if target.parent.exists():
        shutil.rmtree(target.parent)
    shutil.copytree(source, target,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    # COMMANDS.json is emitted by the GH200 outer controller after dispatch.  The
    # immutable preregistration already contains the exact argv, so materialize
    # that same wire here before applying transport-only L4 adaptations.
    (target / 'COMMANDS.json').write_text(json.dumps({
        'schema': 'opencode-kaggle-frozen-command-v1',
        'source': str(PREREG.relative_to(ROOT)),
        'source_run_id': row['run_id'],
        'actual_argv': row['argv'],
    }, indent=2, sort_keys=True) + '\n')
    (target / 'SHA256SUMS').unlink()
    bridge = reference.patch_bridge_transport(target)
    probe = reference.V5 / 'scripts/probe_opencode_proot_native_tools.py'
    shutil.copy2(probe, target / 'scripts/probe_opencode_proot_native_tools.py')
    transport = {
        'schema': 'opencode-l4-c15-rescue-transport-v1',
        'source_run_id': row['run_id'],
        'source_manifest_sha256': row['manifest_sha256'],
        'frozen_command_source_sha256': sha(PREREG),
        'bridge_backport': bridge,
        'added_trusted_preflight_only': 'scripts/probe_opencode_proot_native_tools.py',
        'solver_policy_preserved': True,
        'query_labels_embedded': False,
    }
    (target / 'KAGGLE_TRANSPORT_RECEIPT.json').write_text(
        json.dumps(transport, indent=2, sort_keys=True) + '\n')
    files = sorted(p for p in target.rglob('*') if p.is_file() and p.name != 'SHA256SUMS')
    (target / 'SHA256SUMS').write_text(''.join(
        f'{sha(path)}  {path.relative_to(target)}\n' for path in files))
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=target, check=True)
    return target, plan


def replace_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise RuntimeError(f'expected one notebook anchor, got {source.count(old)}: {old[:80]!r}')
    return source.replace(old, new, 1)


def adapt_notebook_source(reference, source: str, arm: str) -> str:
    # First apply the already physically validated PRoot/compaction/scorer path.
    source = reference.patch_source(source)
    source = replace_once(source,
        '        if not HIDDEN_RERUN and len(attached) >= 30:\n'
        '            ordered_all = sorted(attached)\n'
        '            random.Random(1846).shuffle(ordered_all)\n'
        '            selected_ids = ordered_all[:30]\n'
        '            challenges = {task_id: attached[task_id] for task_id in selected_ids}\n'
        '        else:\n'
        '            challenges = attached',
        '        if not HIDDEN_RERUN and len(attached) >= 30:\n'
        '            selected_ids = list(META["public_task_ids"])\n'
        '            challenges = {task_id: attached[task_id] for task_id in selected_ids}\n'
        '        else:\n'
        '            challenges = attached')
    source = replace_once(source,
        '"selection": "first 30 after random.Random(1846).shuffle(sorted(public_task_ids))",\n'
        '            "attached_task_count": len(challenges),\n'
        '            "task_order_seed": 1846,',
        '"selection": "exact preregistered transfer30 task IDs in frozen order",\n'
        '            "attached_task_count": len(challenges),\n'
        '            "task_order_seed": None,')
    source = source.replace('concurrency != 8', f'concurrency != {CONCURRENCY}')
    source = source.replace('ids, 8, budget, challenges',
                            f'ids, {CONCURRENCY}, budget, challenges')
    source = source.replace('frozen GH200 c8 panel', 'frozen GH200 c15 transfer30 panel')
    source = source.replace('qwen38-l4-tp4-context262144-v2',
                            'qwen38-l4-tp4-context65536-c15-v1')
    source = source.replace('"--max-model-len", "262144"',
                            '"--max-model-len", "65536"')
    if source.count('env["ARC_OPENCODE_SAMPLING_SEED"] = "20260910"') != 2:
        raise RuntimeError('reference model-seed anchors changed')
    source = source.replace('env["ARC_OPENCODE_SAMPLING_SEED"] = "20260910"',
                            f'env["ARC_OPENCODE_SAMPLING_SEED"] = "{SEED}"')
    if f'ids, {CONCURRENCY}, budget, challenges' not in source:
        raise RuntimeError('c15 runner dispatch was not installed')
    if '"--max-model-len", "65536"' not in source:
        raise RuntimeError('65K L4 server context was not installed')
    compile(source, f'<c15-rescue-{arm}-l4-notebook>', 'exec')
    return source


def build_arm(reference, base_builder, canonical_worker: Path,
              prereg: dict, arm: str) -> dict:
    row = source_row(prereg, arm)
    bundle, plan = prepare_transport(reference, row)
    base = base_builder.load_base()
    base.BUNDLE_ROOT = bundle
    bundle_raw = base.bundle_archive()
    worker_source = canonical_worker.read_text(encoding='utf-8')
    strict_ids = 'not isinstance(solutions, dict) or set(solutions) != set(task_ids)'
    if worker_source.count(strict_ids) != 1:
        raise RuntimeError('public scorer validation anchor changed')
    worker_path = bundle.parent / 'score_public_subset_worker.py'
    worker_path.write_text(worker_source.replace(
        strict_ids, 'not isinstance(solutions, dict) or not set(task_ids).issubset(solutions)', 1))
    base_builder.PUBLIC_SCORE_WORKER_PATH = worker_path

    run_id = f'opencode_l4x4_c15_transfer_{arm}_seed{SEED}_hour_20260915'
    metadata = {
        'run_id': run_id,
        'scope': 'private visible ARC-AGI-2 fixed transfer30 physical-L4 diagnostic',
        'arm': arm,
        'frozen_run_id': row['run_id'],
        'frozen_challenge_sha256': PANEL_SHA,
        'frozen_plan_sha256': sha(bundle / 'PLAN.json'),
        'frozen_command_sha256': sha(bundle / 'COMMANDS.json'),
        'transport_manifest_sha256': sha(bundle / 'SHA256SUMS'),
        'bundle_archive_sha256': hashlib.sha256(bundle_raw).hexdigest(),
        'model_dataset': MODEL_DATASET,
        'wheel_dataset': WHEEL_DATASET,
        'runtime_dataset': RUNTIME_DATASET,
        'model_config_sha256': base.MODEL_CONFIG_SHA256,
        'wheel_manifest_sha256': base.WHEEL_MANIFEST_SHA256,
        'training_task_ids': [],
        'public_task_ids': list(json.loads((bundle / 'challenges.json').read_text())),
        'public_panel_sha256': PANEL_SHA,
        'training_panel_sha256': None,
        'docker_image': DOCKER_IMAGE,
        'expected_public_task_count': 30,
        'expected_public_query_count': QUERY_COUNT,
        'task_order_seed': None,
        'concurrency': CONCURRENCY,
        'context_size': CONTEXT_SIZE,
        'root_output_limit': 32768,
        'public_score_child_only': True,
        'public_scorer_worker_sha256': sha(worker_path),
        'generation_query_labels_read': False,
        'hidden_rerun_enabled': False,
        'visible_max_seconds': INTERNAL_SECONDS,
        'visible_archive_reserve_seconds': ARCHIVE_RESERVE_SECONDS,
        'hidden_max_seconds': INTERNAL_SECONDS,
        'hidden_archive_reserve_seconds': ARCHIVE_RESERVE_SECONDS,
        'source_plan_seed': plan['seed'],
        'conditional_gate': 'GH200 transfer30 promotion gate must pass before upload',
    }
    source = adapt_notebook_source(
        reference, base_builder.submission_source(base, bundle_raw, metadata), arm)
    notebook_name = f'arc2026-opencode-l4x4-c15-rescue-{arm}-s17-hour-20260915.ipynb'
    slug = f'opencode-l4-c15-rescue-{arm}-s17-hour'
    kernel_dir = STAGE / slug
    kernel_dir.mkdir(parents=True, exist_ok=True)
    notebook_path = kernel_dir / notebook_name
    notebook = {
        'cells': [
            {'cell_type': 'markdown', 'metadata': {}, 'source': [
                f'# Conditional physical four-L4 c15 rescue {arm.upper()} diagnostic\n',
                'This private visible-evaluation notebook replays the frozen transfer30 panel. '
                'It is not a competition submission and must not be uploaded unless the GH200 '
                'transfer gate passes. Startup, inference, persistence, and cleanup share one hour.\n']},
            {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
             'source': source.splitlines(keepends=True)},
        ],
        'metadata': {
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python', 'version': '3.12'},
            'arc2026_c15_rescue_l4': metadata,
            'kaggle': {
                'accelerator': 'nvidiaL4',
                'dataSources': [
                    {'source': MODEL_DATASET, 'datasetId': 0},
                    {'source': WHEEL_DATASET, 'datasetId': 1},
                    {'source': RUNTIME_DATASET, 'datasetId': 2},
                ],
                'dockerImagePinnings': [DOCKER_IMAGE],
                'isGpuEnabled': True,
                'isInternetEnabled': False,
                'language': 'python',
                'sourceType': 'notebook',
            },
        },
        'nbformat': 4,
        'nbformat_minor': 5,
    }
    notebook_path.write_text(json.dumps(notebook, indent=1) + '\n')
    kernel_metadata = {
        'id': f'jcole75/{slug}',
        'title': f'OpenCode L4 c15 rescue {arm.upper()} s17 hour',
        'code_file': notebook_name,
        'language': 'python',
        'kernel_type': 'notebook',
        'is_private': True,
        'enable_gpu': True,
        'enable_tpu': False,
        'enable_internet': False,
        'dataset_sources': [MODEL_DATASET, WHEEL_DATASET, RUNTIME_DATASET],
        'competition_sources': ['arc-prize-2026-arc-agi-2'],
        'kernel_sources': [],
        'model_sources': [],
        'machine_shape': 'NvidiaL4',
        'docker_image': DOCKER_IMAGE,
    }
    (kernel_dir / 'kernel-metadata.json').write_text(
        json.dumps(kernel_metadata, indent=2) + '\n')
    return {
        'arm': arm,
        'source_run_id': row['run_id'],
        'source_manifest_sha256': row['manifest_sha256'],
        'notebook': str(notebook_path.relative_to(ROOT)),
        'notebook_sha256': sha(notebook_path),
        'kernel_metadata': str((kernel_dir / 'kernel-metadata.json').relative_to(ROOT)),
        'kernel_metadata_sha256': sha(kernel_dir / 'kernel-metadata.json'),
        'kernel_slug': kernel_metadata['id'],
        'machine_shape': kernel_metadata['machine_shape'],
        'accelerator': notebook['metadata']['kaggle']['accelerator'],
        'transport_manifest_sha256': metadata['transport_manifest_sha256'],
    }


def main() -> None:
    prereg = json.loads(PREREG.read_text())
    if (prereg['panel_sha256'] != PANEL_SHA or prereg['query_count'] != QUERY_COUNT or
            prereg['concurrency'] != CONCURRENCY or prereg['query_labels_deployed'] is not False):
        raise RuntimeError('GH200 transfer preregistration changed')
    reference = load(REFERENCE_BUILDER, '_l4_c8_reference')
    base_builder = load(BASE_BUILDER, '_l4_base_builder')
    canonical_worker = Path(base_builder.PUBLIC_SCORE_WORKER_PATH)
    arms = [build_arm(reference, base_builder, canonical_worker, prereg, arm)
            for arm in DISPATCH_ORDER]
    receipt = {
        'schema': 'opencode-c15-rescue-physical-l4-pair-preparation-v1',
        'status': 'prepared_conditional_not_uploaded_not_run',
        'prepared_unix': time.time(),
        'eligibility_gate': prereg['promotion_gate'],
        'dispatch_order': list(DISPATCH_ORDER),
        'seed': SEED,
        'panel_sha256': PANEL_SHA,
        'task_count': 30,
        'query_count': QUERY_COUNT,
        'concurrency': CONCURRENCY,
        'continuous_admission': True,
        'context_size': CONTEXT_SIZE,
        'provider_limit_seconds_each': 3600,
        'internal_seconds_each': INTERNAL_SECONDS,
        'archive_reserve_seconds_each': ARCHIVE_RESERVE_SECONDS,
        'maximum_daily_four_l4_wall_seconds_if_both_run': 7200,
        'query_labels_deployed_to_solver': False,
        'competition_rerun_refused': True,
        'upload_or_dispatch_performed': False,
        'arms': arms,
        'limit': ('Prepared physical-hardware diagnostic only. It makes no runtime or score claim '
                  'until both notebooks run successfully after the GH200 gate passes.'),
    }
    RECEIPT.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
