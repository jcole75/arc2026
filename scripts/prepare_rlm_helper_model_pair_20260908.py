"""Freeze a matched helper-route experiment; never dispatch or read query labels."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.prepare_rlm_matched_public_pair import verified_files
from scripts.opencode_matched_eval_policy import build_generation_command


SOURCE_MANIFEST = '0b211a9f43252432964d54082daa10fc2c3bd8062687ba13afc21714e4714049'
OVERLAYS = (
    'scripts/eval_opencode_precommit_reconcile_arc2.py',
    'scripts/run_nvarc_opencode_fallback.py',
    'scripts/arc_training_repl.py',
    'scripts/arc_rlm_support.py',
    'scripts/opencode_early_snapshot_queue.py',
    'scripts/opencode_rlm_pseudocode_handoff.py',
    'src/modules/opencode_arc_runner.py',
    'src/modules/landlock_rlm_relay_20260908.py',
)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def prepare(repo: Path, destination: Path):
    if destination.exists():
        raise ValueError('Refusing to replace a prepared experiment')
    source = repo / 'eval_out/opencode_rlm_matched_public_pairs_20260908/random15/bundle_public_priority'
    if sha((source / 'SHA256SUMS').read_bytes()) != SOURCE_MANIFEST:
        raise ValueError('Unexpected source manifest')
    frozen = verified_files(source)
    tasks = json.loads(frozen['challenges.json'])
    receipt = json.loads(frozen['INPUT_RECEIPT.json'])
    if (len(tasks) != 15 or sha(frozen['challenges.json']) != receipt['challenge_sha256']
            or any(set(t) != {'train', 'test'} for t in tasks.values())
            or any(set(p) != {'input'} for t in tasks.values() for p in t['test'])):
        raise ValueError('Expected the fixed 15-task prompt-only challenge panel')
    run_id = 'opencode_rlm_helper_model_pair_random15_20260908'
    base = Path('/lambda/nfs/east-3/arc2026-drm')
    remote_bundle = base / 'bundles' / run_id
    remote_output = base / 'runs' / run_id
    source_plan = json.loads(frozen['PLAN.json'])
    plan = {key: source_plan[key] for key in (
        'python', 'opencode', 'model_id', 'root_context_size', 'root_output_limit',
        'concurrency', 'seed', 'public_eval_comparison', 'run_deadline',
        'root_task_deadline', 'query_outputs_on_remote')}
    plan.update(
        schema='opencode-matched-helper-model-pair-v1', run_id=run_id,
        status='prepared_not_dispatched', capture_port=8034,
        panel='random15', challenge_sha256=receipt['challenge_sha256'],
        task_ids=list(tasks), task_count=15, query_count=receipt['query_count'],
        known_training_collection_overlap_ids=receipt['known_training_collection_overlap_ids'],
        historically_untouched=False, helper_max_tokens=32768,
        helper_wall_seconds=None, opencode_bash_default_timeout_ms=300000,
        helper_calls_per_task=2, root_compaction_policy='default',
        major_factor='Helper endpoint and model identity only',
        lifecycle_required={
            'dispatch_allowed': False,
            'reason': 'Dual-server admission, ownership, capture and checkpoint lifecycle not yet verified for this budget envelope',
            'root_model_port': 8032, 'helper_model_port': 8033,
            'root_capture_port': 8034, 'helper_capture_port': 8035,
            'same_two_models_resident_in_both_arms': True,
            'sequential_arms_with_fresh_run_owned_servers': True,
            'charge_both_server_startups_and_preflight_to_each_arm': True,
            'require_empty_gpu_before_start': True,
            'record_kv_pressure_preemptions_and_request_concurrency': True,
        },
        promotion_target={'official_top2_points': 6.0, 'max_wall_seconds': 1050.2663223743439},
        limitations=[
            'Local 9B Q4 helper delivery does not prove BF16 GH200 capacity or speed.',
            '32768 is a request cap, not a guarantee of a final answer.',
            'Explicit per-tool timeouts can override the 300-second Bash default.',
            'Warm caches and stochastic trajectories require matched repeat/confirmation.',
            'This co-resident helper ablation is not a matched timing comparison to the older single-server original baseline.',
            'Frozen original and RLM references remain unchanged; this pair uses the current helper-capable runtime.',
        ],
    )
    commands = {}
    for name, port, model in (('helper27', 8034, plan['model_id']), ('helper9', 8035, 'qwen35-9b')):
        command = build_generation_command(
            plan, {'name': name, 'policy': 'rlm', 'vision': False},
            remote_output / name, remote_bundle)
        command += ['--rlm-helper-base-url', f'http://127.0.0.1:{port}',
                    '--rlm-helper-model-id', model,
                    '--rlm-helper-max-tokens', '32768', '--rlm-helper-wall-seconds', 'none',
                    '--opencode-bash-default-timeout-ms', '300000']
        commands[name] = {'argv': command, 'env': {'ARC_OPENCODE_SAMPLING_SEED': str(plan['seed'])}}
    # Copy an explicit allowlist of prompt-only inputs and source files. Never
    # copy output directories, score receipts, candidates or query solutions.
    payloads = {n: raw for n, raw in frozen.items() if n.startswith(('scripts/', 'src/'))
                or n in ('challenges.json', 'empty_baseline.json', 'INPUT_RECEIPT.json', 'SOURCE_PANEL_MANIFEST.json')}
    # Old controllers do not implement this new plan and must not be launchable.
    for name in ('scripts/run_rlm_vision_pair.py', 'scripts/run_rlm_shared_pair.py'):
        payloads.pop(name, None)
    changes = []
    for name in OVERLAYS:
        raw = (repo / name).read_bytes()
        changes.append({'path': name, 'before_sha256': sha(payloads[name]) if name in payloads else None,
                        'after_sha256': sha(raw)})
        payloads[name] = raw
    provenance = {'source_manifest_sha256': SOURCE_MANIFEST, 'runtime_overlays': changes,
                  'query_solution_files_read': False, 'gpu_action': False,
                  'status': 'prepared_not_dispatched'}
    for name, value in [('PLAN.json', plan), ('COMMANDS.json', commands), ('PROVENANCE.json', provenance)]:
        payloads[name] = (json.dumps(value, indent=2) + '\n').encode()
    for name, raw in payloads.items():
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    manifest = ''.join(f'{sha(raw)}  {name}\n' for name, raw in sorted(payloads.items()))
    (destination / 'SHA256SUMS').write_text(manifest)
    verified_files(destination)
    return {'status': plan['status'], 'bundle': str(destination),
            'manifest_sha256': sha(manifest.encode()), 'file_count': len(payloads)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(Path(__file__).resolve().parents[1], args.destination), indent=2))
