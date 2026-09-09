"""Prepare, but do not dispatch, paired original/RLM public-eval bundles."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verified_files(folder):
    files = {}
    for line in (folder / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        name = name.lstrip('*')
        path = Path(name)
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('Unsafe manifest path')
        data = (folder / path).read_bytes()
        if sha(data) != digest:
            raise ValueError(f'Manifest mismatch: {name}')
        files[name] = data
    return files


def prepare(repo, output):
    if output.exists():
        raise ValueError('Refusing to replace a prepared comparison')
    source = repo / 'eval_out/opencode_rlm_summary_pair_training15_20260908/bundle_shared_slots'
    expected = '97e859a81c7b91a4a2e8c4fcd9468e19eb9dadd5d28bcb0089f5e903a828d5e8'
    if sha((source / 'SHA256SUMS').read_bytes()) != expected:
        raise ValueError('Unexpected source runtime manifest')
    frozen = verified_files(source)
    base_plan = json.loads(frozen['PLAN.json'])
    from opencode_matched_eval_policy import build_generation_command
    from run_rlm_vision_pair import validate_public_inputs
    results = []
    predecessor = '/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm_all9b_training15_20260908'
    for index, panel in enumerate(('random15', 'confirmation15')):
        inputs = repo / 'eval_out/opencode_public_eval_matched_next_20260908' / panel
        data = verified_files(inputs)
        receipt = json.loads(data['INPUT_RECEIPT.json'])
        tasks = json.loads(data['challenges.json'])
        if len(tasks) != 15 or any(set(p) != {'input'} for t in tasks.values() for p in t['test']):
            raise ValueError('Expected exactly 15 prompt-only tasks')
        run_id = f'opencode_rlm_matched_{panel}_20260908'
        remote = f'/lambda/nfs/east-3/arc2026-drm/runs/{run_id}'
        plan = {key: base_plan[key] for key in (
            'model_id', 'model', 'source_container', 'python', 'opencode',
            'root_context_size', 'root_output_limit', 'server_context_limit',
            'kv_cache_bytes', 'expected_source_image', 'expected_source_command',
            'expected_source_mounts', 'max_images')}
        arms = [{'name': 'original', 'policy': 'original', 'vision': False},
                {'name': 'rlm', 'policy': 'rlm', 'vision': False}]
        if index:
            arms.reverse()
        plan.update(experiment=run_id, run_id=run_id, public_eval_comparison=True,
            status_at_freeze='prepared_not_dispatched', remote_output=remote,
            container=f'arc-rlm-matched-{panel}-20260908', model_port=8016 + index * 2,
            capture_port=8017 + index * 2, predecessor=predecessor,
            predecessor_success_marker='TERMINAL',
            predecessor_failure_policy='continue_independent_after_terminal',
            seed=receipt['paired_generation_seed'], concurrency=15, arms=arms,
            task_ids=list(tasks), task_count=15, query_count=receipt['query_count'],
            challenge_sha256=receipt['challenge_sha256'], source='ARC-AGI-2 public evaluation',
            panel=panel, query_outputs_on_remote=False, root_task_deadline=None,
            run_deadline=None, compaction_policy='default',
            official_top2_target_points=6.0, runtime_target_ratio_to_matched_original=0.5,
            historical_reference_checkpoint_seconds=1388.45,
            historical_checkpoint_is_promotion_gate=False,
            timing='Sequential server restarts; startup and synthetic preflight charged to each arm. Report wall time and checkpoint curves. Compare target against same-panel original, not historical 1388.45 seconds.',
            comparison_limits='Order is original/RLM on random15 and RLM/original on confirmation15. Warm filesystem/compile caches can persist across restarts; this is not a replicated cold-host benchmark. Policies differ as a package. Original policy stage caps are retained and disclosed; no outer cutoff is introduced.',
            learning_exposure=receipt['known_training_collection_overlap_ids'],
            historically_untouched=False, query_answers_used_for_selection=False,
            frozen_source_manifest_sha256=expected,
            candidate_selection='Default text RLM reference, fixed before this public comparison. No selection using this comparison or confirmation labels.')
        # Check commands before creating any output; this executes no solver.
        validate_public_inputs(plan, inputs)
        commands = {arm['name']: build_generation_command(plan, arm, Path(remote) / arm['name'],
                    Path(f'/lambda/nfs/east-3/arc2026-drm/bundles/{run_id}')) for arm in arms}
        files = {name: payload for name, payload in frozen.items()
                 if name.startswith(('scripts/', 'src/'))}
        for name in ('scripts/run_rlm_vision_pair.py', 'scripts/opencode_matched_eval_policy.py'):
            files[name] = (repo / name).read_bytes()
        files.update({name: data[name] for name in ('challenges.json', 'empty_baseline.json',
                      'SOURCE_PANEL_MANIFEST.json', 'INPUT_RECEIPT.json')})
        files['PLAN.json'] = (json.dumps(plan, indent=2) + '\n').encode()
        files['COMMANDS.json'] = (json.dumps(commands, indent=2) + '\n').encode()
        folder = output / panel / 'bundle'
        for name, payload in files.items():
            target = folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
        manifest = ''.join(f'{sha(payload)}  {name}\n' for name, payload in sorted(files.items()))
        (folder / 'SHA256SUMS').write_text(manifest)
        # Host scoring artifacts live outside the transferable solver bundle.
        for name in ('PLAN.json', 'challenges.json'):
            (folder.parent / name).write_bytes(files[name])
        results.append({'panel': panel, 'status': 'prepared_not_dispatched',
                        'manifest_sha256': sha(manifest.encode()), 'bundle': str(folder)})
        predecessor = remote
    (output / 'PREPARATION_RECEIPT.json').write_text(json.dumps(results, indent=2) + '\n')
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(Path(__file__).resolve().parents[1], args.output.resolve()), indent=2))
