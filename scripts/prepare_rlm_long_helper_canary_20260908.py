"""Prepare a synthetic long-helper admission bundle without dispatching it."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts import run_rlm_mixed_helper_gpu_smoke as smoke
from scripts.prepare_rlm_matched_public_pair import verified_files


def prepare(repo, destination):
    if destination.exists():
        raise ValueError('Refusing to replace an existing canary bundle')
    source = repo / 'eval_out/opencode_rlm_mixed_helper_gpu_smoke_20260908/bundle'
    files = verified_files(source)
    plan = json.loads(files['PLAN.json'])
    snapshots = json.loads(files['SOURCE_RUNTIME_RECEIPT.json'])
    sources = {s['name']: {'Image': s['image_id'],
                          'Config': {'Entrypoint': s['entrypoint'], 'Cmd': s['command'], 'Env': s['environment']},
                          'Mounts': [{'Type': m['type'], 'Source': m['source'],
                                      'Destination': m['destination'], 'RW': not m['read_only'],
                                      'ReadOnly': m['read_only']} for m in s['mounts']]}
               for s in snapshots['sources']}
    run_id = 'opencode_rlm_long_helper_admission_20260908'
    base = '/lambda/nfs/east-3/arc2026-drm/runs/'
    plan.update(schema=smoke.LONG_HELPER_SCHEMA, run_id=run_id, output=base + run_id,
                status_at_freeze='prepared_not_dispatched',
                purpose='Synthetic co-resident long-helper admission only; no ARC tasks or official score',
                source_plan_sha256=hashlib.sha256(files['PLAN.json']).hexdigest(),
                target_pair_manifest_sha256='56c7f839c753e938b08d5ffbc37b97b8f9f47f08fdc7d248cd3be8b2d48f9988',
                limitations=['One concurrent request per model is a transport/admission gate, not proof of c15 throughput.',
                             'Synthetic ASCII prompt does not prove worst-case tokenization for all helper contexts.',
                             'Passing this probe does not verify capture-proxy routing or the full ARC solver lifecycle.'])
    plan.pop('frozen_utc', None)
    predecessor = base + 'opencode_rlm_matched_confirmation15_20260908'
    plan['predecessor'].update(path=predecessor, summary_path=predecessor + '/COMPLETED')
    for name, port in [('root27', 8032), ('helper9', 8033)]:
        stage = plan['stages'][name]
        stage.update(model_port=port, container_name=f'arc-long-helper-{name}-20260908')
        argv = ['vllm', 'serve', *smoke.derive_server_argv(sources[stage['source_container']], stage)]
        stage.update(expected_server_argv=argv, expected_server_argv_sha256=smoke.sha256_json(argv))
    plan['canary'].update(helper_max_tokens=32768, helper_prompt_chars=24000,
                          helper_thinking=True, timeout_seconds=None)
    smoke.validate_plan(plan)
    for stage in plan['stages'].values():
        source_identity = smoke.inspect_source_container(stage['source_container'], inspect=sources.__getitem__)
        smoke.derive_stage_identity(source_identity, stage)
    payloads = {'PLAN.json': (json.dumps(plan, indent=2) + '\n').encode(),
                'SOURCE_RUNTIME_RECEIPT.json': files['SOURCE_RUNTIME_RECEIPT.json'],
                'run_rlm_mixed_helper_gpu_smoke.py': (repo / 'scripts/run_rlm_mixed_helper_gpu_smoke.py').read_bytes()}
    provenance = {'status': 'prepared_not_dispatched', 'query_inputs_present': False,
                  'query_outputs_present': False, 'gpu_action': False,
                  'old_canary_modified': False,
                  'source_manifest_sha256': hashlib.sha256((source / 'SHA256SUMS').read_bytes()).hexdigest()}
    payloads['PREPARATION.json'] = (json.dumps(provenance, indent=2) + '\n').encode()
    destination.mkdir(parents=True)
    for name, raw in payloads.items():
        (destination / name).write_bytes(raw)
    manifest = ''.join(f'{hashlib.sha256(raw).hexdigest()}  {name}\n' for name, raw in sorted(payloads.items()))
    (destination / 'SHA256SUMS').write_text(manifest)
    validation = smoke.validate_bundle(destination, inspect=sources.__getitem__)
    return {**provenance, 'bundle': str(destination), 'validation_basis': 'archived source-container identities',
            'manifest_sha256': hashlib.sha256(manifest.encode()).hexdigest(),
            'validated_plan_sha256': validation['plan_sha256']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    value = prepare(Path(__file__).resolve().parents[1], args.destination)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(value, indent=2) + '\n')
    print(json.dumps(value, indent=2))
