"""Derive a shared-slot runtime from the preserved pre-inference summary bundle.

Only scheduler functions/options and the paired lifecycle hook are injected.
The frozen prompts, solver implementation, compaction policy, data and native
runtime remain byte-identical. This script prepares files; it never dispatches.
"""
from pathlib import Path
import argparse
import ast
import hashlib
import json


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f'Frozen injection boundary not unique: {before[:80]}')
    return text.replace(before, after, 1)


def prepare(source, destination, code_root):
    if destination.exists():
        raise ValueError('Refusing to overwrite a prepared runtime bundle')
    names = []
    for line in (source / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('Unsafe bundle manifest path')
        data = (source/name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f'Original frozen file mismatch: {name}')
        target = destination/name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        names.append(name)
    model = json.loads((destination/'challenges.json').read_text())
    assert all(set(query) == {'input'} for task in model.values() for query in task['test'])
    harness_path = destination/'scripts/run_nvarc_opencode_fallback.py'
    current = (code_root/'scripts/run_nvarc_opencode_fallback.py').read_text()
    functions = {node.name: ast.get_source_segment(current, node)
                 for node in ast.parse(current).body if isinstance(node, ast.FunctionDef)}
    text = harness_path.read_text()
    helpers = '\n\n'.join(functions[name] for name in ('shared_slot_identity', '_run_shared_slot_jobs'))
    text = replace_once(text, 'def _resume_manifest(', helpers+'\n\n\ndef _resume_manifest(')
    text = replace_once(text, '        "settings": {\n', '        "settings": {\n            **shared_slot_identity(args),\n')
    text = replace_once(text, '    args = parse_args()\n', '    args = parse_args()\n    shared_slot_identity(args)\n')
    text = replace_once(text, '    metadata = {\n', '    metadata = {\n        **shared_slot_identity(args),\n')
    flags = '\n'.join(line for line in current.splitlines() if "parser.add_argument('--shared-slot-" in line)
    assert len(flags.splitlines()) == 5
    boundary = '    parser.add_argument("--concurrency", type=int, default=1)\n'
    text = replace_once(text, boundary, boundary + flags + '\n')
    text = replace_once(text, '    else:\n        pending_jobs = iter(jobs)',
        "    elif args.shared_slot_pool is not None:\n"
        "        records = _run_shared_slot_jobs(\n"
        "            args=args, challenges=challenges, jobs=jobs, endpoints=worker_endpoints,\n"
        "            records=records, nvarc_submission=nvarc_submission, slot_report=slot_report,\n"
        "            records_path=records_path, metadata=metadata, stop_at=stop_at,\n"
        "        )\n    else:\n        pending_jobs = iter(jobs)")
    ast.parse(text)
    harness_path.write_text(text)
    controller_path = destination/'scripts/run_rlm_vision_pair.py'
    text = controller_path.read_text()
    if '\nimport hashlib\n' not in text:
        text = replace_once(text, '\nimport json\n', '\nimport hashlib\nimport json\n')
    boundary = "    plan = json.loads((bundle / 'PLAN.json').read_text())\n"
    text = replace_once(text, boundary, boundary+
        "    manifest_hash = hashlib.sha256((bundle / 'SHA256SUMS').read_bytes()).hexdigest()\n"
        "    if plan.get('shared_task_slots') is not None:\n"
        "        from run_rlm_shared_pair import validate_shared_plan\n"
        "        validate_shared_plan(plan)\n")
    admission_boundary = "    active = subprocess.check_output(['nvidia-smi'"
    text = replace_once(text, admission_boundary,
        "    if hashlib.sha256((bundle / 'SHA256SUMS').read_bytes()).hexdigest() != manifest_hash:\n"
        "        raise RuntimeError('Frozen manifest changed while queued')\n"
        "    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=bundle, check=True)\n" + admission_boundary)
    source_boundary = "    if source['Config']['Entrypoint'] != ['vllm', 'serve']:\n"
    text = replace_once(text, source_boundary,
        "    if source['Image'] != plan['expected_source_image']:\n"
        "        raise ValueError('Frozen source image changed')\n"
        "    if source['Config']['Cmd'] != plan['expected_source_command']:\n"
        "        raise ValueError('Frozen source command changed')\n"
        "    mounts = sorted([m['Source'], m['Destination'], m['Type']] for m in source['Mounts'])\n"
        "    if mounts != plan['expected_source_mounts']:\n"
        "        raise ValueError('Frozen source mounts changed')\n" + source_boundary)
    text = replace_once(text, "    try:\n        for arm in plan['arms']:",
        "    try:\n        if plan.get('shared_task_slots') is not None:\n"
        "            from run_rlm_shared_pair import run_shared_pair\n"
        "            run_shared_pair(plan, root, bundle)\n"
        "            (root / 'COMPLETED').write_text(str(time.time()))\n"
        "            return\n        for arm in plan['arms']:")
    ast.parse(text)
    controller_path.write_text(text)
    for name in ['opencode_shared_slots.py', 'opencode_shared_dispatch.py', 'run_rlm_shared_pair.py']:
        relative = 'scripts/' + name
        (destination/relative).write_bytes((code_root/relative).read_bytes())
        names.append(relative)
    plan_path = destination/'PLAN.json'
    plan = json.loads(plan_path.read_text())
    source_identity = json.loads((source.parent/'SHARED_SOURCE_IDENTITY.json').read_text())
    plan.update({
        'expected_source_image': source_identity['image'],
        'expected_source_command': source_identity['command'],
        'expected_source_mounts': sorted([m['Source'], m['Destination'], m['Type']]
                                         for m in source_identity['mounts']),
        'status_at_freeze': 'pre-inference scheduling supersession; shared global15; no result',
        'shared_task_slots': 15,
        'shared_server_startup': True,
        'shared_capture_ports': {'default_summary': 8014, 'nonthinking_summary': 8015},
        'scheduling_policy': 'concurrent_arms_global15_release_after_checkpoint',
        'prior_plan_sha256': hashlib.sha256((source/'PLAN.json').read_bytes()).hexdigest(),
        'prior_manifest_sha256': hashlib.sha256((source/'SHA256SUMS').read_bytes()).hexdigest(),
        'comparison_limits': 'Both compaction arms share one vision-enabled27B server and GLOBAL15 task slots. Startup charged once at pair level; per-arm queue wait and admitted task time retained. Launch order and prefix cache may affect timing. This isolates compaction policy within shared scheduling, not a matched sequential-versus-shared speed comparison. Training15 only; no public promotion.',
        'matched_settings': 'Frozen prompts, solver, model, panel, seed, root/helper limits and two compaction policies preserved. Global15 leases keep capacity filled as tasks finish. Only scheduler and shared server lifecycle changed from pre-inference plan.',
    })
    plan_path.write_text(json.dumps(plan, indent=2)+'\n')
    changed = [name for name in names if (source/name).exists()
               and (source/name).read_bytes() != (destination/name).read_bytes()]
    assert set(changed) == {'PLAN.json', 'scripts/run_nvarc_opencode_fallback.py', 'scripts/run_rlm_vision_pair.py'}
    manifest = ''.join(f'{hashlib.sha256((destination/name).read_bytes()).hexdigest()}  {name}\n' for name in sorted(names))
    (destination/'SHA256SUMS').write_text(manifest)
    return {'manifest_sha256': hashlib.sha256(manifest.encode()).hexdigest(),
            'changed_original_files': changed, 'unchanged_original_files': len(names)-len(changed)-3,
            'added_files': 3, 'query_outputs_in_bundle': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.destination, Path(__file__).resolve().parents[1]), indent=2))
