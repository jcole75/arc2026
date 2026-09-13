#!/usr/bin/env python3
"""Freeze a small deployment screen without selecting tasks by query scores."""
import hashlib
import json
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
ROOT = Path('/media/jcole75/8T/arc2026-runs/swift_qwen38_27b_local3090_20260913')
SOURCE = Path('/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c16_sjf_batch8192_20260913_v1_prepared/bundle')
SWIFT_SHA = 'ad5811e291431bd0de1cec0c4004a5eac98daee9850882edac69a823209e88ab'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def main():
    global ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    ROOT = args.root.resolve()
    assert not (ROOT / 'PLAN.json').exists(), 'Use a new run ID after freeze'
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=SOURCE, check=True)
    bundle = ROOT / 'bundle'
    shutil.copytree(SOURCE, bundle, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    # Add usage sidecars; solver code and prompts remain the frozen GH200 code.
    shutil.copy2(REPO / 'scripts/capture_openai_http_traffic.py', bundle / 'scripts')
    protocol = bundle / 'scripts/eval_opencode_precommit_reconcile_arc2.py'
    code = protocol.read_text()
    old_binding = "policy_config = apply_policy(json.loads(config_path.read_text()), provider_id='llama.cpp')"
    assert code.count(old_binding) == 1
    protocol.write_text(code.replace(old_binding,
        "policy_config = apply_policy(json.loads(config_path.read_text()), provider_id='llama.cpp', served_model_id=args.model_id)"))
    sys.path.insert(0, str(bundle / 'scripts'))
    sys.path.insert(0, str(bundle))
    from src.modules.nvarc_opencode_ensemble import visible_task_cost
    import run_rlm_vision_pair as pair
    old = json.loads((SOURCE / 'PLAN.json').read_text())
    tasks = json.loads((SOURCE / 'challenges.json').read_text())
    ids = sorted(tasks, key=lambda key: (visible_task_cost(tasks[key]), old['task_ids'].index(key), key))[:4]
    tasks = {key: tasks[key] for key in ids}
    assert all(set(q) == {'input'} for t in tasks.values() for q in t['test'])
    save(bundle / 'challenges.json', tasks)
    save(bundle / 'empty_baseline.json', {key: [{'attempt_1': [[0]], 'attempt_2': [[0]]}
                                             for _ in task['test']] for key, task in tasks.items()})
    (bundle / 'PLAN.json').unlink()  # The GH200 launch plan does not describe this deployment.
    (bundle / 'SHA256SUMS').unlink()
    (bundle / 'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(bundle)}\n'
        for p in sorted(bundle.rglob('*')) if p.is_file() and '__pycache__' not in p.parts))
    template = json.loads((ROOT / 'BASE_PREFLIGHT_PLAN.json').read_text())['server_arguments']
    models = [
        ('base', '/media/jcole75/8T/arc2026-models/qwen38/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf'),
        ('swift', '/media/jcole75/8T/arc2026-models/Swift-Qwen3.8-27B-GGUF/Swift-Qwen3.8-27B-Q4_K_M.gguf')]
    arms = []
    for name, model in models:
        args = pair.generation_command(old, old['arms'][0], ROOT / name, bundle)
        args[0] = sys.executable
        updates = {'--base-url': 'http://127.0.0.1:8087', '--model-id': 'qwen38-local-test',
                   '--opencode-bin': '/home/jcole75/.local/bin/opencode', '--concurrency': '2'}
        for flag, value in updates.items():
            assert args.count(flag) == 1
            args[args.index(flag) + 1] = value
        server = list(template)
        server[server.index('--model') + 1] = model
        # Swift's digest is the repository LFS SHA; verify after download, before launch.
        if name == 'swift':
            digest = SWIFT_SHA
        else:
            metadata = Path(model).parent / '.cache/huggingface/download' / (Path(model).name + '.metadata')
            digest = metadata.read_text().splitlines()[1]
            assert len(digest) == 64 and all(c in '0123456789abcdef' for c in digest)
        arms.append({'name': name, 'model_path': model, 'model_sha256': digest,
                     'server_arguments': server, 'generation_arguments': args})
    controller = REPO / 'scripts/run_swift_qwen38_local_pair_20260913.py'
    plan = {'run_id': ROOT.name, 'source_bundle': str(SOURCE),
            'source_manifest_sha256': sha(SOURCE / 'SHA256SUMS'),
            'source_panel': old['panel'], 'source': 'ARC-AGI-2 public evaluation, exposed diagnostic subset',
            'selection': 'Four lowest visible_task_cost tasks from frozen disjoint30; no query labels or scores used',
            'task_ids': ids, 'task_count': len(ids), 'query_count': sum(len(t['test']) for t in tasks.values()),
            'challenge_sha256': sha(bundle / 'challenges.json'), 'concurrency': 2,
            'root_context_size': 65536, 'output_limit': 32768, 'seed': 20260910,
            'startup_inclusive_budget_seconds': 1200, 'per_task_timeout': None,
            'speculative_decoding': 'off for both', 'thinking': 'on, xhigh, no separate reasoning token ceiling',
            'purpose': 'Small model deployment screen for useful verified programs per charged time and token use',
            'limitations': ['Four small diagnostic tasks cannot establish ARC quality',
                           'Different Q4 tensor layouts confound a pure adapter effect',
                           'Local 3090 GGUF timing is not a measured four-L4 conversion',
                           'A run hitting its global budget is censored, not a natural completion'],
            'promotion': 'If promising, repeat on the full frozen30 and then separate confirmation15 with frozen settings',
            'swift_revision': 'b12fc8f44af7bdf31a3c3309891acb345d3106a2',
            'host_solutions': str(REPO / 'data/arc-agi-2_evaluation_solutions.json'),
            'query_labels_deployed': False, 'arms': arms,
            'transport_fix': 'Bind compaction to args.model_id instead of the default GH200 model ID; solver policy unchanged',
            'controller_sha256': sha(controller),
            'binary_sha256': {p: sha(p) for p in (template[0], '/home/jcole75/.local/bin/opencode')}}
    cache = ROOT / 'MODEL_VALIDATION_CACHE.json'
    if cache.exists():
        plan['model_validation_cache'] = str(cache)
        plan['model_validation_cache_sha256'] = sha(cache)
    save(ROOT / 'PLAN.json', plan)
    save(ROOT / 'STATUS.json', {'status': 'prepared', 'task_ids': ids, 'query_count': plan['query_count']})
    print(json.dumps({'root': str(ROOT), 'task_ids': ids, 'query_count': plan['query_count']}))


if __name__ == '__main__':
    main()
