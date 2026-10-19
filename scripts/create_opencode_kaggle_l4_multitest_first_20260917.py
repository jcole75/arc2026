#!/usr/bin/env python3
"""Build the standalone ARC-AGI-2 Qwen3.8 OpenCode L4x4 multi-test-first submission notebook.

Features:
- Pure OpenCode standalone (no NVARC).
- Priority ordering: tasks with multiple test items (len(test) >= 3, then 2, then 1) first.
- Proven L4x4 settings: vLLM TP=4 on 4x L4 GPUs, MTP speculative decoding, concurrency=8.
- Competition rerun compliant: runs on hidden test set up to 11h45m (42300s).
- Atomic submission checkpoint preserving valid full-shape submission.json throughout.
- Visible evaluation runs up to ~58m (3480s) with live scoring observations.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE_BUNDLE = Path('/media/jcole75/8T/arc2026-runs/opencode_rlm30_c8_kaggle_hour_retry7_prepared_20260912/bundle')
TARGET_BUNDLE = Path('/media/jcole75/8T/arc2026-runs/opencode_l4x4_multitest_first_prepared_20260917/bundle')
BUILDER = ROOT / 'scripts/create_opencode_kaggle_l4_solver3_submission_20260909.py'
BRIDGE_BACKPORT = ROOT / 'scripts/create_opencode_kaggle_first_candidate_thinking_repair_feasibility_v3_20260910.py'
DEFAULT_OUT = ROOT / 'notebooks/arc2026-opencode-l4x4-multitest-first-20260917.ipynb'
DIST_OUT = ROOT / 'dist/kaggle-kernels/opencode-rlm-l4x4-matched-c8-eval30-hour/opencode-rlm-l4x4-matched-c8-eval30-hour.ipynb'
DIST_META = ROOT / 'dist/kaggle-kernels/opencode-rlm-l4x4-matched-c8-eval30-hour/kernel-metadata.json'

RUN_ID = 'opencode_l4x4_multitest_first_20260917'
FROZEN_RUN_ID = 'opencode_rlm27_fc_thinking_repair_n30_c8_seed1846_20260912'
MODEL_DATASET = 'jcole75/qwen38-27b-nvfp4-hf-snapshot'
WHEEL_DATASET = 'jcole75/qwen38-vllm0271-cu130-packs-20260822bm'
RUNTIME_DATASET = 'jcole75/arc2026-qwen38-opencode-runtime'
DOCKER_IMAGE = ('gcr.io/kaggle-private-byod/python@sha256:'
                '37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461')


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_once(source: str, old: str, new: str, desc: str = '') -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f'expected one occurrence of {desc or old[:60]!r}, found {count}')
    return source.replace(old, new, 1)


def load_builder():
    spec = importlib.util.spec_from_file_location('_submission_builder', BUILDER)
    if spec is None or spec.loader is None:
        raise RuntimeError('Kaggle submission builder is unavailable')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def prepare_bundle() -> Path:
    if TARGET_BUNDLE.exists():
        shutil.rmtree(TARGET_BUNDLE.parent)
    TARGET_BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(SOURCE_BUNDLE, TARGET_BUNDLE,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))

    # Patch run_nvarc_opencode_fallback.py to support multi-test-first policy
    fallback_path = TARGET_BUNDLE / 'scripts/run_nvarc_opencode_fallback.py'
    fallback_text = fallback_path.read_text(encoding='utf-8')

    old_order_jobs = (
        'def order_jobs(\n'
        '    jobs: list[dict[str, Any]],\n'
        '    challenges: dict[str, Any],\n'
        '    *,\n'
        '    policy: str,\n'
        ') -> list[dict[str, Any]]:\n'
        '    """Order atomic tasks using label-free information only."""\n'
        '    if policy == "challenge":\n'
        '        return list(jobs)\n'
        '    if policy != "visible-sjf":\n'
    )
    new_order_jobs = (
        'def order_jobs(\n'
        '    jobs: list[dict[str, Any]],\n'
        '    challenges: dict[str, Any],\n'
        '    *,\n'
        '    policy: str,\n'
        ') -> list[dict[str, Any]]:\n'
        '    """Order atomic tasks using label-free information only."""\n'
        '    if policy == "challenge":\n'
        '        return list(jobs)\n'
        '    if policy == "multi-test-first":\n'
        '        return sorted(\n'
        '            jobs,\n'
        '            key=lambda job: (\n'
        '                int(job.get("priority", 1)),\n'
        '                -len((challenges.get(str(job["task_id"])) or {}).get("test") or []),\n'
        '                int(job.get("task_order", 0)),\n'
        '                str(job["task_id"]),\n'
        '            ),\n'
        '        )\n'
        '    if policy != "visible-sjf":\n'
    )
    fallback_text = replace_once(fallback_text, old_order_jobs, new_order_jobs, 'fallback order_jobs')

    old_arg = 'choices=("challenge", "visible-sjf"),'
    new_arg = 'choices=("challenge", "visible-sjf", "multi-test-first"),'
    fallback_text = replace_once(fallback_text, old_arg, new_arg, 'fallback job-order choices')

    compile(fallback_text, str(fallback_path), 'exec')
    fallback_path.write_text(fallback_text, encoding='utf-8')

    # Recompute SHA256SUMS for all files in TARGET_BUNDLE
    sha_lines = []
    for file_path in sorted(TARGET_BUNDLE.rglob('*')):
        if file_path.is_file() and file_path.name != 'SHA256SUMS' and '__pycache__' not in file_path.parts:
            sha_lines.append(f'{sha(file_path)}  {file_path.relative_to(TARGET_BUNDLE)}\n')
    (TARGET_BUNDLE / 'SHA256SUMS').write_text(''.join(sha_lines), encoding='utf-8')

    # Verify manifest integrity
    result = subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'],
                            cwd=TARGET_BUNDLE, check=False)
    if result.returncode != 0:
        raise RuntimeError('Target bundle SHA256SUMS verification failed')

    return TARGET_BUNDLE


CUSTOM_RUNNER = r'''
CAPTURE_PROXY = None

def start_capture_proxy():
    global CAPTURE_PROXY
    bundle = Path(STATE["bundle"]["path"])
    log = (WORK / "capture_proxy.log").open("w")
    command = [sys.executable, "-u", str(bundle / "scripts/capture_openai_http_traffic.py"),
               "--listen-host", "127.0.0.1", "--listen-port", "8043",
               "--upstream-host", "127.0.0.1", "--upstream-port", str(SERVER_PORT),
               "--capture-root", str(WORK / "http_capture")]
    CAPTURE_PROXY = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
    ready = False
    for _ in range(40):
        if CAPTURE_PROXY.poll() is not None:
            raise RuntimeError("HTTP capture proxy exited before readiness")
        if (WORK / "capture_proxy.log").is_file() and "capture_proxy_ready" in (WORK / "capture_proxy.log").read_text():
            ready = True
            break
        time.sleep(0.25)
    if not ready:
        raise RuntimeError("HTTP capture proxy did not become ready")
    STATE["capture_proxy"] = {"argv": command, "pid": CAPTURE_PROXY.pid,
                              "ready_unix": now(), "request_capture": str(WORK / "http_capture")}
    write_json("CAPTURE_PROXY_READY.json", STATE["capture_proxy"])

def runner_command(panel, baseline, output_dir, ids, concurrency, budget):
    bundle = Path(STATE["bundle"]["path"])
    argv = list(json.loads((bundle / "COMMANDS.json").read_text())["actual_argv"])
    def set_after(flag, value):
        if flag not in argv or argv.index(flag) + 1 >= len(argv):
            raise RuntimeError("frozen runner flag is absent: " + flag)
        argv[argv.index(flag) + 1] = str(value)
    argv[0] = sys.executable
    argv[2] = str(bundle / "scripts/run_nvarc_opencode_fallback.py")
    set_after("--challenges", panel)
    set_after("--nvarc-submission", baseline)
    set_after("--output", output_dir / "submission.json")
    set_after("--records-output", output_dir / "records.json")
    set_after("--scratch-root", output_dir / "scratch")
    set_after("--base-url", "http://127.0.0.1:8043")
    set_after("--model-id", MODEL_ID)
    set_after("--opencode-bin", STATE["runtime"]["binaries"]["opencode"])
    set_after("--bwrap-bin", STATE["runtime"]["binaries"]["bwrap"])
    set_after("--sandbox-network-mode", "proot")
    set_after("--concurrency", concurrency)
    argv.extend(["--proot-bin", STATE["runtime"]["binaries"]["proot"],
                 "--sandbox-python-bin", sys.executable,
                 "--proot-allow-bash", "--proot-rlm-bridge",
                 "--job-order", "multi-test-first"])
    if any("/lambda/nfs/" in item for item in argv):
        raise RuntimeError("GH200 path survived Kaggle runner adaptation")
    return argv

'''


def patch_source(source: str) -> str:
    bridge_spec = importlib.util.spec_from_file_location('_bridge_probe', BRIDGE_BACKPORT)
    if bridge_spec is None or bridge_spec.loader is None:
        raise RuntimeError('verified PRoot RLM bridge CPU probe is unavailable')
    bridge_module = importlib.util.module_from_spec(bridge_spec)
    sys.modules[bridge_spec.name] = bridge_module
    bridge_spec.loader.exec_module(bridge_module)

    route_probe = '''
def compaction_route_cpu_probe(bundle):
    import importlib.util
    evaluator = (bundle / "scripts/eval_opencode_precommit_reconcile_arc2.py").read_text()
    required = "provider_id='llama.cpp', served_model_id=args.model_id"
    if evaluator.count(required) != 1:
        raise RuntimeError("L4 compaction route does not use the actual served model ID")
    spec = importlib.util.spec_from_file_location(
        "_matched_compaction_route", bundle / "scripts/qwen38_compaction_routing.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    config = {"model": "llama.cpp/" + MODEL_ID,
              "provider": {"llama.cpp": {"models": {MODEL_ID: {"id": MODEL_ID}}}}}
    try:
        module.apply_compaction_thinking_only_policy(config, provider_id="llama.cpp")
    except module.RoutingIdentityError:
        pass
    else:
        raise RuntimeError("compaction route accepted a wrong served model ID")
    routed = module.apply_compaction_thinking_only_policy(
        config, provider_id="llama.cpp", served_model_id=MODEL_ID)
    compact = routed["provider"]["llama.cpp"]["models"][module.COMPACTION_ALIAS]
    if compact["id"] != MODEL_ID or routed["model"] != config["model"]:
        raise RuntimeError("compaction route changed the root model identity")
    write_json("COMPACTION_ROUTE_CPU_PROBE.json", {
        "served_model_id": MODEL_ID, "root_model_unchanged": True,
        "compaction_alias": module.COMPACTION_ALIAS,
        "wrong_model_id_rejected": True, "query_labels_read": False})

'''
    source = replace_once(source, '\ndef main():\n', '\n' + route_probe + 'def main():\n', 'route_probe')
    source = replace_once(source, '\ndef main():\n',
                          '\n' + bridge_module.proot_bridge_cpu_probe_source() + '\ndef main():\n', 'bridge_probe')

    seed_anchor = 'env["ARC_OPENCODE_SAMPLING_SEED"] = "20260909"'
    if source.count(seed_anchor) != 2:
        raise RuntimeError(f'expected 2 seed anchors, found {source.count(seed_anchor)}')
    source = source.replace(seed_anchor, 'env["ARC_OPENCODE_SAMPLING_SEED"] = "20260910"')

    start = source.index('def runner_command(panel, baseline, output_dir, ids, concurrency, budget):')
    end = source.index('\ndef run_runner(phase_name, panel, baseline, ids, concurrency, budget):', start)
    source = source[:start] + CUSTOM_RUNNER + source[end:]

    # Multi-test-first task ordering in main()
    old_task_order = (
        '        ids = sorted(challenges)\n'
        '        random.Random(20260909).shuffle(ids)\n'
        '        ordered_path = WORK / "ordered_challenges.json"\n'
        '        ordered_path.write_text(json.dumps({task_id: challenges[task_id] for task_id in ids}) + "\\n")\n'
        '        STATE["competition"] = {\n'
        '            "mode": COMPETITION_MODE,\n'
        '            "path": str(challenge_path), "sha256": digest(challenge_path),\n'
        '            "task_count": len(challenges), "selected_task_ids": ids,\n'
        '            "selection": "all attached tasks; sorted IDs shuffled with Python Random seed 20260909",\n'
        '            "task_order_seed": 20260909,\n'
        '            "ordered_challenges_sha256": digest(ordered_path),\n'
        '            "query_labels_read": False,\n'
        '            "generation_query_labels_read": False,\n'
        '            "public_scorer_query_labels_read": False,\n'
        '        }'
    )
    new_task_order = (
        '        def task_sort_key(task_id):\n'
        '            num_tests = len(challenges[task_id].get("test", []))\n'
        '            return (-num_tests, task_id)\n'
        '        ids = sorted(challenges.keys(), key=task_sort_key)\n'
        '        ordered_path = WORK / "ordered_challenges.json"\n'
        '        ordered_path.write_text(json.dumps({task_id: challenges[task_id] for task_id in ids}) + "\\n")\n'
        '        multi_count = sum(len(task.get("test", [])) > 1 for task in challenges.values())\n'
        '        STATE["competition"] = {\n'
        '            "mode": COMPETITION_MODE,\n'
        '            "path": str(challenge_path), "sha256": digest(challenge_path),\n'
        '            "task_count": len(challenges), "selected_task_ids": ids,\n'
        '            "selection": "all attached tasks; multi-test items first (-len(test), task_id)",\n'
        '            "task_order_policy": "multi-test-first",\n'
        '            "multi_test_task_count": multi_count,\n'
        '            "ordered_challenges_sha256": digest(ordered_path),\n'
        '            "query_labels_read": False,\n'
        '            "generation_query_labels_read": False,\n'
        '            "public_scorer_query_labels_read": False,\n'
        '        }'
    )
    source = replace_once(source, old_task_order, new_task_order, 'multi-test task ordering')

    # Add probes to execution flow in main()
    old_probes = (
        '        proot_cpu_probe(bundle)\n'
        '        model_root, site, runtime = prepare_assets()'
    )
    new_probes = (
        '        proot_cpu_probe(bundle)\n'
        '        proot_bridge_cpu_probe(bundle)\n'
        '        compaction_route_cpu_probe(bundle)\n'
        '        model_root, site, runtime = prepare_assets()'
    )
    source = replace_once(source, old_probes, new_probes, 'cpu probes')

    # Add start_capture_proxy and concurrency 8 in main()
    old_admission = (
        '        model_admission_request()\n'
        '        budget = max(1, int(phase_deadline - now()))\n'
        '        phase, phase_dir = run_runner("competition", ordered_path, baseline, ids, 16, budget, challenges)'
    )
    new_admission = (
        '        model_admission_request()\n'
        '        start_capture_proxy()\n'
        '        budget = max(1, int(phase_deadline - now()))\n'
        '        phase, phase_dir = run_runner("competition", ordered_path, baseline, ids, 8, budget, challenges)'
    )
    source = replace_once(source, old_admission, new_admission, 'server admission and runner')

    # Dynamic GPU memory utilization instead of fixed 8 GiB KV cache cap
    old_server_kv = '"--max-num-batched-tokens", "8192", "--kv-cache-memory-bytes", "8589934592",'
    new_server_kv = '"--max-num-batched-tokens", "8192", "--gpu-memory-utilization", "0.90",'
    source = replace_once(source, old_server_kv, new_server_kv, 'dynamic gpu memory utilization')

    # Add CAPTURE_PROXY cleanup in archive_and_finish()
    cleanup_anchor = '    terminate_process(RUNNER, grace=5)\n    terminate_process(SERVER, grace=20)'
    if source.count(cleanup_anchor) != 2:
        raise RuntimeError(f'expected 2 cleanup anchors, found {source.count(cleanup_anchor)}')
    position = source.rfind(cleanup_anchor)
    source = (source[:position] +
              '    terminate_process(RUNNER, grace=5)\n'
              '    terminate_process(CAPTURE_PROXY, grace=5)\n'
              '    terminate_process(SERVER, grace=20)' +
              source[position + len(cleanup_anchor):])

    compile(source, '<opencode-multitest-first-notebook>', 'exec')
    return source


def build_notebook(source: str, metadata: dict) -> dict:
    return {
        'cells': [
            {
                'cell_type': 'markdown',
                'metadata': {},
                'source': [
                    '# Standalone Qwen3.8 NVFP4 OpenCode on four L4s (Multi-Test Items First)\n',
                    '\n',
                    'This standalone OpenCode solution prioritizes tasks with multiple test queries (`len(test) >= 3`, then `2`, then `1`), maximizing potential score per task solve.\n',
                    'On visible commit runs, it executes up to ~58 minutes across attached evaluation challenges with host-only score observations.\n',
                    'On hidden competition reruns (`KAGGLE_IS_COMPETITION_RERUN=True`), it runs dynamically up to 11 hours 45 minutes on `arc-agi_test_challenges.json`.\n',
                    'An atomic `submission.json` is preserved at all times with full-shape placeholder and verified solver candidates.\n',
                ],
            },
            {
                'cell_type': 'code',
                'execution_count': None,
                'metadata': {},
                'outputs': [],
                'source': source.splitlines(keepends=True),
            },
        ],
        'metadata': {
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python', 'version': '3.12'},
            'arc2026_opencode_multitest_first': metadata,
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUT, help='Output notebook path')
    parser.add_argument('--dist', action='store_true', help='Also update dist kernel directory')
    args = parser.parse_args()

    print('Preparing patched solver bundle...')
    bundle = prepare_bundle()
    builder = load_builder()
    base = builder.load_base()
    base.BUNDLE_ROOT = bundle
    bundle_raw = base.bundle_archive()

    # Configure public score worker to accept full attached solution set
    worker_source = builder.PUBLIC_SCORE_WORKER_PATH.read_text(encoding='utf-8')
    strict_ids = 'not isinstance(solutions, dict) or set(solutions) != set(task_ids)'
    subset_ids = 'not isinstance(solutions, dict) or not set(task_ids).issubset(solutions)'
    if worker_source.count(strict_ids) != 1:
        raise RuntimeError('public scorer solution-ID validation anchor changed')
    worker_path = TARGET_BUNDLE.parent / 'score_public_subset_worker.py'
    worker_path.write_text(worker_source.replace(strict_ids, subset_ids, 1), encoding='utf-8')
    builder.PUBLIC_SCORE_WORKER_PATH = worker_path

    metadata = {
        'run_id': RUN_ID,
        'scope': 'ARC-AGI-2 OpenCode standalone multi-test items first',
        'frozen_run_id': FROZEN_RUN_ID,
        'transport_manifest_sha256': sha(bundle / 'SHA256SUMS'),
        'bundle_archive_sha256': hashlib.sha256(bundle_raw).hexdigest(),
        'model_dataset': MODEL_DATASET,
        'wheel_dataset': WHEEL_DATASET,
        'runtime_dataset': RUNTIME_DATASET,
        'model_config_sha256': base.MODEL_CONFIG_SHA256,
        'wheel_manifest_sha256': base.WHEEL_MANIFEST_SHA256,
        'training_task_ids': [],
        'public_task_ids': [],
        'docker_image': DOCKER_IMAGE,
        'expected_public_task_count': 120,
        'task_order_policy': 'multi-test-first',
        'concurrency': 8,
        'context_size': 262144,
        'root_output_limit': 32768,
        'public_score_child_only': True,
        'public_scorer_worker_sha256': sha(worker_path),
        'generation_query_labels_read': False,
        'hidden_rerun_enabled': True,
        'visible_max_seconds': 3480.0,
        'visible_archive_reserve_seconds': 180.0,
        'hidden_max_seconds': 42300.0,
        'hidden_archive_reserve_seconds': 600.0,
        'source_plan_seed': 20260910,
    }

    print('Synthesizing notebook source...')
    raw_source = builder.submission_source(base, bundle_raw, metadata)
    source = patch_source(raw_source)

    nb = build_notebook(source, metadata)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(nb, indent=1) + '\n', encoding='utf-8')
    print(f'Wrote {args.output} (sha256={sha(args.output)})')

    if args.dist:
        DIST_OUT.parent.mkdir(parents=True, exist_ok=True)
        DIST_OUT.write_text(json.dumps(nb, indent=1) + '\n', encoding='utf-8')
        meta = json.loads(DIST_META.read_text(encoding='utf-8'))
        meta['code_file'] = DIST_OUT.name
        DIST_META.write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
        print(f'Updated {DIST_OUT} and {DIST_META}')

    print('Done!')


if __name__ == '__main__':
    main()
