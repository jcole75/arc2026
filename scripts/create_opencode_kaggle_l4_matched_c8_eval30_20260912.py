#!/usr/bin/env python3
"""Build a private, one-hour Kaggle L4x4 replay of the frozen GH200 c8 eval30.

The embedded solver files and argv come from the checksummed GH200 c8 bundle.
Only hardware paths, the PRoot sandbox transport, and the external clock differ.
The visible public evaluation is limited to the exact seed-1846 first 30 tasks.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('/media/jcole75/8T/arc2026-runs/opencode_rlm30_c8_l4_prepared_20260912/bundle')
DERIVED = Path('/media/jcole75/8T/arc2026-runs/opencode_rlm30_c8_kaggle_hour_retry7_prepared_20260912/bundle')
V5 = Path('/media/jcole75/8T/arc2026-runs/opencode_kaggle_l4_diagnostic_20260909_proot_v2_prepared/bundle')
FULL = ROOT / 'data/arc-agi-2_evaluation_challenges.json'
OUT = ROOT / 'notebooks/arc2026-opencode-l4x4-matched-c8-eval30-hour-retry7-20260912.ipynb'
BUILDER = ROOT / 'scripts/create_opencode_kaggle_l4_solver3_submission_20260909.py'
BRIDGE_BACKPORT = ROOT / 'scripts/create_opencode_kaggle_first_candidate_thinking_repair_feasibility_v3_20260910.py'
RUN_ID = 'opencode_l4x4_matched_c8_eval30_hour_retry7_20260912'
FROZEN_RUN_ID = 'opencode_rlm27_fc_thinking_repair_n30_c8_seed1846_20260912'
PANEL_SHA = '89d09a4dbdbbe5c512fae2e58457443620fb5b39fba6a7da983980869b937eea'
MODEL_DATASET = 'jcole75/qwen38-27b-nvfp4-hf-snapshot'
WHEEL_DATASET = 'jcole75/qwen38-vllm0271-cu130-packs-20260822bm'
RUNTIME_DATASET = 'jcole75/arc2026-qwen38-opencode-runtime'
DOCKER_IMAGE = ('gcr.io/kaggle-private-byod/python@sha256:'
                '37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461')


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_builder():
    spec = importlib.util.spec_from_file_location('_matched_l4_builder', BUILDER)
    if spec is None or spec.loader is None:
        raise RuntimeError('Kaggle submission builder is unavailable')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def patch_bridge_transport(bundle: Path) -> dict:
    spec = importlib.util.spec_from_file_location('_matched_l4_bridge_backport', BRIDGE_BACKPORT)
    if spec is None or spec.loader is None:
        raise RuntimeError('verified PRoot RLM bridge backport is unavailable')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    targets = {
        'scripts/run_nvarc_opencode_fallback.py': module._patch_fallback_for_proot_bridge,
        'scripts/eval_opencode_precommit_reconcile_arc2.py': module._patch_eval_for_proot_bridge,
        'src/modules/opencode_arc_runner.py': module._patch_runner_for_proot_bridge,
    }
    original = {}
    patched = {}
    for name, patcher in targets.items():
        path = bundle / name
        original[name] = sha(path)
        source = patcher(path.read_text(encoding='utf-8'))
        compile(source, name, 'exec')
        path.write_text(source, encoding='utf-8')
        patched[name] = sha(path)
    # The matched GH200 compaction policy pins the served model identity.  On
    # L4, the same weights have a different vLLM alias; pass that actual alias
    # through the existing identity check instead of bypassing the check.
    name = 'scripts/eval_opencode_precommit_reconcile_arc2.py'
    path = bundle / name
    old = "apply_policy(json.loads(config_path.read_text()), provider_id='llama.cpp')"
    new = ("apply_policy(json.loads(config_path.read_text()), "
           "provider_id='llama.cpp', served_model_id=args.model_id)")
    text = path.read_text(encoding='utf-8')
    if text.count(old) != 1:
        raise RuntimeError('compaction route identity anchor changed')
    text = text.replace(old, new, 1)
    compile(text, name, 'exec')
    path.write_text(text, encoding='utf-8')
    patched[name] = sha(path)
    bridge_source = V5 / 'src/modules/landlock_rlm_relay_20260908.py'
    bridge_target = bundle / 'src/modules/landlock_rlm_relay_20260908.py'
    if not bridge_source.is_file() or bridge_target.exists():
        raise RuntimeError('verified RLM bridge module is absent or already staged')
    shutil.copy2(bridge_source, bridge_target)
    patched[str(bridge_target.relative_to(bundle))] = sha(bridge_target)
    return {'schema': 'opencode-kaggle-proot-rlm-bridge-backport-v1',
            'original_source_sha256': original, 'patched_transport_sha256': patched,
            'reference_bridge_module_sha256': sha(bridge_source),
            'solver_policy_preserved': True}


def prepare_bundle() -> tuple[Path, dict]:
    if subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'],
                      cwd=SOURCE, check=False).returncode:
        raise RuntimeError('frozen GH200 bundle manifest failed')
    plan = json.loads((SOURCE / 'PLAN.json').read_text())
    frozen = json.loads((SOURCE / 'COMMANDS.json').read_text())['actual_argv']
    panel = json.loads((SOURCE / 'challenges.json').read_text())
    full = json.loads(FULL.read_text())
    ids = sorted(full)
    random.Random(1846).shuffle(ids)
    selected = {task_id: full[task_id] for task_id in ids[:30]}
    if (plan['run_id'] != FROZEN_RUN_ID or plan['concurrency'] != 8 or
            sha(SOURCE / 'challenges.json') != PANEL_SHA or
            list(panel) != ids[:30] or panel != selected or
            sum(len(task['test']) for task in panel.values()) != 40 or
            frozen[frozen.index('--context-size') + 1] != '262144' or
            frozen[frozen.index('--no-write-rescue-max-steps') + 1] != '0'):
        raise RuntimeError('frozen GH200 c8 protocol or panel differs')
    if any(any(set(query) != {'input'} for query in task['test']) for task in panel.values()):
        raise RuntimeError('query label found in frozen challenge bundle')
    if not DERIVED.exists():
        DERIVED.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(SOURCE, DERIVED,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
        bridge_receipt = patch_bridge_transport(DERIVED)
        probe = V5 / 'scripts/probe_opencode_proot_native_tools.py'
        if not probe.is_file():
            raise RuntimeError('verified PRoot canary module is absent')
        shutil.copy2(probe, DERIVED / 'scripts/probe_opencode_proot_native_tools.py')
        receipt = {
            'schema': 'opencode-l4-matched-c8-transport-v1',
            'frozen_source_manifest_sha256': sha(SOURCE / 'SHA256SUMS'),
            'frozen_command_sha256': sha(SOURCE / 'COMMANDS.json'),
            'added_trusted_preflight_only': 'scripts/probe_opencode_proot_native_tools.py',
            'added_preflight_sha256': sha(probe),
            'bridge_backport': bridge_receipt,
            'solver_files_changed_only_for_sandbox_transport': True,
            'query_labels_embedded': False,
        }
        (DERIVED / 'KAGGLE_TRANSPORT_RECEIPT.json').write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + '\n')
        files = sorted(p for p in DERIVED.rglob('*') if p.is_file() and p.name != 'SHA256SUMS')
        (DERIVED / 'SHA256SUMS').write_text(''.join(
            f'{sha(p)}  {p.relative_to(DERIVED)}\n' for p in files))
    if subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'],
                      cwd=DERIVED, check=False).returncode:
        raise RuntimeError('Kaggle transport bundle manifest failed')
    transport = json.loads((DERIVED / 'KAGGLE_TRANSPORT_RECEIPT.json').read_text())
    patched_names = set(transport['bridge_backport']['original_source_sha256'])
    for path in SOURCE.rglob('*'):
        if (path.is_file() and path.name != 'SHA256SUMS' and
                '__pycache__' not in path.parts and path.suffix not in {'.pyc', '.pyo'}):
            if (str(path.relative_to(SOURCE)) not in patched_names and
                    sha(path) != sha(DERIVED / path.relative_to(SOURCE))):
                raise RuntimeError(f'frozen solver file changed: {path}')
    for name, expected in transport['bridge_backport']['original_source_sha256'].items():
        if sha(SOURCE / name) != expected:
            raise RuntimeError(f'frozen bridge source changed: {name}')
    for name, expected in transport['bridge_backport']['patched_transport_sha256'].items():
        if sha(DERIVED / name) != expected:
            raise RuntimeError(f'patched bridge transport changed: {name}')
    return DERIVED, plan


def replace_once(source: str, old: str, new: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f'expected one source anchor, found {count}: {old[:90]!r}')
    return source.replace(old, new, 1)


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
    plan = json.loads((bundle / "PLAN.json").read_text())
    argv = list(json.loads((bundle / "COMMANDS.json").read_text())["actual_argv"])
    if (plan["run_id"] != META["frozen_run_id"] or
            digest(bundle / "challenges.json") != META["frozen_challenge_sha256"] or
            concurrency != 8 or ids != list(json.loads((bundle / "challenges.json").read_text()))):
        raise RuntimeError("Kaggle runner does not match frozen GH200 c8 panel")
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
    argv.extend(["--proot-bin", STATE["runtime"]["binaries"]["proot"],
                 "--sandbox-python-bin", sys.executable,
                 "--proot-allow-bash", "--proot-rlm-bridge",
                 "--job-order", "challenge"])
    if any("/lambda/nfs/" in item for item in argv):
        raise RuntimeError("GH200 path survived Kaggle runner adaptation")
    return argv

'''


def patch_source(source: str) -> str:
    bridge_spec = importlib.util.spec_from_file_location('_matched_l4_bridge_probe', BRIDGE_BACKPORT)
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
    source = replace_once(source, '\ndef main():\n', '\n' + route_probe + 'def main():\n')
    source = replace_once(source, '\ndef main():\n',
        '\n' + bridge_module.proot_bridge_cpu_probe_source() + '\ndef main():\n')
    source = replace_once(source,
        '_RERUN_ENV = os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower()\n'
        'if _RERUN_ENV in {"", "0", "false", "no", "off"}:\n'
        '    HIDDEN_RERUN = False\n'
        'elif _RERUN_ENV in {"1", "true", "yes", "on"}:\n'
        '    HIDDEN_RERUN = True\n'
        'else:\n'
        '    raise RuntimeError("unknown KAGGLE_IS_COMPETITION_RERUN value; failing closed")',
        '_RERUN_ENV = os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower()\n'
        'if _RERUN_ENV not in {"", "0", "false", "no", "off"}:\n'
        '    raise RuntimeError("private diagnostic refuses competition rerun")\n'
        'HIDDEN_RERUN = False')
    seed_anchor = 'env["ARC_OPENCODE_SAMPLING_SEED"] = "20260909"'
    if source.count(seed_anchor) != 2:
        raise RuntimeError('Kaggle source seed anchors changed')
    source = source.replace(seed_anchor, 'env["ARC_OPENCODE_SAMPLING_SEED"] = "20260910"')
    start = source.index('def runner_command(panel, baseline, output_dir, ids, concurrency, budget):')
    end = source.index('\ndef run_runner(phase_name, panel, baseline, ids, concurrency, budget):', start)
    source = source[:start] + CUSTOM_RUNNER + source[end:]
    source = replace_once(source,
        '        challenges = _load_challenges(challenge_path)\n'
        '        # The current visible test is the full attached evaluation set.  The',
        '        attached = _load_challenges(challenge_path)\n'
        '        if len(attached) != 120:\n'
        '            raise RuntimeError("expected full attached public evaluation panel")\n'
        '        ordered_all = sorted(attached)\n'
        '        random.Random(1846).shuffle(ordered_all)\n'
        '        selected_ids = ordered_all[:30]\n'
        '        challenges = {task_id: attached[task_id] for task_id in selected_ids}\n'
        '        # The current visible test uses the frozen 30-task prefix.  The')
    source = replace_once(source,
        '        ids = sorted(challenges)\n        random.Random(20260909).shuffle(ids)',
        '        ids = list(challenges)')
    source = replace_once(source,
        '"selection": "all attached tasks; sorted IDs shuffled with Python Random seed 20260909",\n'
        '            "task_order_seed": 20260909,',
        '"selection": "first 30 after random.Random(1846).shuffle(sorted(public_task_ids))",\n'
        '            "attached_task_count": len(attached),\n'
        '            "task_order_seed": 1846,')
    source = replace_once(source,
        '        bundle = unpack_embedded_bundle()\n        prepare_runtime()',
        '        bundle = unpack_embedded_bundle()\n'
        '        if digest(bundle / "challenges.json") != META["frozen_challenge_sha256"]:\n'
        '            raise RuntimeError("frozen panel digest changed inside Kaggle")\n'
        '        if json.loads((bundle / "challenges.json").read_text()) != challenges:\n'
        '            raise RuntimeError("attached evaluation prefix differs from frozen panel")\n'
        '        baseline.write_bytes((bundle / "empty_baseline.json").read_bytes())\n'
        '        prepare_runtime()')
    source = replace_once(source,
        '        proot_cpu_probe(bundle)\n        model_root, site, runtime = prepare_assets()',
        '        proot_cpu_probe(bundle)\n'
        '        proot_bridge_cpu_probe(bundle)\n'
        '        compaction_route_cpu_probe(bundle)\n'
        '        model_root, site, runtime = prepare_assets()')
    source = replace_once(source,
        '        model_admission_request()\n        budget = max(1, int(phase_deadline - now()))',
        '        model_admission_request()\n        start_capture_proxy()\n'
        '        budget = max(1, int(phase_deadline - now()))')
    source = replace_once(source,
        'run_runner("competition", ordered_path, baseline, ids, 16, budget, challenges)',
        'run_runner("competition", ordered_path, baseline, ids, 8, budget, challenges)')
    cleanup_anchor = '    terminate_process(RUNNER, grace=5)\n    terminate_process(SERVER, grace=20)'
    if source.count(cleanup_anchor) != 2:
        raise RuntimeError('Kaggle cleanup anchors changed')
    position = source.rfind(cleanup_anchor)
    source = (source[:position] +
              '    terminate_process(RUNNER, grace=5)\n'
              '    terminate_process(CAPTURE_PROXY, grace=5)\n'
              '    terminate_process(SERVER, grace=20)' +
              source[position + len(cleanup_anchor):])
    compile(source, '<matched-c8-kaggle-notebook>', 'exec')
    return source


def main() -> None:
    bundle, plan = prepare_bundle()
    builder = load_builder()
    base = builder.load_base()
    base.BUNDLE_ROOT = bundle
    bundle_raw = base.bundle_archive()
    worker_source = builder.PUBLIC_SCORE_WORKER_PATH.read_text(encoding='utf-8')
    strict_ids = 'not isinstance(solutions, dict) or set(solutions) != set(task_ids)'
    subset_ids = 'not isinstance(solutions, dict) or not set(task_ids).issubset(solutions)'
    if worker_source.count(strict_ids) != 1:
        raise RuntimeError('public scorer solution-ID validation changed')
    worker_path = DERIVED.parent / 'score_public_subset_worker.py'
    worker_path.write_text(worker_source.replace(strict_ids, subset_ids, 1))
    builder.PUBLIC_SCORE_WORKER_PATH = worker_path
    metadata = {
        'run_id': RUN_ID,
        'scope': 'private visible ARC-AGI-2 evaluation, frozen seed1846 first30 only',
        'frozen_run_id': FROZEN_RUN_ID,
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
        'expected_public_query_count': 40,
        'task_order_seed': 1846,
        'concurrency': 8,
        'context_size': 262144,
        'root_output_limit': 32768,
        'public_score_child_only': True,
        'public_scorer_worker_sha256': sha(worker_path),
        'generation_query_labels_read': False,
        'hidden_rerun_enabled': False,
        'visible_max_seconds': 3480.0,
        'visible_archive_reserve_seconds': 180.0,
        'hidden_max_seconds': 3480.0,
        'hidden_archive_reserve_seconds': 180.0,
        'source_plan_seed': plan.get('seed'),
    }
    source = patch_source(builder.submission_source(base, bundle_raw, metadata))
    if source.count('env["ARC_OPENCODE_SAMPLING_SEED"] = "20260910"') != 2:
        raise RuntimeError('model sampling seed differs from the frozen GH200 c8 plan')
    notebook = {
        'cells': [
            {'cell_type': 'markdown', 'metadata': {}, 'source': [
                '# Private four-L4 OpenCode c8 / public eval30 diagnostic\n',
                'The exact frozen seed-1846 first 30 public-evaluation tasks are queued at concurrency 8. '
                'Startup, model admission, inference, and archive share a 3,480-second internal clock '
                'with 180 seconds reserved inside it for archive, under a 3,600-second Kaggle limit. '
                'Only an isolated public scorer reads solution labels. '
                'This notebook is not submitted for leaderboard scoring.\n']},
            {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
             'source': source.splitlines(keepends=True)},
        ],
        'metadata': {
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python', 'version': '3.12'},
            'arc2026_matched_c8_eval30': metadata,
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
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(notebook, indent=1) + '\n')
    print(json.dumps({'notebook': str(OUT), 'sha256': sha(OUT),
                      'transport_manifest_sha256': metadata['transport_manifest_sha256'],
                      'frozen_challenge_sha256': PANEL_SHA,
                      'query_labels_embedded': False}, sort_keys=True))


if __name__ == '__main__':
    main()
