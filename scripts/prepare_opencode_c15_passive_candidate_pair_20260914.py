#!/usr/bin/env python3
"""Freeze a matched prompt control and passive-capture treatment; do not dispatch."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

from scripts.run_opencode_fixed_run_budget import validate_bundle


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path('/media/jcole75/8T/arc2026-runs')
REMOTE = Path('/lambda/nfs/east-3/arc2026-drm/runs')
BASE_ID = 'opencode_rlm27_ctx65k_n30_c15_clean_control_repeat_20260914_v1'
CONTROL_ID = 'opencode_rlm27_ctx65k_n30_c15_passive_prompt_control_20260914_v4'
TREATMENT_ID = 'opencode_rlm27_ctx65k_n30_c15_passive_capture_treatment_20260914_v4'
RECEIPT = ROOT/'docs/experiments/opencode_c15_passive_candidate_pair_preparation_20260914.json'
OVERLAY = (
    'scripts/opencode_early_snapshot_queue.py',
    'scripts/opencode_passive_candidate_verification.py',
    'scripts/opencode_passive_candidate_coordinator.py',
    'scripts/opencode_passive_publication.py',
    'src/modules/opencode_reasoning_candidates.py',
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_manifest(bundle: Path) -> None:
    (bundle/'SHA256SUMS').write_text(''.join(
        f'{sha(path)}  {path.relative_to(bundle)}\n'
        for path in sorted(bundle.rglob('*'))
        if path.is_file() and path.name != 'SHA256SUMS'
    ))


def patch_frozen_controller(bundle: Path) -> None:
    """Keep the run-specific command branch from the clean reference verbatim."""
    path=bundle/'scripts/run_rlm_vision_pair.py'
    frozen=path.read_text()
    current=(ROOT/'scripts/run_rlm_vision_pair.py').read_text()
    helper=current[current.index('def _append_passive_candidate_flags('):
                   current.index('def generation_command(',current.index('def _append_passive_candidate_flags('))]
    anchor='def generation_command(plan, arm, folder, bundle):\n'
    if frozen.count(anchor)!=1:
        raise ValueError('frozen command entrypoint changed')
    frozen=frozen.replace('import json\n','import json\nimport math\n',1)
    frozen=frozen.replace(anchor,helper+anchor,1)
    target='''        if plan.get("prune_unused_opencode_tools") is True:
            run.insert(run.index("--detailed-training-feedback"), "--prune-unused-opencode-tools")
        return run
'''
    if frozen.count(target)!=1:
        raise ValueError('frozen special branch changed')
    frozen=frozen.replace(target,target.replace('        return run\n',
                                           '        return _append_passive_candidate_flags(run, plan)\n'),1)
    path.write_text(frozen)
    compile(frozen,str(path),'exec')


def patch_frozen_fallback(bundle: Path) -> None:
    """Graft only passive-capture plumbing onto the clean reference fallback."""
    path=bundle/'scripts/run_nvarc_opencode_fallback.py'
    source=path.read_text()
    current=(ROOT/'scripts/run_nvarc_opencode_fallback.py').read_text()

    def replace(old: str, new: str, *, count: int = 1) -> None:
        nonlocal source
        if source.count(old)!=count:
            raise ValueError(f'frozen fallback anchor changed: {old[:70]!r} count={source.count(old)}')
        source=source.replace(old,new)

    replace('        worker_args = _bounded_worker_args(args, endpoint)\n',
            '        worker_args = _bounded_worker_args(args, endpoint)\n'
            '        passive = getattr(args, "_passive_candidate_coordinator", None)\n'
            '        if passive is not None:\n'
            '            worker_args._completed_candidate_sink = passive.sink_for_task(task_id)\n'
            '            worker_args._completed_candidate_cutoff_unix = passive.cutoff_unix\n')
    replace('            **protocol.early_source_prompt_identity(args),\n',
            '            **protocol.early_source_prompt_identity(args),\n'
            "            **({'passive_candidate_prompt': True} if getattr(args, 'passive_candidate_prompt', False) else {}),\n"
            "            **({'passive_candidate_capture': {\n"
            "                'cutoff_unix': args.passive_candidate_cutoff_unix,\n"
            "                'workers': args.passive_candidate_workers,\n"
            "                'max_events': args.passive_candidate_max_events,\n"
            "                'verifier_timeout': args.passive_candidate_verifier_timeout,\n"
            "            }} if getattr(args, 'passive_candidate_cutoff_unix', None) is not None else {}),\n")
    start=current.index('def publish_progress(')
    end=current.index('\n\ndef ',start)
    new_function=current[start:end]
    start=source.index('def publish_progress(')
    end=source.index('\n\ndef ',start)
    source=source[:start]+new_function+source[end:]
    replace('    parser.add_argument("--no-task-timeout", action="store_true",\n'
            '                        help="Disable root analysis and delivery wall-clock deadlines (single-code-only).")\n',
            '    parser.add_argument("--no-task-timeout", action="store_true",\n'
            '                        help="Disable root analysis and delivery wall-clock deadlines (single-code-only).")\n'
            '    parser.add_argument("--passive-candidate-prompt", action="store_true")\n'
            '    parser.add_argument("--passive-candidate-cutoff-unix", type=float)\n'
            '    parser.add_argument("--passive-candidate-workers", type=int)\n'
            '    parser.add_argument("--passive-candidate-max-events", type=int)\n'
            '    parser.add_argument("--passive-candidate-verifier-timeout", type=float)\n')
    start=current.index('    passive_options = (args.passive_candidate_workers')
    end=current.index('    try:\n        protocol._terminal_artifact_recovery_settings(args)',start)
    validation=current[start:end]
    replace('    try:\n        protocol._terminal_artifact_recovery_settings(args)',
            validation+'    try:\n        protocol._terminal_artifact_recovery_settings(args)')
    replace('    saved_metadata: dict[str, Any] = {}\n',
            '    saved_metadata: dict[str, Any] = {}\n'
            '    saved_passive_bank: list[dict[str, Any]] = []\n')
    replace('            saved_metadata = dict(saved.get("metadata") or {})\n',
            '            saved_metadata = dict(saved.get("metadata") or {})\n'
            "            bank = saved.get('passive_candidates') or []\n"
            "            if not isinstance(bank, list) or any(not isinstance(item, dict) for item in bank):\n"
            "                raise SystemExit('invalid saved passive candidate bank')\n"
            '            saved_passive_bank = bank\n')
    start=current.index('    passive_coordinator = None\n')
    end=current.index('    metadata = {\n',start)
    coordinator=current[start:end]
    replace('    args.stop_at_unix = stop_at\n',
            '    args.stop_at_unix = stop_at\n'+coordinator)
    replace('        **protocol.early_source_prompt_identity(args),\n        "context_size":',
            '        **protocol.early_source_prompt_identity(args),\n'
            "        **({'passive_candidate_prompt': True} if getattr(args, 'passive_candidate_prompt', False) else {}),\n"
            '        "context_size":')
    start=current.index('    def passive_publication_kwargs() -> dict[str, Any]:\n')
    end=current.index('    merge_stats = publish_progress(',start)
    publication_helper=current[start:end]
    replace('    if args.airv_mode == "progressive2":\n'
            '        metadata["progressive_view_attempts"] = list(saved_metadata.get("progressive_view_attempts") or [])\n'
            '    merge_stats = publish_progress(\n',
            '    if args.airv_mode == "progressive2":\n'
            '        metadata["progressive_view_attempts"] = list(saved_metadata.get("progressive_view_attempts") or [])\n'
            +publication_helper+'    merge_stats = publish_progress(\n')
    replace('        require_clean_protocol=not args.allow_unclean_protocol,\n    )',
            '        require_clean_protocol=not args.allow_unclean_protocol,\n'
            '        **passive_publication_kwargs(),\n    )',count=2)
    replace('                completed, _ = wait(active, return_when=FIRST_COMPLETED)\n',
            '                completed, _ = wait(active, timeout=0.2 if passive_coordinator else None,\n'
            '                                    return_when=FIRST_COMPLETED)\n'
            '                if passive_coordinator is not None and passive_coordinator.drain():\n'
            '                    merge_stats = publish_progress(\n'
            '                        records=records, nvarc_submission=nvarc_submission,\n'
            '                        challenges=challenges, slot_report=slot_report,\n'
            '                        output_path=args.output, records_path=records_path,\n'
            '                        metadata=metadata,\n'
            '                        require_clean_protocol=not args.allow_unclean_protocol,\n'
            '                        **passive_publication_kwargs(),\n'
            '                    )\n')
    main_start=source.index('def main() -> int:')
    before_main, main_source=source[:main_start],source[main_start:]
    old='                        require_clean_protocol=not args.allow_unclean_protocol,\n                    )'
    if main_source.count(old)!=1:
        raise ValueError('frozen main task publication changed')
    main_source=main_source.replace(old,
            '                        require_clean_protocol=not args.allow_unclean_protocol,\n'
            '                        **passive_publication_kwargs(),\n                    )',1)
    source=before_main+main_source
    replace('    metadata["finished_unix"] = time.time()\n',
            '    if passive_coordinator is not None:\n'
            '        passive_coordinator.drain()\n'
            '        passive_coordinator.close()\n'
            '        passive_coordinator.drain()\n'
            '    metadata["finished_unix"] = time.time()\n')
    path.write_text(source)
    compile(source,str(path),'exec')


def patch_frozen_evaluator(bundle: Path) -> None:
    path=bundle/'scripts/eval_opencode_precommit_reconcile_arc2.py'
    source=path.read_text()
    old='            prompt=current_prompt,\n'
    if source.count(old)!=1:
        raise ValueError('frozen stage forwarding changed')
    source=source.replace(old,
        '            completed_candidate_sink=getattr(args, "_completed_candidate_sink", None),\n'
        '            completed_candidate_cutoff_unix=getattr(args, "_completed_candidate_cutoff_unix", None),\n'
        +old,1)
    old='            if source_sink is not None else\n'
    if source.count(old)!=1:
        raise ValueError('frozen host prompt changed')
    source=source.replace(old,
        "            if source_sink is not None or getattr(args, 'passive_candidate_prompt', False) else\n",1)
    start=source.index('def execute_task_solver(')
    end=source.index('\n\n_SHELL_COMMAND_START',start)
    segment=source[start:end]
    old='    test_inputs: list[Any] | None = None,\n'
    if segment.count(old)!=1:
        raise ValueError('frozen grouped executor signature changed')
    segment=segment.replace(old,old+
        '    timeout_s: float = 120,\n    deadline_unix: float | None = None,\n',1)
    old='    fixture_restore = restore_host_fixture(scratch_dir, host_fixture) if host_fixture is not None else None\n'
    if segment.count(old)!=1:
        raise ValueError('frozen grouped executor setup changed')
    segment=segment.replace(old,
        "    if deadline_unix is not None and not math.isfinite(float(deadline_unix)):\n"
        "        raise ValueError('host solver deadline must be finite')\n"+old+
        "    def stage_timeout() -> float:\n"
        "        if deadline_unix is None:\n            return timeout_s\n"
        "        remaining = float(deadline_unix) - time.time()\n"
        "        if remaining <= 0:\n"
        "            raise subprocess.TimeoutExpired('host solver run deadline', 0)\n"
        "        return min(timeout_s, remaining)\n",1)
    old='        sandbox_python_prefix=sandbox_python_prefix,\n    )'
    if segment.count(old)!=2:
        raise ValueError('frozen grouped executor stages changed')
    segment=segment.replace(old,
        '        sandbox_python_prefix=sandbox_python_prefix,\n'
        '        timeout_s=stage_timeout(),\n    )')
    source=source[:start]+segment+source[end:]
    path.write_text(source)
    compile(source,str(path),'exec')


def patch_frozen_arc_runner(bundle: Path) -> None:
    """Observe completed messages without changing the frozen task runtime."""
    path=bundle/'src/modules/opencode_arc_runner.py'
    source=path.read_text()
    current=(ROOT/'src/modules/opencode_arc_runner.py').read_text()
    start=source.index('def run_opencode_agent(')
    end=len(source)
    segment=source[start:end]
    old='    native_compaction_continue_plugin_sha256: str | None = None,\n'
    if segment.count(old)!=1:
        raise ValueError('frozen arc runner signature changed')
    segment=segment.replace(old,old+
        '    completed_candidate_sink: Callable[[bytes, dict[str, Any]], object] | None = None,\n'
        '    completed_candidate_cutoff_unix: float | None = None,\n',1)
    observer_start=current.index('    candidate_observer = None\n',current.index('def run_opencode_agent('))
    observer_end=current.index('    if _OPENCODE_SHUTDOWN.is_set():',observer_start)
    observer=current[observer_start:observer_end]
    old='    native_env = native_bash_timeout_env(bash_default_timeout_ms)\n'
    if segment.count(old)!=1:
        raise ValueError('frozen arc runner setup changed')
    segment=segment.replace(old,old+observer,1)
    old='                    if stop_path is not None and stop_path.is_file():\n'
    if segment.count(old)!=1:
        raise ValueError('frozen arc runner monitor changed')
    segment=segment.replace(old,'                    poll_completed_candidates(raw_stdout)\n'+old,1)
    old='                    _ACTIVE_OPENCODE_PROCESS_GROUPS.discard(process.pid)\n'
    if segment.count(old)!=1:
        raise ValueError('frozen arc runner cleanup changed')
    segment=segment.replace(old,old+'                poll_completed_candidates(raw_stdout, returned=True)\n',1)
    old='            "reasoning_capture": reasoning_capture,\n'
    if segment.count(old)!=1:
        raise ValueError('frozen arc runner journal changed')
    journal=current[current.index('            **({"completed_candidate_capture": {',current.index('def run_opencode_agent(')):
                    current.index('            "reasoning": reasoning_capture["text"],',current.index('def run_opencode_agent('))]
    segment=segment.replace(old,old+journal,1)
    source=source[:start]+segment+source[end:]
    path.write_text(source)
    compile(source,str(path),'exec')


def prepare(source: Path, run_id: str, predecessor: str, capture: bool) -> tuple[Path, dict]:
    bundle = RUNS/f'{run_id}_prepared/bundle'
    if bundle.parent.exists():
        raise FileExistsError(bundle.parent)
    shutil.copytree(source, bundle, ignore=shutil.ignore_patterns('__pycache__','*.pyc','*.pyo'))
    for name in OVERLAY:
        destination = bundle/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/name, destination)
    patch_frozen_fallback(bundle)
    patch_frozen_controller(bundle)
    patch_frozen_evaluator(bundle)
    patch_frozen_arc_runner(bundle)
    plan = json.loads((bundle/'PLAN.json').read_text())
    remote = REMOTE/run_id
    plan.update({
        'run_id': run_id, 'experiment': run_id,
        'remote_output': str(remote), 'remote_bundle': str(remote/'bundle'),
        'container': 'arc-c15-'+('passive-capture' if capture else 'passive-control')+'-20260914-v4',
        'predecessor': str(REMOTE/predecessor),
        'source_run_id': BASE_ID, 'source_bundle': str(source),
        'dispatch_status': 'prepared_not_dispatched',
        'passive_candidate_prompt': True,
        'passive_candidate_capture': ({'workers': 4, 'max_events': 2048,
            'verifier_timeout_seconds': 120,
            'cleanup_reserve_seconds': 30} if capture else None),
        'purpose': 'Isolate host-only completed-boundary candidate preservation.',
        'comparison_scope': ('Same public30/43 panel, model, serving, task order, seed, c15, '
                             'disclosed prompt and one-hour startup-through-cleanup budget; '
                             'only passive host verification/publication differs.'),
    })
    (bundle/'PLAN.json').write_text(json.dumps(plan,indent=2,sort_keys=True)+'\n')
    write_manifest(bundle)
    subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=bundle,check=True)
    validate_bundle(bundle)
    return bundle,plan


def control_command(bundle: Path, plan: dict) -> list[str]:
    sys.path.insert(0,str(bundle/'scripts'))
    try:
        spec=importlib.util.spec_from_file_location('frozen_passive_controller',
                                                    bundle/'scripts/run_rlm_vision_pair.py')
        if spec is None or spec.loader is None:
            raise RuntimeError('prepared controller unavailable')
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.generation_command(plan,plan['arms'][0],
                                         Path(plan['remote_output'])/'text',
                                         Path(plan['remote_bundle']))
    finally:
        sys.path.pop(0)


def main() -> None:
    source=RUNS/f'{BASE_ID}_prepared/bundle'
    subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=source,check=True)
    base=json.loads((source/'PLAN.json').read_text())
    if (base.get('run_id')!=BASE_ID or base.get('task_count')!=30
        or base.get('query_count')!=43 or base.get('concurrency')!=15
        or base.get('external_budget_seconds')!=3600
        or base.get('query_labels_deployed') is not False):
        raise ValueError('clean reference identity changed')
    control,cplan=prepare(source,CONTROL_ID,BASE_ID,False)
    treatment,tplan=prepare(source,TREATMENT_ID,CONTROL_ID,True)
    files={p.relative_to(control).as_posix() for p in control.rglob('*') if p.is_file()}
    if files!={p.relative_to(treatment).as_posix() for p in treatment.rglob('*') if p.is_file()}:
        raise ValueError('pair bundle inventories differ')
    changed={p for p in files if sha(control/p)!=sha(treatment/p)}
    if changed!={'PLAN.json','SHA256SUMS'}:
        raise ValueError(f'pair code differs: {sorted(changed)}')
    reference=json.loads((ROOT/'docs/experiments/opencode_clean_control_repeat_preparation_20260914.json').read_text())
    expected=[word.replace(BASE_ID,CONTROL_ID) for word in reference['inference_argv']]
    expected.append('--passive-candidate-prompt')
    actual=control_command(control,cplan)
    if actual!=expected:
        raise ValueError('prepared control command differs from clean reference beyond paths and prompt disclosure')
    receipt={
        'schema':'opencode-passive-candidate-pair-preparation-v1',
        'status':'prepared_not_dispatched_or_scored',
        'source_run_id':BASE_ID,'control_run_id':CONTROL_ID,'treatment_run_id':TREATMENT_ID,
        'panel_sha256':sha(control/'challenges.json'),
        'control_manifest_sha256':sha(control/'SHA256SUMS'),
        'treatment_manifest_sha256':sha(treatment/'SHA256SUMS'),
        'code_identical_between_pair':True,'changed_files_between_pair':sorted(changed),
        'control_command_matches_reference_plus_disclosure':True,
        'control_argv':actual,
        'predecessor_chain':[BASE_ID,CONTROL_ID,TREATMENT_ID],
        'query_labels_deployed':False,
        'cutoff_policy':'controller STARTED + 3600 seconds - 30 seconds publication reserve',
        'reserve_basis':'Two recent fixed-budget units released at +3603.80s and +3604.05s; 30s is a prospective conservative allowance, not a retroactive adjustment.',
        'limit':'Local preparation only. Remote import/preflight, forwarded payload and end-to-end GPU run unverified.',
    }
    RECEIPT.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    print(RECEIPT)


if __name__=='__main__':
    main()
