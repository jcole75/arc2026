#!/usr/bin/env python3
"""Mirror paired GH200 prompt runs and score their public predictions on the host."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import time


ROOT = Path('/home/jcole75/arc2026')
HOST = 'ubuntu@192.222.56.189'
REMOTE_BASE = '/lambda/nfs/east-3/arc2026-drm/runs'
ARCHIVE = Path('/media/jcole75/8T/arc2026-runs')
RESCUE_REPLICATION_RUN_ID = re.compile(
    r'opencode_rlm27_ctx65k_n30_c15_'
    r'(?:'
    r'(?:'
    r'(?:r0on_(?:on|rescue_only)|onoff_(?:on|off))_seed2026091[56]_replication'
    r'|transfer_(?:on|off)_seed2026091[78]_pair'
    r'|allocation_(?:challenge_seed2026091[789]|random_seed20260917'
    r'|reverse_random_seed20260918)'
    r'|allocation_multi_only_preserve12_seed2026091[89]'
    r'|multi_only_compact_skill_seed20260918'
    r'|user_system_prompt_seed20260918'
    r')_20260915_v1'
    r'|second_guess_diff_30min_seed20260920_20260915_v[1-5]'
    r'|first_candidate_receipt_(?:control|treatment)_seed20260919_20260915_v[4-6]'
    r'|first_candidate_receipt_(?:control|treatment)_replication_seed20260920_20260915_v1'
    r')'
)


def is_rescue_replication_run_id(run_id: str) -> bool:
    return RESCUE_REPLICATION_RUN_ID.fullmatch(run_id) is not None


def read(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temporary.replace(path)


def mirror(run_id: str, local: Path) -> None:
    remote = f'{REMOTE_BASE}/{run_id}'
    local.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        'rsync', '-a', '--exclude=/bundle', '--exclude=/text/http_capture',
        '--exclude=/text/pilot/scratch', '--exclude=*.log',
        HOST + ':' + remote + '/', str(local) + '/',
    # Terminal traces can exceed tens of megabytes.  A 45-second ceiling left
    # completed runs permanently unsealed on a slower NFS/SSH path, even
    # though rsync was making progress.  This is archival work after the timed
    # run, so allow the bounded transfer to finish.
    ], check=True, capture_output=True, timeout=300)


def mirror_terminal_trace_evidence(run_id: str, local: Path) -> None:
    """Archive audit-complete text traces without copying caches or databases."""
    remote = f'{REMOTE_BASE}/{run_id}/text/pilot/scratch'
    target = local / 'trace_scratch'
    target.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        'rsync', '-a', '--prune-empty-dirs',
        '--include=*/',
        '--include=solver.events.jsonl',
        '--include=no_write_rescue.events.jsonl',
        '--include=first_candidate_thinking_repair.events.jsonl',
        '--include=opencode.raw.stdout',
        '--include=opencode.raw.stderr',
        '--include=training_repl_journal.jsonl',
        '--include=training_repl_server.log',
        '--include=solver.py',
        '--include=solver_done.json',
        '--include=rlm_config.json',
        '--exclude=*',
        HOST + ':' + remote + '/', str(target) + '/',
    ], check=True, capture_output=True, timeout=300)


def capture_system_prompt(run_id: str, local: Path) -> None:
    target = local / 'SYSTEM_PROMPT.json'
    if target.exists():
        return
    subdir = 'text/' if (run_id.startswith('opencode_rlm27_prompt_') or
                         run_id.startswith('opencode_rlm27_quickconclusion_') or
                         is_rescue_replication_run_id(run_id) or
                         run_id in ('opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1',
                                    'opencode_rlm27_swift_nvfp4_vllm_n30_c15_20260914_v1',
                                    'opencode_rlm27_ctx65k_n30_c15_repetition_guard_20260914_v1',
                                    'opencode_rlm27_ctx65k_n30_c15_repetition_guard24_20260914_v1',
                                    'opencode_rlm27_ctx65k_n30_c15_visible_sjf_20260914_v1',
                                    'opencode_rlm27_ctx65k_n30_c15_generic_dsl_20260914_v1',
                                    'opencode_rlm27_ctx65k_n30_c15_visible_sjf_seed20260911_20260914_v1',
                                    'opencode_rlm27_ctx65k_n30_c15_challenge_seed20260911_20260914_v1',
                                    'opencode_rlm27_ctx65k_n30_c15_challenge_seed20260912_20260914_v1',
                                    'opencode_rlm27_ctx65k_n30_c15_visible_sjf_seed20260912_20260914_v1',
                                    'opencode_rlm27_ctx65k_n30_c15_identified_loop_recovery_after_seed2_20260914_v1',
                                    'opencode_rlm27_ctx65k_n30_c15_tool_visibility_control_20260914_v1',
                                    'opencode_rlm27_ctx65k_n30_c15_tool_visibility_pruned_20260914_v1',
                                    'opencode_rlm27_ctx65k_n30_c15_clean_control_repeat_20260914_v1',
                                    'opencode_rlm27_ctx65k_n30_c15_passive_prompt_control_20260914_v1',
                                    'opencode_rlm27_ctx65k_n30_c15_passive_capture_treatment_20260914_v1',
                                    'opencode_rlm27_ctx65k_n30_c15_passive_prompt_control_20260914_v2',
                                    'opencode_rlm27_ctx65k_n30_c15_passive_capture_treatment_20260914_v2',
                                    'opencode_rlm27_ctx65k_n30_c15_passive_prompt_control_20260914_v3',
                                    'opencode_rlm27_ctx65k_n30_c15_passive_capture_treatment_20260914_v3',
                                    'opencode_rlm27_ctx65k_n30_c15_passive_prompt_control_20260914_v4',
                                    'opencode_rlm27_ctx65k_n30_c15_passive_capture_treatment_20260914_v4',
                                    'opencode_rlm27_ctx65k_n30_c15_passive_capture_treatment_20260914_v5',
                                    'opencode_rlm27_ctx65k_n30_c15_inline_feedback_control_20260914_v1',
                                    'opencode_rlm27_ctx65k_n30_c15_inline_feedback_treatment_20260914_v1',
                                    'opencode_rlm27_ctx65k_n30_c15_native_continue_control_20260914_v1',
                                    'opencode_rlm27_ctx65k_n30_c15_native_continue_treatment_20260914_v1',
                                    'opencode_rlm27_ctx65k_n30_c15_default_compaction_seed20260910_20260914_v1',
                                    'opencode_rlm27_ctx65k_n30_c15_matched_compaction_seed20260910_20260914_v1',
                                    'opencode_rlm27_ctx65k_n30_c15_rescue_off_seed20260910_20260915_v1',
                                    'opencode_rlm27_ctx65k_n30_c15_rescue_on_seed20260910_20260915_v1',
                                    'opencode_rlm27_ctx65k_n30_c15_rescue_only_seed20260910_20260915_v1',
                                    'opencode_rlm27_ctx65k_n30_c15_generic_dsl_index_six_20260914_v1')) else ''
    remote = f'{REMOTE_BASE}/{run_id}/{subdir}http_capture'
    code = (
        'import hashlib,json,pathlib,sys\n'
        'base=pathlib.Path(sys.argv[1])\n'
        'for path in sorted(base.glob("*/request.body")):\n'
        ' forwarded=path.with_name("forwarded_request.body")\n'
        ' actual=forwarded if forwarded.exists() else path\n'
        ' try: body=json.loads(actual.read_text())\n'
        ' except (OSError,ValueError): continue\n'
        ' messages=body.get("messages") or []\n'
        ' prompts=[m.get("content") for m in messages if m.get("role")=="system"]\n'
        ' if not prompts or not isinstance(prompts[0],str): continue\n'
        ' text=prompts[0]\n'
        ' print(json.dumps({"text":text,"sha256":hashlib.sha256(text.encode()).hexdigest(),'
        '"characters":len(text),"request_body_sha256":hashlib.sha256(actual.read_bytes()).hexdigest(),'
        '"request_path":str(actual),"source":"model-facing first captured request"}))\n'
        ' break\n'
    )
    command = 'python3 -c ' + shlex.quote(code) + ' ' + shlex.quote(remote)
    raw = subprocess.check_output(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
                                   HOST, command], text=True, timeout=15)
    if raw.strip():
        value = json.loads(raw)
        if not value['text'] or hashlib.sha256(value['text'].encode()).hexdigest() != value['sha256']:
            raise ValueError('Captured system prompt hash mismatch')
        write(target, value)


def completed_task_ids(records: list[dict], challenges: dict) -> set[str]:
    """Count a task complete only after every expected query row is recorded."""
    seen = {task_id: set() for task_id in challenges}
    invalid = set()
    for row in records:
        task_id = row.get('task_id')
        if task_id not in challenges:
            continue
        query_count = len(challenges[task_id].get('test', []))
        test_index = row.get('test_index', 0 if query_count == 1 else None)
        if type(test_index) is not int or not 0 <= test_index < query_count:
            invalid.add(task_id)
        else:
            seen[task_id].add(test_index)
    return {
        task_id for task_id, indices in seen.items()
        if task_id not in invalid and indices == set(range(len(challenges[task_id].get('test', []))))
    }


def score(run_id: str, local: Path, bundle: Path) -> None:
    submission_path = local / 'text/pilot/submission.json'
    records_path = local / 'text/pilot/records.json'
    if not submission_path.is_file() or not records_path.is_file():
        return
    submission, records = read(submission_path), read(records_path)
    if not isinstance(submission, dict) or not isinstance(records, dict):
        return
    digest = hashlib.sha256(json.dumps(submission, sort_keys=True,
                                    separators=(',', ':')).encode()).hexdigest()
    if digest != records.get('metadata', {}).get('last_checkpoint_submission_sha256'):
        return
    challenges = read(bundle / 'challenges.json')
    # Most historical panels were drawn wholly from public evaluation.  Newer
    # task-disjoint development panels may deliberately mix public-evaluation
    # and training tasks.  Resolve each task against exactly one label source
    # rather than silently assuming every hex ID belongs to evaluation.
    solution_paths = {
        'arc_agi_2_evaluation': ROOT / 'data/arc-agi-2_evaluation_solutions.json',
        'arc_agi_2_training': ROOT / 'data/arc-agi-2_training_solutions.json',
    }
    solution_maps = {name: read(path) or {} for name, path in solution_paths.items()}
    plan = read(bundle / 'PLAN.json')
    if not challenges or not plan or plan['challenge_sha256'] != hashlib.sha256(
            (bundle / 'challenges.json').read_bytes()).hexdigest():
        raise ValueError('Panel/plan validation failed')
    solutions = {}
    solution_source = {}
    for task_id in challenges:
        matches = [name for name, values in solution_maps.items() if task_id in values]
        if len(matches) != 1:
            raise ValueError(f'{task_id}: expected exactly one solution source, got {matches}')
        source = matches[0]
        solutions[task_id] = solution_maps[source][task_id]
        solution_source[task_id] = source
    by_id = completed_task_ids(records.get('records', []), challenges)
    rows = []
    for task_id, task in challenges.items():
        targets = solutions[task_id]
        attempts = submission.get(task_id) or []
        top1 = sum(i < len(attempts) and attempts[i].get('attempt_1') == target
                   for i, target in enumerate(targets))
        top2 = sum(i < len(attempts) and any(
            attempts[i].get(f'attempt_{k}') == target for k in (1, 2))
            for i, target in enumerate(targets))
        rows.append({'task_id': task_id, 'query_count': len(targets),
                     'complete': task_id in by_id, 'top1_hits': top1, 'top2_hits': top2})
    total = sum(row['query_count'] for row in rows)
    started_path = local / 'STARTED'
    started = float(started_path.read_text()) if started_path.is_file() else None
    result = {
        'run_id': run_id, 'checkpoint_unix': time.time(),
        'elapsed_seconds_approx': time.time() - started if started else None,
        'task_count': len(rows), 'query_count': total,
        'complete_tasks': sum(row['complete'] for row in rows),
        'top1_hits': sum(row['top1_hits'] for row in rows),
        'top2_hits': sum(row['top2_hits'] for row in rows),
        'submission_sha256': digest, 'task_rows': rows,
        'labels_used_only_in_local_host_scorer': True,
        'solution_sources': {
            name: {
                'path': str(solution_paths[name]),
                'sha256': hashlib.sha256(solution_paths[name].read_bytes()).hexdigest(),
                'task_count': sum(source == name for source in solution_source.values()),
            }
            for name in solution_paths
            if any(source == name for source in solution_source.values())
        },
    }
    prior = read(local / 'HOST_SCORE.json') or {}
    if (prior.get('submission_sha256'), prior.get('complete_tasks')) != (
            digest, result['complete_tasks']):
        with (local / 'score_curve.jsonl').open('a') as handle:
            handle.write(json.dumps(result) + '\n')
    write(local / 'HOST_SCORE.json', result)


def capture_token_summary(run_id: str, local: Path) -> None:
    """Read response usage only after the timed run has reached TERMINAL."""
    target = local / 'TOKEN_SUMMARY_PER_TASK.json'
    if target.exists():
        return
    capture = f'{REMOTE_BASE}/{run_id}/text/http_capture'
    score_data = read(local / 'HOST_SCORE.json') or {}
    completed = score_data.get('complete_tasks')
    summarizer = ROOT / 'scripts/summarize_openai_http_capture.py'
    scratch = f'{REMOTE_BASE}/{run_id}/text/pilot/scratch'
    command = ['python3', '-', capture, '--scratch-root', scratch]
    if isinstance(completed, int) and completed > 0:
        command.extend(['--returned-tasks', str(completed)])
    process = subprocess.run(
        ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', HOST,
         shlex.join(command)], input=summarizer.read_text(), text=True,
        capture_output=True, timeout=180, check=True)
    summary = json.loads(process.stdout)
    write(target, summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--unit', required=True)
    args = parser.parse_args()
    if not (re.fullmatch(r'opencode_rlm27_prompt_(short|short_stripped|legacy_repeat)_n30_c16_20260913_v1', args.run_id)
            or is_rescue_replication_run_id(args.run_id)
            or re.fullmatch(r'opencode_rlm27_quickconclusion_(control|treatment)_n30_c15_1200_seed18_20260919_v1', args.run_id)
            or args.run_id == 'opencode_rlm27_quickconclusion_disjointconfirm_n30_c15_1200_seed31_20260919_v1'
            or args.run_id == 'opencode_rlm27_quickconclusion_disjointcontrol_n30_c15_1200_seed31_20260919_v1'
            or args.run_id == 'opencode_rlm27_quickconclusion_unmod2_diagnostic_n30_c15_1200_seed31_20260919_v2'
            or args.run_id in (
                'opencode_rlm27_quickconclusion_yesno8_admission_n30_c15_1200_seed32_20260919_v1',
                'opencode_rlm27_quickconclusion_yesno8_matchedcontrol_n30_c15_1200_seed32_20260919_v1',
                'opencode_rlm27_quickconclusion_finalcontrol_n30_c15_1200_seed34_20260919_v1',
                'opencode_rlm27_quickconclusion_finalcontrol_n30_c15_1200_seed18_20260919_v2',
                'opencode_rlm27_quickconclusion_outpututility_final30_n30_c15_1200_seed18_20260919_v1',
                'opencode_rlm27_quickconclusion_full120_c15_3600_seed18_20260919_v1',
                'opencode_rlm27_quickconclusion_full120_taskcap1200_c15_3600_seed18_20260919_v1',
                'opencode_rlm27_quickconclusion_full120_c15_3600_seed18_20260919_v2',
                'opencode_rlm27_quickconclusion_full120_taskcap1200_c15_3600_seed18_20260919_v2',
                'opencode_rlm27_quickconclusion_full120_c15_3600_seed18_20260919_v3',
                'opencode_rlm27_quickconclusion_full120_taskcap1200_c15_3600_seed18_20260919_v3',
                'opencode_rlm27_quickconclusion_full120_taskcap1200_c15_3600_seed18_20260919_v4',
                'opencode_rlm27_quickconclusion_full120_taskcap1000_c15_3600_seed18_20260919_v1',
                'opencode_rlm27_quickconclusion_full120_taskcap1200_rep2_c15_3600_seed18_20260919_v1',
                'opencode_rlm27_quickconclusion_inline_train_control_n30_c15_1200_seed18_20260919_v1',
                'opencode_rlm27_quickconclusion_inline_train_treatment_n30_c15_1200_seed18_20260919_v1',
            )
            or args.run_id in ('opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1',
                               'opencode_rlm27_prompt_short_stripped_repeat_n30_c16_20260914_v1',
                               'opencode_rlm27_swift_nvfp4_vllm_n30_c15_20260914_v1',
                               'opencode_rlm27_ctx65k_n30_c15_repetition_guard_20260914_v1',
                               'opencode_rlm27_ctx65k_n30_c15_repetition_guard24_20260914_v1',
                               'opencode_rlm27_ctx65k_n30_c15_visible_sjf_20260914_v1',
                               'opencode_rlm27_ctx65k_n30_c15_generic_dsl_20260914_v1',
                               'opencode_rlm27_ctx65k_n30_c15_visible_sjf_seed20260911_20260914_v1',
                               'opencode_rlm27_ctx65k_n30_c15_challenge_seed20260911_20260914_v1',
                               'opencode_rlm27_ctx65k_n30_c15_challenge_seed20260912_20260914_v1',
                               'opencode_rlm27_ctx65k_n30_c15_visible_sjf_seed20260912_20260914_v1',
                               'opencode_rlm27_ctx65k_n30_c15_identified_loop_recovery_after_seed2_20260914_v1',
                               'opencode_rlm27_ctx65k_n30_c15_tool_visibility_control_20260914_v1',
                               'opencode_rlm27_ctx65k_n30_c15_tool_visibility_pruned_20260914_v1',
                               'opencode_rlm27_ctx65k_n30_c15_clean_control_repeat_20260914_v1',
                               'opencode_rlm27_ctx65k_n30_c15_passive_prompt_control_20260914_v1',
                               'opencode_rlm27_ctx65k_n30_c15_passive_capture_treatment_20260914_v1',
                               'opencode_rlm27_ctx65k_n30_c15_passive_prompt_control_20260914_v2',
                               'opencode_rlm27_ctx65k_n30_c15_passive_capture_treatment_20260914_v2',
                               'opencode_rlm27_ctx65k_n30_c15_passive_prompt_control_20260914_v3',
                               'opencode_rlm27_ctx65k_n30_c15_passive_capture_treatment_20260914_v3',
                               'opencode_rlm27_ctx65k_n30_c15_passive_prompt_control_20260914_v4',
                               'opencode_rlm27_ctx65k_n30_c15_passive_capture_treatment_20260914_v4',
                               'opencode_rlm27_ctx65k_n30_c15_passive_capture_treatment_20260914_v5',
                               'opencode_rlm27_ctx65k_n30_c15_inline_feedback_control_20260914_v1',
                               'opencode_rlm27_ctx65k_n30_c15_inline_feedback_treatment_20260914_v1',
                               'opencode_rlm27_ctx65k_n30_c15_native_continue_control_20260914_v1',
                               'opencode_rlm27_ctx65k_n30_c15_native_continue_treatment_20260914_v1',
                               'opencode_rlm27_ctx65k_n30_c15_default_compaction_seed20260910_20260914_v1',
                               'opencode_rlm27_ctx65k_n30_c15_matched_compaction_seed20260910_20260914_v1',
                               'opencode_rlm27_ctx65k_n30_c15_rescue_off_seed20260910_20260915_v1',
                               'opencode_rlm27_ctx65k_n30_c15_rescue_on_seed20260910_20260915_v1',
                               'opencode_rlm27_ctx65k_n30_c15_rescue_only_seed20260910_20260915_v1',
                               'opencode_rlm27_ctx65k_n30_c15_generic_dsl_index_six_20260914_v1')):
        raise ValueError('Unexpected run ID')
    local = ROOT / 'eval_out' / args.run_id
    bundle = ARCHIVE / f'{args.run_id}_prepared/bundle'
    failures = 0
    # A remote outage is not evidence that the run stopped. Keep the observer
    # alive until a terminal marker or authoritative unit state is seen.
    while True:
        try:
            mirror(args.run_id, local)
            capture_system_prompt(args.run_id, local)
            score(args.run_id, local, bundle)
            state = subprocess.check_output(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
                HOST, 'systemctl', '--user', 'show', args.unit, '-p', 'ActiveState', '--value'],
                text=True, timeout=15).strip()
            failures = 0
            (local / 'OBSERVER_WARNING.json').unlink(missing_ok=True)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            failures += 1
            write(local / 'OBSERVER_WARNING.json', {'unix': time.time(), 'failures': failures,
                                                     'error': repr(exc)})
            time.sleep(min(60, 15 * failures))
            continue
        if (local / 'TERMINAL').exists():
            # The fixed-budget wrapper writes its top-level terminal marker
            # immediately before its final receipts.  A mirror can therefore
            # observe TERMINAL while BUDGET_RESULT.json is still absent.  Do
            # not seal that partial snapshot.  Wait for the unit to stop, then
            # perform one final authoritative mirror and rescore the terminal
            # submission before archiving the larger traces.
            if state in ('active', 'activating'):
                time.sleep(5)
                continue
            mirror(args.run_id, local)
            capture_system_prompt(args.run_id, local)
            score(args.run_id, local, bundle)
            mirror_terminal_trace_evidence(args.run_id, local)
            capture_token_summary(args.run_id, local)
            write(local / 'OBSERVER_TERMINAL.json', {'unix': time.time(), 'unit_state': state,
                                                     'terminal': True})
            break
        if state not in ('active', 'activating'):
            # The unit may exit before its terminal receipts have appeared on
            # NFS or before the latest mirror has copied them. Keep observing
            # until the sealed result is actually present locally.
            write(local / 'OBSERVER_WAITING_FOR_TERMINAL.json',
                  {'unix': time.time(), 'unit_state': state})
        time.sleep(15)


if __name__ == '__main__':
    main()
