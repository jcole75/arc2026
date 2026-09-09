"""Bounded, read-only observation of explicitly owned local research jobs."""
import json
import hashlib
import re
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path('/media/jcole75/8T/arc2026-runs')
PROFILE = 'arc-nvarc93k-stage-profile3-20260908.service'
UNO = 'arc-uno-fp32-trace64-20260909.service'
UNO_BF16 = 'arc-nvarc-uno-bf16-canary-20260909.service'
UNO_BF16_ROOT = ARCHIVE / 'nvarc_uno_bf16_canary_20260909'
UNO_ADAPTER = 'arc-nvarc-uno-adapter-smoke-20260909.service'
UNO_ADAPTER_ROOT = ARCHIVE / 'nvarc_uno_adapter_smoke_20260909'
UNO_ADAPTER_QUEUE = ARCHIVE / 'nvarc_uno_adapter_smoke_20260909.QUEUED.json'
UNO_GRID = 'arc-nvarc-uno-grid-benchmark-20260909.service'
UNO_GRID_ROOT = ARCHIVE / 'nvarc_uno_grid_benchmark_20260909'
UNO_GRID_PREPARED = ARCHIVE / 'nvarc_uno_grid_benchmark_20260909_prepared'
UNO_GRID_QUEUE = ARCHIVE / 'nvarc_uno_grid_benchmark_20260909.QUEUED.json'
NATIVE_COMPACTION_CAPTURE_DIR = 'opencode_native_compaction_host_candidates_20260909_importfix1'
NATIVE_COMPACTION_ARMS = {
    'control': 'opencode_rlm_27b_native_continue_control_random15_20260909_importfix1',
    'treatment': 'opencode_rlm_27b_native_continue_random15_20260909_importfix1',
}
EARLY_HYPOTHESIS_CAPTURE_DIR = 'opencode_early_hypothesis_host_candidates_20260909_importfix1'
EARLY_HYPOTHESIS_ARMS = {
    'control': 'opencode_rlm_27b_early_hypothesis_control_random15_20260909_importfix1',
    'treatment': 'opencode_rlm_27b_early_hypothesis_random15_20260909_importfix1',
}
LOCAL9B_JUDGE27_ROOT = ARCHIVE / 'opencode_local9b_judge27_screen_development15_20260909'
LOCAL9B_JUDGE27_UNIT = 'arc-local9b-judge27-pilot-20260909.service'
LOCAL9B_JUDGE27_SERVER_UNIT = 'arc-local9b-judge27-screen-20260909.service'
LOCAL9B_JUDGE27_REASONING_ROOT = ARCHIVE / 'opencode_local9b_judge27_screen_development15_20260909_reasoning1024'
LOCAL9B_JUDGE27_REASONING_UNIT = 'arc-local9b-judge27-reasoning1024-pilot-20260909.service'
_cache = None
_cached_at = 0
_lock = threading.Lock()


def _read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def _command(args):
    result = subprocess.run(args, capture_output=True, text=True, timeout=3)
    return result.stdout


def _unit(name):
    raw = _command(['systemctl', '--user', 'show', name, '-p', 'ActiveState',
                    '-p', 'SubState', '-p', 'MainPID'])
    return dict(line.split('=', 1) for line in raw.splitlines() if '=' in line)


def _live_unit(unit):
    """Require a live systemd process before projecting a job as running."""
    if unit.get('ActiveState') != 'active':
        return False
    try:
        return int(unit.get('MainPID', '0')) > 0
    except (TypeError, ValueError):
        return False


def _uno_bf16_canary_job():  # noqa: PLR0912
    """Project the Uno BF16 canary using only local receipts/process evidence."""
    plan_path = UNO_BF16_ROOT / 'canary_plan.json'
    status_path = UNO_BF16_ROOT / 'STATUS.json'
    started_path = UNO_BF16_ROOT / 'STARTED.json'
    failure_path = UNO_BF16_ROOT / 'FAILED.json'
    result_path = UNO_BF16_ROOT / 'canary_result.json'
    plan_present = plan_path.is_file()
    status_present = status_path.is_file()
    started_present = started_path.is_file()
    failure_present = failure_path.is_file()
    result_present = result_path.is_file()
    plan = _read(plan_path) if plan_present else {}
    status_receipt = _read(status_path) if status_present else {}
    failure = _read(failure_path) if failure_present else {}
    result = _read(result_path) if result_present else {}
    try:
        unit = _unit(UNO_BF16)
    except (OSError, subprocess.SubprocessError):
        unit = {}
    process_active = _live_unit(unit)
    if process_active and plan_present:
        status = 'running'
    elif process_active:
        status = 'active_without_plan'
    elif result_present:
        status = str(result.get('status') or 'complete')
    elif failure_present or status_receipt.get('status') in {'failed', 'error'}:
        status = str(failure.get('status') or status_receipt.get('status') or 'failed')
    elif started_present:
        status = 'inactive_without_terminal_receipt'
    elif plan_present:
        status = 'prepared'
    else:
        status = 'not_prepared'

    optimization = plan.get('optimization') if isinstance(plan.get('optimization'), dict) else {}
    expected_steps = optimization.get('optimizer_steps', 16)
    try:
        expected_steps = int(expected_steps)
    except (TypeError, ValueError):
        expected_steps = 16
    expected_steps = max(1, expected_steps)
    step = 0
    status_steps = status_receipt.get('completed_steps')
    if isinstance(status_steps, int) and not isinstance(status_steps, bool):
        step = max(0, min(status_steps, expected_steps))
    journal = ''
    if process_active:
        try:
            journal = _command(['journalctl', '--user', '-u', UNO_BF16, '-n', '120', '--no-pager', '-o', 'cat'])
        except (OSError, subprocess.SubprocessError):
            journal = ''
    step_matches = re.findall(r'\[uno-canary\]\s+step=(\d+)/(\d+)', journal)
    if step_matches and step == 0:
        step = int(step_matches[-1][0])
        expected_steps = max(1, int(step_matches[-1][1]))
    elif result_present:
        losses = result.get('losses')
        if step == 0 and isinstance(losses, list):
            step = min(len(losses), expected_steps)

    pre = result.get('pre_validation') if isinstance(result.get('pre_validation'), dict) else {}
    if not pre and isinstance(status_receipt.get('validation_pre'), dict):
        pre = status_receipt['validation_pre']
    post = result.get('post_validation') if isinstance(result.get('post_validation'), dict) else {}
    if not post and isinstance(status_receipt.get('validation_post'), dict):
        post = status_receipt['validation_post']
    pre_agreement = pre.get('next_token_agreement')
    post_agreement = post.get('next_token_agreement')
    pre_available = isinstance(pre_agreement, (int, float)) and not isinstance(pre_agreement, bool)
    post_available = isinstance(post_agreement, (int, float)) and not isinstance(post_agreement, bool)
    validation_available = pre_available or post_available
    if pre_available and post_available:
        validation_detail = (
            f'pre/post next-token agreement {float(pre_agreement):.4f}/{float(post_agreement):.4f}'
        )
    elif pre_available:
        validation_detail = f'pre next-token agreement {float(pre_agreement):.4f}'
    elif post_available:
        validation_detail = f'post next-token agreement {float(post_agreement):.4f}'
    else:
        validation_detail = 'pre/post validation agreement unavailable until validation runs'
    if validation_available:
        teacher_delta = result.get(
            'teacher_clean_max_abs_pre_post',
            status_receipt.get('teacher_clean_max_abs_pre_post'),
        )
        if isinstance(teacher_delta, (int, float)) and not isinstance(teacher_delta, bool):
            validation_detail += f' · clean-teacher max Δ {float(teacher_delta):.3g}'

    stage = str(status_receipt.get('stage') or '')
    adapter_status_path = UNO_ADAPTER_ROOT / 'STATUS.json'
    adapter_status_receipt = _read(adapter_status_path) if adapter_status_path.is_file() else {}
    adapter_runtime_verified = (
        adapter_status_receipt.get('status') == 'complete'
        and adapter_status_receipt.get('adapter_engine_load_verified') is True
    )
    if adapter_runtime_verified and status == 'complete_training_runtime_load_pending':
        status = 'complete_runtime_verified'
    if status == 'prepared':
        phase = 'Prepared; awaiting explicit --run process'
    elif status == 'running':
        if stage == 'model_load':
            phase = f'Loading weights · step {step}/{expected_steps}'
        elif stage in {'pre_validation', 'post_validation', 'adapter_export'}:
            phase = f'{stage.replace("_", " ").title()} · step {step}/{expected_steps}'
        else:
            phase = f'Training step {step}/{expected_steps}'
    elif status == 'active_without_plan':
        phase = 'Unit active without bound canary plan; status unbound'
    elif result_present and status.startswith('complete'):
        phase = (
            'Training complete; adapter runtime smoke verified'
            if adapter_runtime_verified
            else 'Training complete; runtime engine load remains pending'
        )
    elif status in {'failed', 'error'}:
        phase = 'Training failed; preserved failure receipt'
    elif status == 'inactive_without_terminal_receipt':
        phase = 'Process ended without a terminal canary receipt'
    elif status == 'not_prepared':
        phase = 'No canary plan or result found'
    else:
        phase = status.replace('_', ' ')

    detail = (
        f'{step}/{expected_steps} optimizer steps · {validation_detail} · '
        'training-only BF16 canary · no ARC score or speedup claim'
    )
    return dict(
        id='nvarc-uno-bf16-canary',
        title='NVARC Qwen3-4B · Uno BF16 training canary',
        hardware='Local RTX 3090',
        status=status,
        phase=phase,
        detail=detail,
        unit=UNO_BF16,
        run_directory=str(UNO_BF16_ROOT),
        prepared=plan_present,
        process_active=process_active,
        started=started_present,
        optimizer_step=step,
        optimizer_steps=expected_steps,
        pre_validation_agreement=(float(pre_agreement) if pre_available else None),
        post_validation_agreement=(float(post_agreement) if post_available else None),
        validation_metrics_available=validation_available,
        adapter_runtime_smoke_verified=adapter_runtime_verified,
        arc_score=None,
        speedup_claim=False,
        failure_status=(str(failure.get('status')) if failure_present and failure.get('status') else None),
        result_status=(str(result.get('status')) if result_present and result.get('status') else None),
    )


def _uno_adapter_smoke_job():  # noqa: PLR0912
    """Project the Uno adapter smoke from its queue, unit, and terminal receipts."""
    status_path = UNO_ADAPTER_ROOT / 'STATUS.json'
    plan_path = UNO_ADAPTER_ROOT / 'PLAN.json'
    status_present = status_path.is_file()
    plan_present = plan_path.is_file()
    queue_present = UNO_ADAPTER_QUEUE.is_file()
    status_receipt = _read(status_path) if status_present else {}
    queue_receipt = _read(UNO_ADAPTER_QUEUE) if queue_present else {}
    try:
        unit = _unit(UNO_ADAPTER)
    except (OSError, subprocess.SubprocessError):
        unit = {}
    process_active = _live_unit(unit)
    receipt_status = str(status_receipt.get('status') or '')
    terminal_statuses = {'complete', 'failed', 'error'}
    if receipt_status in terminal_statuses:
        status = receipt_status
    elif process_active and status_present and receipt_status == 'running':
        status = 'running'
    elif queue_present or process_active:
        status = 'queued'
    elif status_present:
        status = 'inactive_without_terminal_receipt'
    elif plan_present:
        status = 'prepared'
    else:
        status = 'not_prepared'

    stage = str(status_receipt.get('stage') or '')
    if status == 'queued':
        if process_active and not status_present:
            phase = 'Queued; waiting for completed training adapter'
        elif process_active and receipt_status == 'preflight':
            phase = 'Queued; adapter smoke preflight'
        else:
            phase = 'Queued; waiting for local GPU and completed adapter'
    elif status == 'running' and stage in {'ar', 'uno'}:
        phase = f'Adapter smoke · {stage} arm'
    elif status == 'running':
        phase = 'Adapter smoke running'
    elif status == 'complete':
        phase = 'Adapter smoke complete'
    elif status in {'failed', 'error'}:
        phase = 'Adapter smoke failed; preserved receipt'
    elif status == 'inactive_without_terminal_receipt':
        phase = 'Process ended without a terminal adapter receipt'
    elif status == 'prepared':
        phase = 'Prepared; awaiting queue receipt'
    else:
        phase = 'No adapter smoke queue or receipt found'

    exact_match = status_receipt.get('exact_match')
    detail = (
        'Two synthetic AR prompts · training adapter runtime check · '
        'no ARC score or speedup claim'
    )
    if isinstance(exact_match, list):
        detail = (
            f'{sum(value is True for value in exact_match)}/{len(exact_match)} synthetic output matches · '
            'training adapter runtime check · no ARC score or speedup claim'
        )
    training_result_path = UNO_BF16_ROOT / 'canary_result.json'
    training_result = _read(training_result_path) if training_result_path.is_file() else {}
    return dict(
        id='nvarc-uno-adapter-smoke',
        title='NVARC Qwen3-4B · Uno adapter runtime smoke',
        hardware='Local RTX 3090',
        status=status,
        phase=phase,
        detail=detail,
        unit=UNO_ADAPTER,
        run_directory=str(UNO_ADAPTER_ROOT),
        queue_receipt=str(UNO_ADAPTER_QUEUE),
        queue_receipt_present=queue_present,
        prepared=queue_present or plan_present,
        process_active=process_active,
        stage=(stage or None),
        training_result_status=(str(training_result.get('status')) if training_result.get('status') else None),
        adapter_engine_load_verified=(
            status_receipt.get('adapter_engine_load_verified')
            if isinstance(status_receipt.get('adapter_engine_load_verified'), bool)
            else None
        ),
        exact_match=(exact_match if isinstance(exact_match, list) else None),
        arc_score=None,
        speedup_claim=False,
        queue_status=(str(queue_receipt.get('status')) if queue_receipt.get('status') else None),
    )


def _uno_grid_benchmark_job():  # noqa: PLR0912
    """Project the synthetic AR/Uno grid benchmark from bound local receipts."""
    status_path = UNO_GRID_ROOT / 'STATUS.json'
    output_plan_path = UNO_GRID_ROOT / 'PLAN.json'
    comparison_path = UNO_GRID_ROOT / 'COMPARISON.json'
    prepared_plan_path = UNO_GRID_PREPARED / 'PLAN.json'
    queue_present = UNO_GRID_QUEUE.is_file()
    status_present = status_path.is_file()
    output_plan_present = output_plan_path.is_file()
    prepared_plan_present = prepared_plan_path.is_file()
    status_receipt = _read(status_path) if status_present else {}
    queue_receipt = _read(UNO_GRID_QUEUE) if queue_present else {}
    comparison = _read(comparison_path) if comparison_path.is_file() else {}
    try:
        unit = _unit(UNO_GRID)
    except (OSError, subprocess.SubprocessError):
        unit = {}
    process_active = _live_unit(unit)
    receipt_status = str(status_receipt.get('status') or '')
    comparison_complete = comparison.get('status') == 'complete'
    if comparison_complete:
        status = 'complete'
    elif receipt_status in {'failed', 'error'}:
        status = receipt_status
    elif receipt_status == 'complete':
        status = 'terminal_without_comparison'
    elif process_active and output_plan_present:
        status = 'running'
    elif process_active and (queue_present or status_present):
        status = 'queued'
    elif process_active:
        status = 'active_without_plan'
    elif queue_present:
        status = 'queued'
    elif status_present:
        status = 'inactive_without_terminal_receipt'
    elif prepared_plan_present:
        status = 'prepared'
    elif output_plan_present:
        status = 'prepared'
    else:
        status = 'not_prepared'

    cases = status_receipt.get('cases')
    cases = cases if isinstance(cases, list) else []
    try:
        cases_total = int(status_receipt.get('cases_total', len(cases) or 4))
    except (TypeError, ValueError):
        cases_total = len(cases) or 4
    cases_total = max(1, cases_total)
    try:
        cases_completed = int(status_receipt.get('cases_completed', 0))
    except (TypeError, ValueError):
        cases_completed = 0
    if not status_receipt.get('cases_completed'):
        cases_completed = sum(
            isinstance(case, dict) and case.get('status') == 'complete' for case in cases
        )
    cases_completed = max(0, min(cases_completed, cases_total))
    current_case = status_receipt.get('current_case')
    if not isinstance(current_case, str) or not re.fullmatch(r'(?:ar|uno)_c(?:1|15)', current_case):
        current_case = next(
            (
                case.get('name')
                for case in cases
                if isinstance(case, dict)
                and case.get('status') in {'running', 'waiting_for_gpu'}
                and isinstance(case.get('name'), str)
                and re.fullmatch(r'(?:ar|uno)_c(?:1|15)', case['name'])
            ),
            None,
        )
    progress = None
    if current_case:
        progress_path = UNO_GRID_ROOT / current_case / 'PROGRESS.json'
        if progress_path.is_file():
            candidate = _read(progress_path)
            if isinstance(candidate, dict):
                progress = {
                    key: candidate[key]
                    for key in ('status', 'completed_requests', 'total_requests', 'updated_unix')
                    if key in candidate
                }

    if status == 'queued':
        phase = 'Queued; waiting for local GPU and adapter admission'
    elif status == 'running':
        if current_case and progress:
            phase = (
                f'{current_case} · {progress.get("completed_requests", 0)}/'
                f'{progress.get("total_requests", 15)} synthetic prompts'
            )
        elif current_case:
            phase = f'{current_case} · {cases_completed}/{cases_total} cases complete'
        else:
            phase = f'Starting grid benchmark · {cases_completed}/{cases_total} cases complete'
    elif status == 'complete':
        phase = f'Comparison complete · {cases_completed}/{cases_total} cases complete'
    elif status in {'failed', 'error'}:
        phase = 'Grid benchmark failed; preserved status receipt'
    elif status == 'terminal_without_comparison':
        phase = 'Process ended without COMPARISON.json'
    elif status == 'inactive_without_terminal_receipt':
        phase = 'Process ended without a terminal grid receipt'
    elif status == 'active_without_plan':
        phase = 'Unit active without bound grid plan; status unbound'
    elif status == 'prepared':
        phase = 'Prepared; awaiting queue or explicit launch'
    else:
        phase = 'No grid benchmark plan or receipt found'

    detail = (
        f'15 synthetic prompts · {cases_completed}/{cases_total} cases completed · '
        'no ARC score or speedup claim'
    )
    if progress:
        detail = (
            f'{progress.get("completed_requests", 0)}/{progress.get("total_requests", 15)} '
            f'synthetic prompts in {current_case} · ' + detail
        )
    return dict(
        id='nvarc-uno-grid-benchmark',
        title='NVARC Qwen3-4B · Uno synthetic grid benchmark',
        hardware='Local RTX 3090',
        status=status,
        phase=phase,
        detail=detail,
        unit=UNO_GRID,
        run_directory=str(UNO_GRID_ROOT),
        prepared=queue_present or prepared_plan_present or output_plan_present,
        process_active=process_active,
        queue_receipt=str(UNO_GRID_QUEUE),
        queue_receipt_present=queue_present,
        queue_status=(str(queue_receipt.get('status')) if queue_receipt.get('status') else None),
        current_case=current_case,
        cases_completed=cases_completed,
        cases_total=cases_total,
        current_case_progress=progress,
        comparison_present=comparison_path.is_file(),
        comparison_status=(str(comparison.get('status')) if comparison.get('status') else None),
        comparison_count=(len(comparison.get('comparisons', [])) if isinstance(comparison.get('comparisons'), list) else 0),
        arc_score=None,
        speedup_claim=False,
    )



def _uno_grid_repeats_job():
    """Warm repeats require an actual live unit; prepared files are not a queue."""
    root = ARCHIVE / 'nvarc_uno_grid_benchmark_repeats_20260909'
    prepared = ARCHIVE / 'nvarc_uno_grid_benchmark_repeats_20260909_prepared'
    unit_name = 'arc-nvarc-uno-grid-benchmark-repeats-20260909.service'
    receipt = _read(root / 'STATUS.json')
    plan_present = (root / 'PLAN.json').is_file()
    comparison = _read(root / 'COMPARISON.json')
    try:
        active = _live_unit(_unit(unit_name))
    except (OSError, subprocess.SubprocessError):
        active = False
    if active:
        status = 'running' if plan_present else 'queued'
    elif receipt.get('status') == 'complete' and comparison.get('status') == 'complete':
        status = 'complete'
    elif receipt.get('status') in {'failed', 'error'}:
        status = 'failed'
    elif receipt:
        status = 'inactive_without_terminal_receipt'
    elif (prepared / 'PLAN.json').is_file():
        status = 'prepared'
    else:
        return None
    done, total = receipt.get('cases_completed', 0), receipt.get('cases_total', 8)
    current = receipt.get('current_case')
    phase = f'{current or status} · {done}/{total} engine cases complete'
    return dict(id='nvarc-uno-grid-repeats',
                title='NVARC Qwen3-4B · Uno warm timing repeats',
                hardware='Local RTX 3090', status=status, phase=phase,
                detail='Same 15 synthetic prompts · warm-up excluded · GPU and wall timing · no ARC score',
                unit=unit_name, run_directory=str(root), process_active=active,
                cases_completed=done, cases_total=total, current_case=current,
                finished_unix=receipt.get('finished_unix') if status == 'complete' else None,
                arc_score=None, speedup_claim=False)

def _uno_tiny_gate_job(revision='r2'):
    root = ARCHIVE / f'nvarc_uno_tiny_gpu_gate_20260909_{revision}'
    unit_name = f'arc-nvarc-uno-tiny-gpu-gate-20260909-{revision}.service'
    receipt = _read(root / 'STATUS.json')
    result = _read(root / 'RESULT.json')
    try:
        active = _live_unit(_unit(unit_name))
    except (OSError, subprocess.SubprocessError):
        active = False
    if active:
        status = 'running'
    elif result.get('status') in {'complete', 'failed'}:
        status = result['status']
    elif receipt:
        status = 'inactive_without_terminal_receipt'
    else:
        return None
    checks = {key: result.get(key) for key in
              ('teacher_pass', 'negative_control_pass', 'proposal_mask_pass', 'cuda_graph_pass')}
    phase = ('Checking teacher equivalence, proposal masking and CUDA graphs'
             if active else result.get('error') or
             ' · '.join(f'{key.replace("_pass", "")}: {value}' for key, value in checks.items()))
    return dict(id=f'nvarc-uno-tiny-gpu-gate-{revision}', title=f'Uno teacher + proposal · tiny GPU correctness test ({revision})',
                hardware='Local RTX 3090', status=status, phase=phase,
                detail='Synthetic model only · no ARC score or full 4B throughput claim',
                unit=unit_name, run_directory=str(root), process_active=active,
                finished_unix=result.get('finished_unix') if status in {'complete', 'failed'} else None,
                arc_score=None, checks=checks)


def _nvarc_teacher_export_job(shortipc=False):
    root = ARCHIVE / ('nvarc_uno_teacher_export_aa4ec2a5_20260909' + ('_shortipc' if shortipc else ''))
    unit_name = 'arc-nvarc-uno-teacher-export-aa4ec2a5-20260909' + ('-shortipc' if shortipc else '') + '.service'
    receipt = _read(root / 'STATUS.json')
    result = _read(root / 'RUN_RECEIPT.json')
    export = _read(root / 'adapter/EXPORT_RECEIPT.json')
    try:
        active = _live_unit(_unit(unit_name))
    except (OSError, subprocess.SubprocessError):
        active = False
    if active:
        status = 'running'
    elif result.get('status') == 'complete' and export.get('status') == 'complete':
        status = 'complete'
    elif receipt.get('status') == 'failed':
        status = 'failed'
    elif receipt.get('status') == 'prepared':
        status = 'prepared'
    elif receipt:
        status = 'inactive_without_terminal_receipt'
    else:
        return None
    steps = export.get('training', {}).get('global_step')
    phase = ('Loading/training the full 4B teacher; export before inference'
             if active else receipt.get('error') or
             (f'Export complete · {steps} optimizer steps' if status == 'complete'
              else 'Prepared; no GPU process started'))
    return dict(id='nvarc-teacher-export' + ('-shortipc' if shortipc else ''), title='NVARC 4B · train-only teacher adapter export' + (' · short IPC' if shortipc else ''),
                hardware='Local RTX 3090', status=status, phase=phase,
                detail='aa4ec2a5 support pairs only · BF16 · rank 64, RS-LoRA scale 8 · no ARC score',
                unit=unit_name, run_directory=str(root), process_active=active,
                finished_unix=receipt.get('finished_unix') if status in {'complete', 'failed'} else None,
                arc_score=None, optimizer_steps=steps)


def _nvarc_full4b_equivalence_job(retry=False):
    root = ARCHIVE / ('nvarc_uno_full4b_teacher_equivalence_aa4ec2a5_20260909' + ('_r2' if retry else ''))
    unit_name = 'arc-nvarc-uno-full4b-teacher-equivalence-20260909' + ('-r2' if retry else '') + '.service'
    receipt = _read(root / 'STATUS.json')
    if not receipt:
        return None
    try:
        active = _live_unit(_unit(unit_name))
    except (OSError, subprocess.SubprocessError):
        active = False
    terminal = receipt.get('status') in {'complete', 'failed', 'inconclusive'}
    status = 'running' if active else receipt.get('status') if terminal else 'prepared' if receipt.get('status') == 'prepared' else 'inactive_without_terminal_receipt'
    result = _read(root / 'RESULT.json') if terminal else {}
    records = result.get('records') or []
    detail = 'Support-only runtime correctness diagnostic · adapter precision checked separately · no ARC score or throughput result'
    phase = 'Comparing HF and Uno teacher outputs' if active else receipt.get('error') or str(status)
    if records and result.get('teacher_sequence_pass') is True:
        matched = sum(r.get('sequence_equal_to_cast') is True and r.get('sequence_equal_to_fp32') is True for r in records)
        detail = f'{matched}/{len(records)} full sequences match both HF references · one task, varied support context · no ARC score or throughput result'
        if result.get('base_prefill_pass') is False or result.get('teacher_prefill_cast_pass') is False:
            phase = 'Comparison finished; logit tolerance failed (not an inference crash)'
    return dict(id='nvarc-full4b-teacher-equivalence' + ('-r2' if retry else ''),
                title='NVARC 4B · trained teacher transfer to Uno' + (' · retry 2' if retry else ''),
                hardware='Local RTX 3090', status=status,
                phase=phase, detail=detail,
                unit=unit_name, run_directory=str(root), process_active=active,
                finished_unix=receipt.get('finished_unix') if terminal else None,
                arc_score=None)


def _nvarc_base_prefill_probe_job(proposal=False, graphs=False, batch=False, overlap=False):
    kind = 'teacher_proposal_overlap' if overlap else 'teacher_proposal_batch' if batch else 'teacher_proposal_graph' if graphs else 'teacher_proposal' if proposal else 'base_prefill'
    root = ARCHIVE / f'nvarc_uno_{kind}_probe_20260909'
    if not (root / 'ROOT_LAUNCH_RECEIPT.json').is_file():
        return None
    unit = 'arc-nvarc-uno-'+kind.replace('_', '-')+'-probe-20260909.service'
    active = _live_unit(_unit(unit))
    terminal = _read(root / 'RESULT.json') or _read(root / 'ERROR.json')
    status = 'running' if active else terminal.get('status', 'inactive_without_terminal_receipt')
    progress = _read(root / 'CURRENT.json') if batch else {}
    batch_phase = (f"Batch comparison {progress['case']}/{progress.get('cases', 6)} · proposal width {progress.get('width', '?')}" if progress.get('case') else 'Loading model and warming batched graph shapes')
    finished_phase = terminal.get('error') or status
    if status == 'complete' and overlap and terminal.get('speedups'):
        finished_phase = f"Complete · width 4 {terminal['speedups'].get('4', 0):.3f}× generation speed · proposal overlap enabled"
    elif status == 'complete' and batch and terminal.get('speedups'):
        finished_phase = f"Complete · width 4 {terminal['speedups'].get('4', 0):.3f}× generation speed · width 2 {terminal['speedups'].get('2', 0):.3f}×"
    elif status == 'complete' and proposal and terminal.get('pooled_generation_speedup'):
        finished_phase = f"Complete · {terminal['pooled_generation_speedup']:.3f}× generation speed · {len(terminal.get('records', []))} complete-output pairs"
    return dict(id='nvarc-'+kind+'-probe', title='NVARC 4B · overlap proposal computation with trained teacher' if overlap else 'NVARC 4B · diffusion proposals · six-way batching / widths 1, 2, 4' if batch else 'NVARC 4B · teacher + diffusion proposal · CUDA graphs' if graphs else 'NVARC 4B · teacher + diffusion proposal comparison' if proposal else 'NVARC 4B · attention and residual-rounding diagnostic',
                hardware='Local RTX 3090', status=status,
                phase=(batch_phase if batch else 'Comparing full outputs and warm generation time' if proposal else 'Comparing base prefill implementations') if active else finished_phase,
                detail='Six simultaneous variants · two repeats per width · graph hits recorded · no ARC / DFS / end-to-end claim' if batch else 'Six support-context/color variants · c1 CUDA graphs · all prefill shapes warmed · no ARC / DFS / end-to-end claim' if graphs else 'Six support-context/color variants · c1 eager · exact full-output test · no ARC / DFS / end-to-end claim' if proposal else 'HF SDPA / FA2 / eager versus original Uno / rounded residual · no ARC score or throughput claim',
                unit=unit, run_directory=str(root), process_active=active,
                finished_unix=terminal.get('finished_unix'), arc_score=None)


def _nvarc_real_dfs_job(incremental=False):
    root = ARCHIVE / ('nvarc_uno_dfs_incremental_aa4ec2a5_20260909_root_v5' if incremental else 'nvarc_uno_real_dfs_probe_aa4ec2a5_20260909_v3')
    if not (root / 'ROOT_LAUNCH_RECEIPT.json').is_file():
        return None
    unit = 'arc-nvarc-uno-incremental-dfs-probe-20260909-root-v5.service' if incremental else 'arc-nvarc-uno-real-dfs-probe-20260909-v3.service'
    active = _live_unit(_unit(unit))
    terminal = _read(root / 'RESULT.json') or _read(root / 'ERROR.json')
    status = 'running' if active else terminal.get('status', 'inactive_without_terminal_receipt')
    phase = 'Loading teacher and running incremental-cache threshold search' if incremental else 'Loading teacher and preparing probability-threshold search'
    if active and (root / 'WARMUP.json').is_file():
        phase = 'Searching admitted token branches; then checking width 1 / 4 controls'
        log = _command(['journalctl', '--user', '-u', unit, '-n', '20', '--no-pager', '-o', 'cat'])
        for line in reversed(log.splitlines()):
            try:
                progress = json.loads(line)
            except ValueError:
                continue
            if progress.get('stage') == 'dfs':
                phase = f"Threshold search · {progress['nodes']} prefixes · depth {progress['max_depth']} · {progress['elapsed']:.0f}s"
                break
    if not active:
        records = terminal.get('records', [])
        phase = terminal.get('error') or status
        if records:
            dfs = records[0]['dfs']
            phase = f"{status} · {dfs['nodes']} prefixes · {dfs['candidate_count']} EOS candidates · {dfs['seconds']:.1f}s search"
    elif (root / 'DFS_RESULT.json').is_file():
        dfs = _read(root / 'DFS_RESULT.json').get('dfs', {})
        phase = f"Search {dfs.get('status', 'unknown')} · {dfs.get('candidate_count', '?')} EOS candidates · checking width controls"
    return dict(id='nvarc-incremental-dfs-v5' if incremental else 'nvarc-real-dfs-v3', title='NVARC 4B · incremental-cache threshold search' if incremental else 'NVARC 4B · actual-model threshold search (corrected controls)',
                hardware='Local RTX 3090', status=status, phase=phase,
                detail='aa4ec2a5 supplied support pairs · first frozen prompt · candidate-set comparison to saved reference · no ARC score or diffusion speed claim' if incremental else 'aa4ec2a5 supplied support pairs · first frozen prompt · full-prefix correctness baseline · deadline means inconclusive · no ARC score or speed claim',
                unit=unit, run_directory=str(root), process_active=active,
                finished_unix=terminal.get('finished_unix'), arc_score=None)


def _nvarc_branch_isolation_job(boundary=False):
    suffix = 'boundary_' if boundary else ''
    root = ARCHIVE / f'nvarc_uno_real_branch_{suffix}isolation_20260909'
    if not (root / 'ROOT_LAUNCH_RECEIPT.json').is_file():
        return None
    unit = 'arc-nvarc-uno-real-branch-' + ('boundary-' if boundary else '') + 'isolation-20260909.service'
    active = _live_unit(_unit(unit))
    terminal = _read(root / 'RESULT.json') or _read(root / 'ERROR.json')
    status = 'running' if active else terminal.get('status', 'inactive_without_terminal_receipt')
    return dict(id='nvarc-real-branch-isolation' + ('-boundary' if boundary else ''), title='NVARC 4B · real-model sibling cache isolation' + (' · page boundary' if boundary else ''),
                hardware='Local RTX 3090', status=status, process_active=active, unit=unit,
                phase='Loading teacher and comparing interleaved branches' if active else terminal.get('error') or status,
                detail='Forced token prefixes · parent cache and repeated branch logits · no ARC score or speed claim',
                run_directory=str(root), finished_unix=terminal.get('finished_unix'), arc_score=None)


def _nvarc_speculative_frontier_job():
    root = ARCHIVE / 'nvarc_uno_speculative_dfs_aa4ec2a5_20260909_prepared_v2'
    if not (root / 'ROOT_LAUNCH_RECEIPT.json').is_file():
        return None
    unit = 'arc-nvarc-uno-speculative-frontier-20260909-v2.service'
    active = _live_unit(_unit(unit))
    terminal = _read(root / 'RESULT.json') or _read(root / 'ERROR.json')
    status = 'running' if active else terminal.get('status', 'inactive_without_terminal_receipt')
    return dict(id='nvarc-speculative-frontier-v2', title='NVARC 4B · width-four proposal / teacher verification',
                hardware='Local RTX 3090', status=status, process_active=active, unit=unit,
                phase='Checking learned proposal and teacher-approved branches' if active else terminal.get('error') or status,
                detail='One block integration test · full search pending · no ARC score or speed claim',
                run_directory=str(root), finished_unix=terminal.get('finished_unix'), arc_score=None)


def _nvarc_speculative_full_frontier_job():
    root = ARCHIVE / 'nvarc_uno_speculative_dfs_aa4ec2a5_20260909_prepared_v3_full'
    if not (root / 'ROOT_LAUNCH_RECEIPT.json').is_file():
        return None
    unit = 'arc-nvarc-uno-speculative-frontier-20260909-v3-full.service'
    active = _live_unit(_unit(unit))
    terminal = _read(root / 'RESULT.json') or _read(root / 'ERROR.json')
    status = 'running' if active else terminal.get('status', 'inactive_without_terminal_receipt')
    comparison = terminal.get('comparison', {})
    serial_seconds = terminal.get('serial_pass', {}).get('seconds')
    frontier_seconds = terminal.get('frontier_pass', {}).get('seconds')
    detail = 'Complete candidate-set and score comparison · one support-adapted task · no ARC accuracy claim'
    if serial_seconds is not None and frontier_seconds is not None:
        detail = f"Serial {serial_seconds:.1f}s · speculative {frontier_seconds:.1f}s · candidates {'match' if comparison.get('candidate_set_equal') else 'DIFFER'} · exact scores {'match' if comparison.get('scores_equal_exact') else 'differ'} · one-prompt diagnostic"
    return dict(id='nvarc-speculative-frontier-v3-full', title='NVARC 4B · full speculative search vs serial search',
                hardware='Local RTX 3090', status=status, process_active=active, unit=unit,
                phase='Running matched serial control, then full width-four frontier search' if active else terminal.get('error') or status,
                detail=detail,
                run_directory=str(root), finished_unix=terminal.get('finished_unix'), arc_score=None)


def _nvarc_speculative_reuse_frontier_job():
    root = ARCHIVE / 'nvarc_uno_speculative_dfs_aa4ec2a5_20260909_prepared_v4_reuse'
    if not (root / 'ROOT_LAUNCH_RECEIPT.json').is_file():
        return None
    unit = 'arc-nvarc-uno-speculative-frontier-20260909-v4-reuse.service'
    active = _live_unit(_unit(unit))
    terminal = _read(root / 'RESULT.json') or _read(root / 'ERROR.json')
    status = 'running' if active else terminal.get('status', 'inactive_without_terminal_receipt')
    comparison = terminal.get('comparison', {})
    serial_seconds = terminal.get('serial_pass', {}).get('seconds')
    frontier_seconds = terminal.get('frontier_pass', {}).get('seconds')
    detail = 'Complete candidate-set and score comparison · one support-adapted task · no ARC accuracy claim'
    if serial_seconds is not None and frontier_seconds is not None:
        detail = f"Serial {serial_seconds:.1f}s · speculative {frontier_seconds:.1f}s · candidates {'match' if comparison.get('candidate_set_equal') else 'DIFFER'} · exact scores {'match' if comparison.get('scores_equal_exact') else 'differ'} · one-prompt diagnostic"
    return dict(id='nvarc-speculative-frontier-v4-reuse', title='NVARC 4B · speculative search with verified-prefix reuse',
                hardware='Local RTX 3090', status=status, process_active=active, unit=unit,
                phase='Running matched serial control, then full width-four frontier search' if active else terminal.get('error') or status,
                detail=detail,
                run_directory=str(root), finished_unix=terminal.get('finished_unix'), arc_score=None)


def _proc_cmdline(pid):
    """Read one local process command line for an ownership/binding check."""
    try:
        value = (Path('/proc') / str(int(pid)) / 'cmdline').read_bytes()
    except (OSError, TypeError, ValueError):
        return ''
    return ' '.join(part.decode('utf-8', errors='replace') for part in value.split(b'\0') if part)


def _local9b_judge27_screen_job(
    *, root=None, unit_name=None, job_id='local9b-judge27-screen', variant_label=None,
):
    """Project the local 9B difficulty screen from immutable receipts only.

    This is a label-safe pilot: the 9B model judges whether the GH200 27B
    solver is likely to handle each development task.  Its confidence values
    are screening metadata and never become an ARC score or a routing claim.
    """
    root = Path(root or LOCAL9B_JUDGE27_ROOT)
    unit_name = str(unit_name or LOCAL9B_JUDGE27_UNIT)
    config_path = root / 'CONFIG.json'
    dispatch_path = root / 'PILOT_DISPATCH.json'
    run_status_path = root / 'RUN_STATUS.json'
    summary_path = root / 'SUMMARY.json'
    if not config_path.is_file() and not dispatch_path.is_file() and not run_status_path.is_file():
        return None

    config = _read(config_path) if config_path.is_file() else {}
    dispatch = _read(dispatch_path) if dispatch_path.is_file() else {}
    run_status = _read(run_status_path) if run_status_path.is_file() else {}
    summary = _read(summary_path) if summary_path.is_file() else {}
    try:
        config_sha = hashlib.sha256(config_path.read_bytes()).hexdigest() if config_path.is_file() else None
    except OSError:
        config_sha = None
    dispatch_hash_matches = bool(
        config_sha and dispatch.get('config_sha256') == config_sha
    )

    try:
        expected_tasks = int(config.get('task_count', run_status.get('task_count', 15)))
    except (TypeError, ValueError):
        expected_tasks = 15
    expected_tasks = max(0, expected_tasks)
    configured_ids = config.get('task_ids')
    configured_ids = set(configured_ids) if isinstance(configured_ids, list) else None
    receipts = []
    tasks_root = root / 'tasks'
    if tasks_root.is_dir():
        for receipt_path in sorted(tasks_root.glob('*/RECEIPT.json')):
            receipt = _read(receipt_path)
            task_id = receipt.get('task_id')
            if not isinstance(task_id, str) or task_id != receipt_path.parent.name:
                continue
            if configured_ids is not None and task_id not in configured_ids:
                continue
            receipts.append(receipt)
    complete_count = sum(receipt.get('status') == 'complete' for receipt in receipts)
    abstain_count = sum(receipt.get('status') == 'abstain' for receipt in receipts)
    receipt_count = len(receipts)
    pending_count = max(0, expected_tasks - receipt_count)

    dispatch_pid = dispatch.get('pid')
    try:
        dispatch_pid = int(dispatch_pid)
    except (TypeError, ValueError):
        dispatch_pid = None
    try:
        pilot_unit = _unit(str(dispatch.get('unit') or unit_name))
    except (OSError, subprocess.SubprocessError):
        pilot_unit = {}
    unit_pid = pilot_unit.get('MainPID')
    try:
        unit_pid = int(unit_pid)
    except (TypeError, ValueError):
        unit_pid = None
    command = _proc_cmdline(dispatch_pid) if dispatch_pid else ''
    config_text = str(config_path.resolve())
    runner_bound = bool(
        command and str(root.resolve()) in command
        and config_text in command
        and 'run_arc_shadow_screen_20260909.py' in command
    )
    client_pid_live = bool(
        dispatch_pid and pilot_unit.get('ActiveState') == 'active'
        and pilot_unit.get('SubState') in {'running', 'start', 'listening'}
        and unit_pid == dispatch_pid and runner_bound
    )
    client_dispatch_binding = bool(
        client_pid_live and dispatch_hash_matches
        and dispatch.get('runner_sha256') == config.get('runner_sha256')
        and dispatch.get('judge_model') == config.get('model')
        and dispatch.get('reference_model') == config.get('reference_model')
    )

    server_launch = _read(root / 'SERVER_LAUNCH.json')
    server_pid = server_launch.get('pid')
    try:
        server_pid = int(server_pid)
    except (TypeError, ValueError):
        server_pid = None
    try:
        server_unit = _unit(str(server_launch.get('unit') or LOCAL9B_JUDGE27_SERVER_UNIT))
    except (OSError, subprocess.SubprocessError):
        server_unit = {}
    server_active = _live_unit(server_unit)

    run_state = str(run_status.get('status') or '').lower()
    summary_state = str(summary.get('status') or '').lower()
    intervention = _read(root / 'INTERVENTION.json')
    if intervention.get('status') == 'infrastructure_failure':
        status = 'failed'
    elif run_state in {'failed', 'error'} or summary_state in {'failed', 'error'}:
        status = 'failed'
    elif summary_state == 'complete' and receipt_count >= expected_tasks:
        status = 'complete'
    elif run_state == 'complete' and receipt_count >= expected_tasks:
        status = 'complete'
    elif client_dispatch_binding:
        status = 'running'
    elif run_state == 'running' and dispatch:
        status = 'inactive_without_terminal_receipt'
    elif dispatch:
        status = 'queued' if server_active else 'inactive_without_terminal_receipt'
    elif config_path.is_file():
        status = 'prepared'
    else:
        status = 'not_prepared'

    progress = f'{receipt_count}/{expected_tasks} task receipts'
    counts = f'{complete_count} complete · {abstain_count} abstain · {pending_count} pending'
    if status == 'running':
        phase = f'Running local 9B difficulty screen' + (f' · {variant_label}' if variant_label else '') + f' · {progress} ({counts})'
    elif status == 'complete':
        phase = f'Difficulty screen complete' + (f' · {variant_label}' if variant_label else '') + f' · {progress} ({counts})'
    elif status == 'queued':
        phase = f'Queued local 9B difficulty screen · {progress} ({counts})'
    elif status == 'prepared':
        phase = 'Prepared; awaiting explicit pilot dispatch'
    elif status == 'inactive_without_terminal_receipt':
        phase = f'Pilot process is not live · {progress} ({counts})'
    elif status == 'failed':
        phase = f'Difficulty screen failed · {progress} ({counts})'
    else:
        phase = status.replace('_', ' ')

    judge_model = str(config.get('model') or dispatch.get('judge_model') or 'qwen35-9b-local-triage')
    reference_model = str(config.get('reference_model') or dispatch.get('reference_model') or 'qwen38-nvfp4')
    detail = (
        f'Local RTX 3090 {judge_model} judges {reference_model} on GH200 · '
        f'c{config.get("concurrency", "?")} judge / c{config.get("concurrency_reference", "?")} solver reference · '
        f'{complete_count} completed, {abstain_count} abstain · confidence estimates only; '
        'no official ARC score or routing claim'
    )
    reasoning_budget = config.get('reasoning_budget_tokens')
    if type(reasoning_budget) is int and reasoning_budget > 0:
        detail += f' · reasoning cap {reasoning_budget} tokens'
    if not client_dispatch_binding and status == 'running':
        detail += ' · live client/dispatch binding not verified'
    return dict(
        id=job_id,
        title=('Qwen3.5-9B local judge · Qwen3.8-27B development15 screen'
               + (f' · {variant_label}' if variant_label else '')),
        hardware='Local RTX 3090',
        status=status,
        phase=phase,
        detail=detail,
        unit=str(dispatch.get('unit') or unit_name),
        run_directory=str(root),
        artifact_root=str(root),
        config_path=str(config_path),
        config_sha256=config_sha,
        model=judge_model,
        judge_model=judge_model,
        reference_model=reference_model,
        reference_hardware=config.get('reference_hardware') or 'GH200',
        judge_role=config.get('judge_role') or 'local_9b_judge_for_27b_solver_screen',
        task_count=expected_tasks,
        receipt_count=receipt_count,
        completed_tasks=complete_count,
        complete_count=complete_count,
        abstain_count=abstain_count,
        pending_count=pending_count,
        client_pid=dispatch_pid,
        client_pid_live=client_pid_live,
        client_dispatch_binding=client_dispatch_binding,
        server_pid=server_pid,
        server_process_active=server_active,
        confidence_estimates_available=any(receipt.get('estimate') for receipt in receipts),
        confidence_is_score=False,
        official_score_available=False,
        predicted_score=None,
        arc_score=None,
        speedup_claim=False,
        finished_unix=(summary.get('finished_unix') if status == 'complete' else None),
    )


def local_research_snapshot():
    global _cache, _cached_at
    with _lock:
        if _cache is not None and time.monotonic() - _cached_at < 10:
            return _cache
        observed = datetime.now(timezone.utc).isoformat()
        jobs = []
        for pilot_spec in (
            {},
            {
                'root': LOCAL9B_JUDGE27_REASONING_ROOT,
                'unit_name': LOCAL9B_JUDGE27_REASONING_UNIT,
                'job_id': 'local9b-judge27-reasoning1024-screen',
                'variant_label': 'reasoning cap 1024',
            },
            {
                'root': ARCHIVE / 'opencode_local9b_judge27_screen_development15_20260909_direct',
                'unit_name': 'arc-local9b-judge27-direct-pilot-20260909.service',
                'job_id': 'local9b-judge27-direct-screen',
                'variant_label': 'direct response',
            },
            {
                'root': ARCHIVE / 'opencode_local9b_judge27_screen_development15_20260909_direct_retry1',
                'unit_name': 'arc-local9b-judge27-direct-retry1-pilot-20260909.service',
                'job_id': 'local9b-judge27-direct-retry1-screen',
                'variant_label': 'direct response · corrected launch',
            },
        ):
            pilot = _local9b_judge27_screen_job(**pilot_spec)
            if pilot is not None:
                jobs.append(pilot)
        try:
            unit = _unit(PROFILE)
            terminal = _read(ROOT / 'eval_out/uno_nvarc_qwen3_4b_step93000_20260908/profile3/NVARC_STAGE_PROFILE_CONTROLLER.json')
            active = unit.get('ActiveState') == 'active'
            log = _command(['journalctl', '--user', '-u', PROFILE, '-n', '120', '--no-pager', '-o', 'cat'])
            completed = sorted(set(re.findall(r'finished group \[([a-f0-9]{8})\]', log)))
            lines = [line for line in log.splitlines() if any(text in line for text in ('training group [', 'decoding batch ', 'finished group [', 'inference group ['))]
            phase = lines[-1].split(': [', 1)[0] if lines else 'Starting / status unavailable'
            status = 'running' if active else str(terminal.get('status') or 'inactive')
            if not active and terminal.get('status') == 'failed':
                phase = 'Process ended; completion audit failed' if terminal.get('profile_exit_code') == 0 else 'Run failed'
            profile_summary = _read(ARCHIVE / 'uno_nvarc_qwen3_4b_stage_profile3_20260908/summary.json')
            coverage = (f" · {len(profile_summary.get('decoded_result_keys', []))}/{len(profile_summary.get('expected_result_keys', []))} queries have decoded candidates"
                        if profile_summary else '')
            jobs.append(dict(id='nvarc-profile3', title='NVARC Qwen3-4B · 3-item timing profile',
                             hardware='Local RTX 3090', status=status, phase=phase,
                             detail=f'{len(completed)}/3 task groups processed{coverage} · no official score (timing-only run)',
                             completed_tasks=len(completed), expected_tasks=3, unit=PROFILE))
            uno_unit = _unit(UNO)
            uno_root = ARCHIVE / 'uno_feasibility_20260908'
            download = _read(uno_root / 'MODEL_DOWNLOAD_COMPLETE.json')
            states = list((uno_root / 'ar_control/queue_runs').glob('*/STATUS.json'))
            latest = max(states, key=lambda p: p.stat().st_mtime) if states else None
            receipt = _read(latest) if latest else {}
            controller_active = uno_unit.get('ActiveState') == 'active'
            if controller_active and latest and not latest.parent.name.endswith('_' + str(uno_unit.get('MainPID'))):
                receipt = {}  # A fresh retry must not inherit the older terminal state.
            stage_name = None
            if controller_active and receipt and latest:
                for name in ('ar_initial', 'uno_initial', 'ar_benchmark', 'uno_benchmark'):
                    if _read(latest.parent / name / 'STATUS.json').get('status') == 'running':
                        stage_name = name
                        break
            phase = stage_name or str(receipt.get('status') or ('validating weights / waiting for local GPU' if download else 'waiting for model download'))
            running_stage = stage_name is not None or receipt.get('status') == 'running'
            status = ('running' if running_stage else 'queued') if controller_active else str(receipt.get('status') or 'inactive')
            if status == 'gating_failed':
                phase = 'Finished; output equality check failed; longer benchmark not started'
            jobs.append(dict(id='uno-benchmark', title='Uno Qwen3-8B · FP32 numerical diagnostic',
                             hardware='Local RTX 3090', status=status, phase=phase,
                             detail=('Model download complete · ' if download else '') + 'Two 128-token arms · trace first 64 output positions · FP32 logits · diagnostic only; no throughput or ARC score', unit=UNO, run_directory=str(latest.parent) if latest else None))
            canary_unit_name = 'arc-nvarc-uno-ar-canary-20260909.service'
            canary_root = ARCHIVE / 'nvarc_uno_ar_canary_20260909_retry2'
            canary = _read(canary_root / 'STATUS.json')
            if canary:
                canary_unit = _unit(canary_unit_name)
                canary_active = canary_unit.get('ActiveState') == 'active'
                canary_status = str(canary.get('status', 'unknown'))
                if canary_active and canary_status == 'preflight':
                    canary_status = 'running'
                if not canary_active and canary_status in ('preflight', 'running'):
                    canary_status = 'inactive_without_terminal_receipt'
                canary_detail = 'Two synthetic grid prompts · greedy AR · no diffusion adapter or ARC score'
                if canary_status == 'complete' and isinstance(canary.get('exact_match'), list):
                    matches = canary['exact_match']
                    canary_detail = (f'{sum(value is True for value in matches)}/{len(matches)} exact token matches'
                                     ' · synthetic AR compatibility only · no diffusion speedup or ARC score')
                jobs.append(dict(id='nvarc-uno-ar-canary',
                    title='NVARC Qwen3-4B · HF / Uno-engine AR compatibility',
                    hardware='Local RTX 3090', status=canary_status,
                    phase=str(canary.get('stage') or canary.get('status') or canary_status),
                    detail=canary_detail,
                    unit=canary_unit_name, run_directory=str(canary_root)))
            jobs.append(_uno_bf16_canary_job())
            jobs.append(_uno_adapter_smoke_job())
            jobs.append(_uno_grid_benchmark_job())
            repeats = _uno_grid_repeats_job()
            if repeats is not None:
                jobs.append(repeats)
            for revision in ('r2', 'r3'):
                tiny_gate = _uno_tiny_gate_job(revision)
                if tiny_gate is not None:
                    jobs.append(tiny_gate)
            for shortipc in (False, True):
                teacher_export = _nvarc_teacher_export_job(shortipc)
                if teacher_export is not None:
                    jobs.append(teacher_export)
            for retry in (False, True):
                equivalence = _nvarc_full4b_equivalence_job(retry)
                if equivalence is not None:
                    jobs.append(equivalence)
            for proposal, graphs, batch, overlap in ((False, False, False, False), (True, False, False, False), (True, True, False, False), (True, True, True, False), (True, True, True, True)):
                probe = _nvarc_base_prefill_probe_job(proposal, graphs, batch, overlap)
                if probe is not None:
                    jobs.append(probe)
            dfs = _nvarc_real_dfs_job()
            if dfs is not None:
                jobs.append(dfs)
            incremental = _nvarc_real_dfs_job(True)
            if incremental is not None:
                jobs.append(incremental)
            for boundary in (False, True):
                isolation = _nvarc_branch_isolation_job(boundary)
                if isolation is not None:
                    jobs.append(isolation)
            frontier = _nvarc_speculative_frontier_job()
            if frontier is not None:
                jobs.append(frontier)
            full_frontier = _nvarc_speculative_full_frontier_job()
            if full_frontier is not None:
                jobs.append(full_frontier)
            reuse_frontier = _nvarc_speculative_reuse_frontier_job()
            if reuse_frontier is not None:
                jobs.append(reuse_frontier)
            jobs.sort(key=lambda job: 0 if job.get('status') in {'running', 'starting', 'queued'} else 1)
            result = dict(generated_utc=observed, jobs=jobs, status='ok')
        except (OSError, subprocess.SubprocessError) as exc:
            result = dict(generated_utc=observed, jobs=jobs, status='unavailable', error=str(exc))
        _cache, _cached_at = result, time.monotonic()
        return result


def recovery_early_snapshot(stage):
    """Read explicit sidecar predictions/scores; never execute or score here."""
    if stage not in {'coder27', 'coder9'}:
        raise ValueError('unknown recovery stage')
    stage_root = ARCHIVE / 'opencode_recovery_live_candidate_capture_20260909' / stage
    root = stage_root / 'executions' / 'driver_start_v3'
    latest = _read(root / 'LATEST.json')
    if not latest:
        return {'available': False}
    receipt = latest.get('prediction_receipt') or {}
    curve = _read(root / 'HOST_SCORE_CURVE.json')
    scored = [r for r in curve.get('curve', []) if isinstance(r, dict)]
    matched = next((r for r in scored if r.get('snapshot_id') == receipt.get('snapshot_id')), None)
    return {
        'available': True, 'stage': stage, 'execution_id': latest.get('execution_id'),
        'snapshot_id': receipt.get('snapshot_id'),
        'execution_valid': latest.get('execution_valid') is True,
        'infrastructure_failures': latest.get('infrastructure_failures'),
        'available_queries': receipt.get('available_queries'),
        'expected_queries': receipt.get('expected_queries'),
        'expected_tasks': latest.get('full_panel_tasks'),
        'coder_seconds': receipt.get('startup_inclusive_seconds'),
        'teacher_seconds': latest.get('teacher_seconds_charged_separately'),
        'teacher_plus_coder_seconds': latest.get('teacher_plus_coder_seconds'),
        'observed_unix': latest.get('finished_unix'),
        'capture_status': _read(stage_root / 'WATCH_STATUS.json').get('state'),
        'score_status': 'scored' if matched else 'pending',
        'top1_points': matched.get('top1_points') if matched else None,
        'top2_points': matched.get('top2_points') if matched else None,
        'curve': sorted(scored, key=lambda r: r.get('startup_inclusive_seconds', 0)),
        'score_errors': curve.get('errors', []),
        'selection_uses_query_labels': False,
        'scope': 'separate immutable candidate predictions; canonical task results unchanged',
    }


def recovery_coder_snapshot():
    """Serve only this registered host projection; never read labels here."""
    root = ARCHIVE / 'opencode_rlm_pseudocode_recovery_coders_random15_20260909'
    snapshot = _read(root / 'LIVE_STATUS.json')
    if snapshot:
        snapshot['early_predictions'] = {stage: recovery_early_snapshot(stage)
                                         for stage in ('coder27', 'coder9')}
        return snapshot
    dispatch = _read(root / 'DISPATCH_RECEIPT.json')
    queue = _read(root / 'queue_status.json')
    observed = queue.get('observed_unix')
    return dict(run_id=root.name, status='queued' if dispatch else 'prepared',
                generated_utc=datetime.fromtimestamp(observed, timezone.utc).isoformat() if observed else None,
                eligible_tasks=14, expected_tasks=15, stages=[],
                warning='Awaiting host observer projection; last dispatch observation only.',
                controller_pid=dispatch.get('controller_pid'))


def _native_compaction_capture_root(role):
    return _host_candidate_capture_root(
        role, capture_dir=NATIVE_COMPACTION_CAPTURE_DIR,
        arms=NATIVE_COMPACTION_ARMS, label='native-compaction',
    )


def _host_candidate_capture_root(role, *, capture_dir, arms, label):
    if role not in arms:
        raise ValueError(f'unknown {label} capture arm')
    return ARCHIVE / capture_dir / role / 'capture'


def _native_compaction_early_base(role):
    return _host_candidate_early_base(
        role, arms=NATIVE_COMPACTION_ARMS,
        scope='separate immutable native-compaction candidate predictions; canonical task results unchanged',
    )


def _host_candidate_early_base(role, *, arms, scope):
    return {
        'available': False,
        'stage': 'text',
        'arm': role,
        'pair_role': role,
        'run_id': arms[role],
        'execution_id': 'v1',
        'capture_status': 'not_prepared',
        'capture_status_detail': 'Host candidate capture is not prepared.',
        'capture_error': None,
        'scan_count': 0,
        'prediction_available': False,
        'score_status': 'unavailable',
        'snapshot_id': None,
        'top1_points': None,
        'top2_points': None,
        'official_top1_points': None,
        'official_top2_points': None,
        'available_queries': 0,
        'expected_queries': None,
        'expected_tasks': 15,
        'coder_seconds': None,
        'teacher_seconds': 0,
        'teacher_plus_coder_seconds': None,
        'observed_unix': None,
        'curve': [],
        'score_errors': [],
        'selection_uses_query_labels': False,
        'scope': scope,
    }


def _host_candidate_early_snapshot(role, *, capture_dir, arms, label, scope):
    """Project one fixed host candidate sidecar without scoring generation.

    The arm/config/execution paths are fixed here so a dashboard request cannot
    redirect observation to an arbitrary run.  Scores are accepted only when
    the host score curve contains the exact immutable snapshot ID currently
    published by ``LATEST.json``; an older score is always shown as pending.
    """
    result = _host_candidate_early_base(role, arms=arms, scope=scope)
    capture_root = _host_candidate_capture_root(
        role, capture_dir=capture_dir, arms=arms, label=label,
    )
    config_path = capture_root.parent / 'CONFIG.json'
    execution_id = 'v1'
    # Only this explicitly registered treatment has a pre-inference v2
    # transition. Never accept arbitrary paths or silently read v1 scores.
    v2_path = capture_root.parent / 'CONFIG.executionv2.json'
    if capture_dir == EARLY_HYPOTHESIS_CAPTURE_DIR and role == 'treatment' and v2_path.is_file():
        launch = _read(capture_root.parent / 'WATCH_LAUNCH.json')
        argv = launch.get('argv', [])
        try:
            launch_bound = (isinstance(argv, list) and len(argv) >= 2
                            and argv[-2:] == ['--config', str(v2_path)]
                            and launch.get('config_sha256') == hashlib.sha256(v2_path.read_bytes()).hexdigest())
        except OSError:
            launch_bound = False
        if not launch_bound:
            result.update(capture_status='invalid_config',
                          capture_status_detail='Version 2 capture awaits its matching launch receipt.')
            return result
        config_path, execution_id = v2_path, 'v2'
    result['execution_id'] = execution_id
    config = _read(config_path)
    expected_run_id = result['run_id']
    if not isinstance(config, dict) or not config:
        result['capture_status_detail'] = 'Waiting for the fixed sidecar CONFIG.json.'
        return result
    if (config.get('run_id') != expected_run_id
            or config.get('stage') != 'text'
            or config.get('execution_id', 'v1') != execution_id
            or config.get('output_root') not in (None, str(capture_root))):
        result['capture_status'] = 'invalid_config'
        result['capture_status_detail'] = 'Fixed sidecar config identity does not match this arm.'
        return result

    status = _read(capture_root / 'STATUS.json')
    if execution_id == 'v2' and (status.get('execution_id') != execution_id or status.get('run_id') != expected_run_id):
        result.update(capture_status='awaiting_capture_status',
                      capture_status_detail='Waiting for version 2 status; prior capture is not reused.')
        return result
    latest_root = capture_root / 'executions' / execution_id
    latest = _read(latest_root / 'LATEST.json')
    result['available'] = True
    result['capture_status'] = str(status.get('state') or 'prepared')
    result['capture_error'] = status.get('error')
    result['scan_count'] = status.get('scan_count', 0)
    result['started_unix'] = status.get('started_unix')
    result['terminal_unix'] = status.get('terminal_unix')
    result['generated_unix'] = status.get('generated_unix')
    if result['capture_status'] == 'waiting_for_started':
        result['capture_status_detail'] = 'Waiting for the arm STARTED marker.'
    elif result['capture_status'] == 'capture_error' and not result['scan_count']:
        result['capture_status_detail'] = (
            'Read-only source scan has not observed remote scratch/records yet; '
            'the model run may still be warming and capture will retry.'
        )
    elif result['capture_status'] == 'capture_error':
        result['capture_status_detail'] = 'Read-only source scan failed; capture will retry.'
    elif result['capture_status'] == 'running':
        result['capture_status_detail'] = 'Host candidate capture is polling the arm.'
    elif result['capture_status'] == 'complete':
        result['capture_status_detail'] = 'Host candidate capture reached the explicit terminal marker.'
    else:
        result['capture_status_detail'] = 'Host candidate capture is waiting for runtime evidence.'

    plan_path = config.get('plan_path')
    plan = _read(Path(plan_path)) if isinstance(plan_path, str) else {}
    if isinstance(plan, dict) and isinstance(plan.get('query_count'), int):
        result['expected_queries'] = plan['query_count']
    receipt = latest.get('prediction_receipt') if isinstance(latest, dict) else None
    if not isinstance(receipt, dict):
        result['prediction_status'] = 'pending'
        result['score_status'] = 'unavailable'
        return result
    result['prediction_available'] = True
    result['prediction_status'] = 'available'
    result['snapshot_id'] = receipt.get('snapshot_id')
    result['available_queries'] = receipt.get('available_queries', 0)
    result['expected_queries'] = receipt.get('expected_queries', result['expected_queries'])
    result['coder_seconds'] = receipt.get('startup_inclusive_seconds')
    result['teacher_plus_coder_seconds'] = result['coder_seconds']
    result['observed_unix'] = receipt.get('submission_durable_unix') or latest.get('observed_unix')

    curve_doc = _read(latest_root / 'HOST_SCORE_CURVE.json')
    curve = curve_doc.get('curve') if isinstance(curve_doc, dict) else []
    if not isinstance(curve, list):
        curve = []
    result['curve'] = [row for row in curve if isinstance(row, dict)]
    result['score_errors'] = (curve_doc.get('errors', [])
                              if isinstance(curve_doc, dict) and isinstance(curve_doc.get('errors', []), list)
                              else [])
    matching = next((row for row in result['curve']
                     if row.get('snapshot_id') == result['snapshot_id']
                     and row.get('denominator_tasks', 15) == 15), None)
    if matching is None:
        result['score_status'] = 'pending'
    else:
        result['score_status'] = 'scored'
        result['top1_points'] = matching.get('top1_points')
        result['top2_points'] = matching.get('top2_points')
        result['official_top1_points'] = matching.get('official_top1_points', matching.get('top1_points'))
        result['official_top2_points'] = matching.get('official_top2_points', matching.get('top2_points'))
    return result


def native_compaction_early_snapshot(role):
    """Project the native-compaction pair's host candidate sidecar."""
    return _host_candidate_early_snapshot(
        role,
        capture_dir=NATIVE_COMPACTION_CAPTURE_DIR,
        arms=NATIVE_COMPACTION_ARMS,
        label='native-compaction',
        scope='separate immutable native-compaction candidate predictions; canonical task results unchanged',
    )


def early_hypothesis_early_snapshot(role):
    """Project the early-hypothesis pair's host candidate sidecar.

    This uses the same fixed-config, immutable snapshot/score binding as the
    native-compaction sidecar.  It never promotes a stale score for a newer
    prediction checkpoint and never reads generation labels or query grids.
    """
    return _host_candidate_early_snapshot(
        role,
        capture_dir=EARLY_HYPOTHESIS_CAPTURE_DIR,
        arms=EARLY_HYPOTHESIS_ARMS,
        label='early-hypothesis',
        scope='separate immutable early-hypothesis candidate predictions; canonical task results unchanged',
    )
