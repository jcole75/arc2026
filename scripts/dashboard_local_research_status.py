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
# Training-only local 9B coder pilot.  The controller owns the llama.cpp
# server as a child, so lifecycle evidence is intentionally bound to the one
# controller unit rather than inventing a second server unit.
LOCAL9B_EARLY_ANALYSIS_CODER3_ROOT = ARCHIVE / 'opencode_local9b_early_analysis_coder3_20260909'
LOCAL9B_EARLY_ANALYSIS_CODER3_UNIT = 'arc-local9b-early-analysis-coder3-20260909.service'
# This is a provider-side observation, rather than a local worker.  Keep the
# receipt path explicit so the dashboard cannot infer Kaggle state from an
# untrusted notebook artifact or from a stale worker marker.
KAGGLE_L4_DIAGNOSTIC_ROOT = ARCHIVE / 'opencode_kaggle_l4_diagnostic_20260909_proot_v5_prepared'
KAGGLE_L4_DIAGNOSTIC_DISPATCH = KAGGLE_L4_DIAGNOSTIC_ROOT / 'ROOT_KAGGLE_DISPATCH.json'
KAGGLE_PROVIDER_STALE_SECONDS = 15 * 60
KAGGLE_FIRST_CANDIDATE_ROOT = ROOT / 'eval_out/opencode_kaggle_first_candidate_thinking_repair_feasibility_v3_20260910'
KAGGLE_FIRST_CANDIDATE_STATUS = KAGGLE_FIRST_CANDIDATE_ROOT / 'KAGGLE_STATUS.json'
KAGGLE_FIRST_CANDIDATE_PUSH = KAGGLE_FIRST_CANDIDATE_ROOT / 'PUSH_RECEIPT.json'
KAGGLE_FIRST_CANDIDATE_STALE_SECONDS = 15 * 60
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


def _local9b_early_analysis_coder3_job():
    """Project the controller-owned, training-only local 9B coder pilot.

    The pilot has five model-generation cases (three ``train_only`` and two
    ``train_plus_early_notes``) plus one explicit notes-unavailable abstention.
    Query labels and query grids are absent by construction, so training
    checks are never promoted to an ARC score.
    """
    root = Path(LOCAL9B_EARLY_ANALYSIS_CODER3_ROOT)
    inputs_path = root / 'INPUTS.json'
    server_plan_path = root / 'SERVER_PLAN.json'
    if not inputs_path.is_file() and not server_plan_path.is_file():
        return None

    inputs = _read(inputs_path) if inputs_path.is_file() else {}
    server_plan = _read(server_plan_path) if server_plan_path.is_file() else {}
    started_path = root / 'STARTED.json'
    ready_path = root / 'READY.json'
    dispatch_path = root / 'PILOT_DISPATCH.json'
    run_started_path = root / 'RUN_STARTED.json'
    summary_path = root / 'SUMMARY.json'
    terminal_path = root / 'TERMINAL.json'
    controller_error_path = root / 'CONTROLLER_ERROR.json'
    started = _read(started_path) if started_path.is_file() else {}
    ready = _read(ready_path) if ready_path.is_file() else {}
    dispatch = _read(dispatch_path) if dispatch_path.is_file() else {}
    run_started = _read(run_started_path) if run_started_path.is_file() else {}
    summary = _read(summary_path) if summary_path.is_file() else {}
    terminal = _read(terminal_path) if terminal_path.is_file() else {}
    controller_error = _read(controller_error_path) if controller_error_path.is_file() else {}

    try:
        unit = _unit(LOCAL9B_EARLY_ANALYSIS_CODER3_UNIT)
    except (OSError, subprocess.SubprocessError):
        unit = {}
    controller_active = _live_unit(unit)
    controller_pid = started.get('controller_pid')
    try:
        controller_pid = int(controller_pid)
    except (TypeError, ValueError):
        controller_pid = None
    try:
        unit_pid = int(unit.get('MainPID', '0'))
    except (TypeError, ValueError):
        unit_pid = None
    controller_binding = bool(
        controller_active
        and started_path.is_file()
        and (controller_pid is None or unit_pid == controller_pid)
    )

    client_pid = dispatch.get('pid')
    try:
        client_pid = int(client_pid)
    except (TypeError, ValueError):
        client_pid = None
    client_command = _proc_cmdline(client_pid) if client_pid else ''
    # _proc_cmdline already reads /proc and returns empty when the PID is gone;
    # using its result keeps this adapter testable without weakening ownership
    # to a PID-only marker.
    client_live = bool(client_pid and client_command)
    client_binding = bool(
        client_live
        and str(root.resolve()) in client_command
        and str((root / 'run_pilot.py').resolve()) in client_command
        and '--run' in client_command
    )

    # A Bubblewrap network-namespace failure can happen after generation has
    # produced a perfectly valid source file.  The original case receipt
    # therefore cannot be treated as a semantic model verdict when its
    # training checker failed.  A host-side recheck is accepted only when its
    # four immutable inputs (source, receipt, training inputs, and compiled
    # checker) agree with this frozen run.
    training_inputs_sha256 = _local9b_file_sha256(inputs_path)
    compiled_checker_sha256 = _local9b_frozen_compiled_checker_sha256(root)

    cases = []
    cases_root = root / 'cases'
    if cases_root.is_dir():
        for receipt_path in sorted(cases_root.glob('*/RECEIPT.json')):
            receipt = _read(receipt_path)
            if not isinstance(receipt, dict):
                continue
            case_id = receipt.get('case_id')
            if not isinstance(case_id, str) or case_id != receipt_path.parent.name:
                continue
            usage = receipt.get('usage') if isinstance(receipt.get('usage'), dict) else {}
            training = _local9b_training_case_view(
                receipt_path=receipt_path,
                receipt=receipt,
                training_inputs_sha256=training_inputs_sha256,
                compiled_checker_sha256=compiled_checker_sha256,
            )
            cases.append({
                'case_id': case_id,
                'task_id': receipt.get('task_id'),
                'arm': receipt.get('arm'),
                'status': receipt.get('status') or 'unknown',
                'elapsed_seconds': receipt.get('elapsed_seconds'),
                'finished_unix': receipt.get('finished_unix'),
                'request_made': receipt.get('request_made', receipt.get('arm') != 'train_plus_early_notes' or not receipt.get('abstain')),
                'abstain': receipt.get('abstain') is True,
                'usage': usage,
                'tokens': _local9b_usage_tokens(usage),
                'training_only': receipt.get('training_only') is True,
                'accuracy_status': receipt.get('accuracy_status'),
                'training_check_status': training['training_check_status'],
                'training_exact': training['training_exact'],
                'training_semantic_status': training['training_semantic_status'],
                'training_mean_cell_score': training['training_mean_cell_score'],
                'training_execution_error': training['training_execution_error'],
                'training_recheck_status': training['training_recheck_status'],
                'training_recheck_valid': training['training_recheck_valid'],
                'training_recheck_reason': training['training_recheck_reason'],
                'training_recheck_path': training['training_recheck_path'],
                'receipt_path': str(receipt_path),
            })

    task_inputs = inputs.get('tasks') if isinstance(inputs.get('tasks'), list) else []
    task_count = len(task_inputs)
    if not task_count:
        try:
            task_count = int(summary.get('task_count') or run_started.get('task_count') or 3)
        except (TypeError, ValueError):
            task_count = 3
    notes_available = sum(
        isinstance(task, dict) and bool(str(task.get('early_notes') or '').strip())
        for task in task_inputs
    )
    if not task_inputs:
        try:
            notes_available = int(summary.get('paired_comparison_task_ids') and len(summary.get('paired_comparison_task_ids')) or 2)
        except (TypeError, ValueError):
            notes_available = 2
    expected_generation_cases = notes_available + task_count
    try:
        expected_generation_cases = int(
            (server_plan.get('request_count_expected') if isinstance(server_plan, dict) else None)
            or (summary.get('request_count') if isinstance(summary, dict) else None)
            or expected_generation_cases
        )
    except (TypeError, ValueError):
        expected_generation_cases = expected_generation_cases or 5
    expected_generation_cases = max(1, expected_generation_cases)

    generated_cases = [case for case in cases if not case.get('abstain') and case.get('request_made', True)]
    completed_generation_cases = sum(
        str(case.get('status') or '').lower() not in {'running', 'queued', 'pending'}
        for case in generated_cases
    )
    pending_generation_cases = max(0, expected_generation_cases - completed_generation_cases)
    notes_unavailable_count = sum(case.get('abstain') is True for case in cases)
    status_values = {str(case.get('status') or '').lower() for case in generated_cases}
    terminal_state = str(terminal.get('status') or '').lower()
    summary_state = str(summary.get('status') or '').lower()
    explicit_failure = bool(controller_error) or terminal_state in {
        'failed', 'error', 'infrastructure_failure',
    } or summary_state in {'failed', 'error'}
    if explicit_failure:
        status = 'failed'
    elif terminal_path.is_file() and terminal_state in {'complete', 'completed', 'success'} and (
        summary_state == 'complete' or (
            summary_state == 'incomplete'
            and completed_generation_cases == expected_generation_cases
            and status_values <= {'completed', 'budget_censored'}
        )
    ):
        status = 'complete'
    elif controller_binding:
        status = 'running'
    elif started_path.is_file() or ready_path.is_file() or dispatch_path.is_file() or run_started_path.is_file():
        # Once STARTED/RUN_STARTED exists, an inactive controller without a
        # successful terminal receipt is an interrupted pilot, not a fresh
        # prepared bundle.
        status = 'failed'
    else:
        status = 'prepared'

    if status == 'running':
        if not ready_path.is_file():
            phase = 'Loading local Qwen3.5-9B server · controller unit active'
        elif not dispatch_path.is_file():
            phase = 'Server ready; starting five-case pilot'
        else:
            phase = (
                f'Running five-case training-only coder pilot · '
                f'{completed_generation_cases}/{expected_generation_cases} generation cases complete'
            )
    elif status == 'complete':
        phase = (
            f'Pilot complete · {completed_generation_cases}/{expected_generation_cases} '
            'generation cases complete'
        )
        censored = sum(case.get('status') == 'budget_censored' for case in generated_cases)
        if censored:
            phase += f' · {censored} budget-censored responses'
    elif status == 'failed':
        phase = (
            f'Pilot failed · {completed_generation_cases}/{expected_generation_cases} '
            'generation cases complete'
        )
    else:
        phase = 'Prepared; awaiting explicit controller launch'

    token_totals = _local9b_sum_usage_tokens(generated_cases)
    provenance = (
        'Training-only local RTX 3090 Qwen3.5-9B coder pilot on 3 public-evaluation '
        'exploratory tasks; 5 generation calls (3 train-only, 2 train+early-notes) '
        f'with {notes_available}/{task_count} tasks providing early notes and '
        f'{notes_unavailable_count} explicit treatment abstentions. Query labels and '
        'query grids are absent; training checks are not an ARC score.'
    )
    detail = (
        f'Qwen3.5-9B local coder · concurrency {server_plan.get("concurrency", 2)} · '
        f'{completed_generation_cases}/{expected_generation_cases} generation cases complete · '
        f'{notes_unavailable_count} notes-unavailable abstain · '
        f'{"≥ " if token_totals["incomplete"] else ""}{token_totals["total"] if token_totals["available"] else "tokens unavailable"} tokens · '
        'training-only; no official ARC score'
    )
    checker_errors = [
        str(case.get('training_execution_error')).strip()
        for case in cases
        if case.get('training_execution_error')
    ]
    if checker_errors:
        detail += ' · training checker error: ' + checker_errors[0]
    if not controller_binding and controller_active:
        detail += ' · controller PID binding not verified'
    finished_unix = None
    if status == 'complete':
        finished_unix = summary.get('finished_unix') or terminal.get('unix')
    elif status == 'failed':
        finished_unix = terminal.get('unix') or controller_error.get('unix')
    return dict(
        id='local9b-early-analysis-coder3',
        title='Qwen3.5-9B local coder · early-analysis notes pilot',
        hardware='Local RTX 3090',
        status=status,
        phase=phase,
        detail=detail,
        provenance=provenance,
        unit=LOCAL9B_EARLY_ANALYSIS_CODER3_UNIT,
        run_directory=str(root),
        artifact_root=str(root),
        controller_pid=controller_pid,
        controller_process_active=controller_active,
        controller_binding=controller_binding,
        server_owned_by_controller=True,
        server_ready=ready_path.is_file(),
        server_startup_seconds=ready.get('startup_seconds'),
        client_pid=client_pid,
        client_pid_live=client_live,
        client_binding=client_binding,
        task_count=task_count,
        expected_tasks=expected_generation_cases,
        expected_generation_cases=expected_generation_cases,
        completed_tasks=completed_generation_cases,
        completed_generation_cases=completed_generation_cases,
        pending_generation_cases=pending_generation_cases,
        receipt_count=len(cases),
        case_count=len(cases),
        notes_available_count=notes_available,
        notes_unavailable_count=notes_unavailable_count,
        tokens=token_totals,
        total_tokens=(token_totals['total'] if token_totals['available'] else None),
        cases=cases,
        statuses={key: sum(str(case.get('status') or '').lower() == key for case in cases) for key in sorted(status_values)},
        query_labels_read=False,
        query_inputs_or_outputs_available=False,
        training_only=True,
        confidence_is_score=False,
        official_score_available=False,
        predicted_score=None,
        arc_score=None,
        speedup_claim=False,
        finished_unix=finished_unix,
    )


def _local9b_file_sha256(path):
    """Return a file digest without making a malformed artifact look valid."""
    try:
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        return digest.hexdigest()
    except (OSError, TypeError):
        return None


def _local9b_frozen_compiled_checker_sha256(root):
    """Resolve the checker digest from the run's frozen preparation receipts.

    The runtime file is checked against the declared digest as well.  This
    keeps a later replacement of the helper from making an old host recheck
    appear to validate the generated source.
    """
    plan = _read(root / 'PLAN.json')
    preparation = _read(root / 'PREPARATION_RECEIPT.json')
    freeze = _read(root / 'ROOT_FREEZE.json')
    candidates = []
    for artifact in (plan, preparation):
        if isinstance(artifact, dict):
            value = artifact.get('compiled_helper_sha256')
            if isinstance(value, str) and value:
                candidates.append(value)
            runtime_files = artifact.get('runtime_files')
            if isinstance(runtime_files, dict):
                value = runtime_files.get('run_arc_pseudocode_compiled.py')
                if isinstance(value, str) and value:
                    candidates.append(value)
    if isinstance(freeze, dict):
        frozen_files = freeze.get('files')
        if isinstance(frozen_files, dict):
            value = frozen_files.get('runtime/run_arc_pseudocode_compiled.py')
            if isinstance(value, str) and value:
                candidates.append(value)
    if not candidates or len(set(candidates)) != 1:
        return None
    declared = candidates[0]
    actual = _local9b_file_sha256(root / 'runtime' / 'run_arc_pseudocode_compiled.py')
    return declared if actual == declared else None


def _local9b_training_case_view(
    *, receipt_path, receipt, training_inputs_sha256, compiled_checker_sha256
):
    """Project training semantics, separating checker infrastructure errors.

    ``RECEIPT.json`` is immutable run evidence.  ``HOST_TRAINING_RECHECK.json``
    is an optional host-side semantic check, never a replacement for that
    evidence; it can override only the checker-derived fields after all
    provenance hashes match the frozen bundle.
    """
    original_error = receipt.get('training_execution_error')
    if original_error is not None:
        original_error = str(original_error)
    recheck_path = receipt_path.parent / 'HOST_TRAINING_RECHECK.json'
    recheck = _read(recheck_path) if recheck_path.is_file() else None
    recheck_status = 'absent'
    recheck_valid = None
    recheck_reason = None

    # The source hash is checked against the actual extracted source when it
    # is present, in addition to the receipt's source hash.  Missing files are
    # treated as a failed provenance check, never as an empty source.
    source_path = receipt_path.parent / 'extracted_transform.py'
    receipt_source_sha256 = receipt.get('source_sha256')
    source_sha256 = _local9b_file_sha256(source_path)
    original_receipt_sha256 = _local9b_file_sha256(receipt_path)
    expected = {
        'source_sha256': receipt_source_sha256,
        'original_receipt_sha256': original_receipt_sha256,
        'inputs_sha256': training_inputs_sha256,
        'checker_sha256': compiled_checker_sha256,
    }
    if recheck is None:
        recheck_reason = 'no host training recheck receipt'
    elif not isinstance(recheck, dict):
        recheck_status = 'invalid'
        recheck_valid = False
        recheck_reason = 'host training recheck is not an object'
    else:
        recheck_status = str(recheck.get('status') or 'invalid')
        mismatches = []
        if recheck.get('status') != 'checked':
            mismatches.append('status is not checked')
        if not receipt_source_sha256 or source_sha256 != receipt_source_sha256:
            mismatches.append('source does not match receipt')
        for field, expected_value in expected.items():
            if not expected_value or recheck.get(field) != expected_value:
                mismatches.append(f'{field} mismatch')
        result = recheck.get('result')
        if not isinstance(result, dict) or not isinstance(result.get('exact'), bool):
            mismatches.append('result exact verdict unavailable')
        elif result.get('execution_error'):
            mismatches.append('recheck result contains execution_error')
        if mismatches:
            recheck_status = 'invalid'
            recheck_valid = False
            recheck_reason = '; '.join(mismatches)
        else:
            recheck_status = 'checked'
            recheck_valid = True

    if recheck_valid is True:
        result = recheck['result']
        exact = result.get('exact')
        return {
            'training_check_status': 'checked',
            'training_exact': exact,
            'training_semantic_status': 'exact' if exact else 'not_exact',
            'training_mean_cell_score': result.get('mean_cell_score'),
            'training_execution_error': None,
            'training_recheck_status': recheck_status,
            'training_recheck_valid': True,
            'training_recheck_reason': None,
            'training_recheck_path': str(recheck_path),
        }

    # A checker failure is an infrastructure outcome.  Do not expose the
    # receipt's placeholder ``training_exact: false`` as if the model had
    # semantically failed its training examples.
    if original_error:
        return {
            'training_check_status': 'execution_error',
            'training_exact': None,
            'training_semantic_status': 'unknown_due_to_execution_error',
            'training_mean_cell_score': None,
            'training_execution_error': original_error,
            'training_recheck_status': recheck_status,
            'training_recheck_valid': False if recheck is not None else None,
            'training_recheck_reason': recheck_reason,
            'training_recheck_path': str(recheck_path) if recheck_path.is_file() else None,
        }
    return {
        'training_check_status': receipt.get('training_check_status'),
        'training_exact': receipt.get('training_exact'),
        'training_semantic_status': receipt.get('training_semantic_status'),
        'training_mean_cell_score': receipt.get('training_mean_cell_score'),
        'training_execution_error': None,
        'training_recheck_status': recheck_status,
        'training_recheck_valid': False if recheck is not None else None,
        'training_recheck_reason': recheck_reason if recheck is not None else None,
        'training_recheck_path': str(recheck_path) if recheck_path.is_file() else None,
    }


def _local9b_usage_tokens(usage):
    """Normalize OpenAI-compatible usage without fabricating missing fields."""
    if not isinstance(usage, dict):
        return {'prompt': None, 'completion': None, 'total': None, 'available': False}
    def value(*keys):
        for key in keys:
            candidate = usage.get(key)
            if isinstance(candidate, (int, float)) and not isinstance(candidate, bool):
                return candidate
        return None
    prompt = value('prompt_tokens', 'input_tokens', 'prompt')
    completion = value('completion_tokens', 'output_tokens', 'completion')
    total = value('total_tokens', 'total')
    if total is None and prompt is not None and completion is not None:
        total = prompt + completion
    return {
        'prompt': prompt,
        'completion': completion,
        'total': total,
        'available': total is not None or prompt is not None or completion is not None,
    }


def _local9b_sum_usage_tokens(cases):
    prompt = completion = total = 0
    prompt_seen = completion_seen = total_seen = False
    incomplete = False
    for case in cases:
        tokens = case.get('tokens') if isinstance(case, dict) else {}
        if not isinstance(tokens, dict):
            continue
        if tokens.get('available') is not True or str(case.get('status') or '').lower() in {'running', 'queued', 'pending'}:
            incomplete = True
        if isinstance(tokens.get('prompt'), (int, float)) and not isinstance(tokens.get('prompt'), bool):
            prompt += tokens['prompt']; prompt_seen = True
        if isinstance(tokens.get('completion'), (int, float)) and not isinstance(tokens.get('completion'), bool):
            completion += tokens['completion']; completion_seen = True
        if isinstance(tokens.get('total'), (int, float)) and not isinstance(tokens.get('total'), bool):
            total += tokens['total']; total_seen = True
    if not total_seen and prompt_seen and completion_seen:
        total = prompt + completion
        total_seen = True
    return {
        'prompt': prompt if prompt_seen else None,
        'completion': completion if completion_seen else None,
        'total': total if total_seen else None,
        'available': total_seen,
        'incomplete': incomplete,
    }


def _kaggle_l4_diagnostic_job():
    """Project the private Kaggle diagnostic from its root dispatch receipt.

    Kaggle's returned kernel status is the only live evidence available to the
    local dashboard.  In particular, a provider ``RUNNING`` state does not
    prove that the notebook has loaded the model or produced a score, so those
    claims stay explicitly unavailable here.  A receipt that has aged beyond
    the observation window is surfaced as stale instead of being shown as a
    currently running job.
    """
    dispatch_path = Path(KAGGLE_L4_DIAGNOSTIC_DISPATCH)
    if not dispatch_path.is_file():
        return None
    dispatch = _read(dispatch_path)
    if not isinstance(dispatch, dict) or not dispatch:
        return None

    # The root dispatch is immutable launch evidence.  A later provider poll
    # is authoritative only when it names the same normalized kernel and
    # version; this prevents a stale or accidentally reused status file from
    # changing the card for this run.
    provider_path = dispatch_path.parent / 'PROVIDER_STATUS.json'
    provider = _read(provider_path) if provider_path.is_file() else {}
    expected_id = str(dispatch.get('actual_id') or '')
    expected_version = dispatch.get('version')
    provider_matches = bool(
        isinstance(provider, dict)
        and provider
        and str(provider.get('kernel_id') or '') == expected_id
        and provider.get('version') == expected_version
    )
    status_receipt = provider if provider_matches else dispatch

    # A provider can finish the notebook while the diagnostic itself fails
    # before model startup (for example, an unavailable Landlock ABI).  Read
    # the terminal receipt named by the matching provider poll so COMPLETE at
    # the provider layer is never presented as a successful diagnostic run.
    diagnostic_receipt = {}
    diagnostic_receipt_path = None
    diagnostic_status = str(status_receipt.get('diagnostic_status') or '').lower()
    if provider_matches and status_receipt.get('receipt_path'):
        candidate = Path(str(status_receipt.get('receipt_path')))
        if not candidate.is_absolute():
            candidate = dispatch_path.parent / candidate
        if candidate.is_file():
            diagnostic_receipt_path = candidate
            loaded = _read(candidate)
            if isinstance(loaded, dict):
                diagnostic_receipt = loaded
    diagnostic_receipt_status = str(diagnostic_receipt.get('status') or '').lower()
    diagnostic_error = str(
        status_receipt.get('error')
        or diagnostic_receipt.get('error')
        or ''
    ).strip()
    diagnostic_failed = bool(
        provider_matches
        and (
            diagnostic_error
            or diagnostic_status in {'error', 'failed', 'failure', 'terminal_error', 'infra_failed'}
            or diagnostic_receipt_status in {'error', 'failed', 'failure', 'terminal_error', 'infra_failed'}
        )
    )

    # A completed provider poll may also name a host-side score written from
    # the preserved notebook archive.  Accept it only when its immutable
    # receipt hash, run ID, and public-panel hash all agree with the matching
    # terminal receipt.  This keeps a local diagnostic score visible without
    # turning it into Kaggle's publicScore/privateScore.
    def _bound_path(value):
        if not value:
            return None
        candidate = Path(str(value))
        return candidate if candidate.is_absolute() else dispatch_path.parent / candidate

    diagnostic_receipt_hash = None
    if diagnostic_receipt_path is not None:
        try:
            diagnostic_receipt_hash = hashlib.sha256(
                diagnostic_receipt_path.read_bytes()
            ).hexdigest()
        except OSError:
            diagnostic_receipt_hash = None

    host_score_path = _bound_path(status_receipt.get('host_score_path')) if provider_matches else None
    host_score = _read(host_score_path) if host_score_path and host_score_path.is_file() else {}
    score_hashes = host_score.get('source_hashes') if isinstance(host_score, dict) else {}
    score_panel = host_score.get('panel') if isinstance(host_score, dict) else {}
    receipt_panel = diagnostic_receipt.get('panels', {}).get('public', {})
    final_public_ids = diagnostic_receipt.get('public_task_ids')
    score_panel_ids = score_panel.get('task_ids') if isinstance(score_panel, dict) else None
    panel_hashes = (
        score_hashes.get('panel') if isinstance(score_hashes, dict) else None,
        score_panel.get('sha256') if isinstance(score_panel, dict) else None,
        score_panel.get('receipt_hash') if isinstance(score_panel, dict) else None,
        receipt_panel.get('sha256') if isinstance(receipt_panel, dict) else None,
    )
    panel_hash_valid = bool(panel_hashes[0]) and len(set(panel_hashes)) == 1
    panel_ids_valid = (
        isinstance(score_panel_ids, list)
        and isinstance(final_public_ids, list)
        and score_panel_ids == final_public_ids
        and isinstance(score_panel.get('task_count'), int)
        and score_panel.get('task_count') == len(final_public_ids)
    )
    run_id_valid = bool(
        isinstance(host_score, dict)
        and host_score.get('run_id')
        and host_score.get('run_id') == diagnostic_receipt.get('run_id')
    )
    host_score_binding_valid = bool(
        provider_matches
        and isinstance(host_score, dict)
        and host_score.get('schema') == 'opencode-kaggle-l4-host-score-v1'
        and isinstance(score_hashes, dict)
        and score_hashes.get('receipt') == diagnostic_receipt_hash
        and diagnostic_receipt_hash is not None
        and run_id_valid
        and panel_hash_valid
        and panel_ids_valid
        and (host_score.get('run_outcome') or {}).get('infrastructure_failure') is not True
    )
    host_scores = host_score.get('scores') if host_score_binding_valid else {}
    host_coverage = host_score.get('coverage') if host_score_binding_valid else {}
    host_records = host_score.get('records') if host_score_binding_valid else {}
    if not isinstance(host_records, dict):
        host_records = {}
    recorded_task_ids = host_records.get('recorded_task_ids') if isinstance(host_records, dict) else None
    if isinstance(recorded_task_ids, list) and isinstance(score_panel_ids, list):
        recorded_task_count = len({str(task_id) for task_id in recorded_task_ids if task_id in score_panel_ids})
    else:
        recorded_task_count = None
    recorded_query_count = host_records.get('recorded_query_count') if isinstance(host_records, dict) else None
    budget_censored = bool(
        (host_score.get('run_outcome') or {}).get('budget_censored') is True
        or diagnostic_status == 'public_phase_budget_censored'
        or diagnostic_receipt_status == 'public_phase_budget_censored'
    )
    host_score_summary = None
    if host_score_binding_valid:
        host_score_summary = {
            'schema': host_score.get('schema'),
            'path': str(host_score_path),
            'binding_valid': True,
            'scope': ((host_score.get('host_scoring') or {}).get('scope')
                      or 'visible Kaggle diagnostic artifact; not Kaggle publicScore/privateScore'),
            'score_status': host_score.get('score_status'),
            'official_top1_points': host_scores.get('official_top1_points'),
            'official_top2_points': host_scores.get('official_top2_points'),
            'official_top1_rate': host_scores.get('official_top1_rate'),
            'official_top2_rate': host_scores.get('official_top2_rate'),
            'expected_tasks': score_panel.get('task_count'),
            'recorded_task_count': recorded_task_count,
            'recorded_query_count': recorded_query_count,
            'censored_task_count': (
                score_panel.get('task_count') - recorded_task_count
                if recorded_task_count is not None else None
            ),
            'timing': host_score.get('timing'),
            'receipt_sha256': diagnostic_receipt_hash,
            'panel_sha256': panel_hashes[0],
            'budget_censored': budget_censored,
        }

    observed_unix = status_receipt.get('observed_unix')
    try:
        observed_unix = float(observed_unix)
    except (TypeError, ValueError):
        observed_unix = None
    now = time.time()
    age_seconds = None if observed_unix is None else max(0.0, now - observed_unix)
    provider_status = str(status_receipt.get('provider_status') or 'UNKNOWN').upper()
    provider_stale = (
        observed_unix is None
        or age_seconds is None
        or age_seconds > KAGGLE_PROVIDER_STALE_SECONDS
    ) and not host_score_binding_valid
    if diagnostic_failed:
        status = 'failed'
    elif host_score_binding_valid and budget_censored:
        status = 'budget_censored'
    elif provider_stale:
        status = 'stale'
    elif provider_status == 'RUNNING':
        status = 'running'
    elif provider_status in {'COMPLETE', 'COMPLETED', 'SUCCEEDED', 'SUCCESS'}:
        status = 'complete'
    elif provider_status in {'FAILED', 'ERROR', 'CANCELLED', 'CANCELED'}:
        status = 'failed'
    elif provider_status in {'QUEUED', 'PENDING', 'CREATED'}:
        status = 'queued'
    else:
        status = 'provider_' + provider_status.lower()

    if observed_unix is None:
        observed_at = None
    else:
        try:
            observed_at = datetime.fromtimestamp(observed_unix, timezone.utc).isoformat()
        except (OverflowError, OSError, ValueError):
            observed_at = None

    if diagnostic_failed:
        phase = 'Kaggle diagnostic FAILED · infrastructure error'
    elif host_score_binding_valid and budget_censored:
        phase = 'Kaggle BUDGET CENSORED · host score available'
    elif host_score_binding_valid:
        phase = 'Kaggle COMPLETE · host score available'
    elif provider_stale:
        phase = (
            'STALE Kaggle provider observation · last status '
            f'{provider_status}; refresh required'
        )
    elif provider_status == 'RUNNING':
        if provider_matches and status_receipt.get('model_readiness') == 'admission_passed':
            runtime_phase = str(status_receipt.get('runtime_phase') or 'inference')
            runtime_phase = {
                'training': '3-task training canary',
                'public_random15': '15-task public evaluation',
            }.get(runtime_phase, runtime_phase)
            phase = f'Kaggle RUNNING · {runtime_phase} · model admission passed'
        else:
            phase = 'Kaggle provider RUNNING · model readiness not observed'
    else:
        phase = f'Kaggle provider {provider_status} · model readiness not observed'

    requested_id = str(dispatch.get('requested_id') or '')
    actual_id = str(dispatch.get('actual_id') or requested_id)
    url = str(dispatch.get('url') or '')
    if not url and actual_id and '/' in actual_id:
        url = f'https://www.kaggle.com/code/{actual_id}'
    title = f'Kaggle private diagnostic · {actual_id or requested_id} v{dispatch.get("version", "?")}'
    panel = '3 training tasks then 15 exposed eval tasks'
    detail_prefix = 'STALE · ' if provider_stale else ''
    if diagnostic_failed:
        detail_prefix = 'FAILED · '
    timeout_seconds = dispatch.get('requested_kernel_timeout_seconds')
    if isinstance(timeout_seconds, (int, float)) and timeout_seconds > 0:
        ceiling = ('2h' if timeout_seconds == 7200 else f'{timeout_seconds / 60:g} min') + ' ceiling'
    else:
        ceiling = 'runtime ceiling unavailable'
    detail = (
        f'{detail_prefix}Kaggle private v{dispatch.get("version", "?")} · {panel} '
        f'· c3→15 · {ceiling} · official ARC score unavailable'
    )
    if host_score_binding_valid:
        top1 = host_scores.get('official_top1_points')
        top2 = host_scores.get('official_top2_points')
        score_text = f'{top1:.2f}/{top2:.2f}' if isinstance(top1, (int, float)) and isinstance(top2, (int, float)) else 'available'
        observed_text = (
            f'{recorded_task_count}/15 task records'
            if recorded_task_count is not None else 'recorded task count unavailable'
        )
        detail += f' · host-scored top-1/top-2 {score_text} points / 15 · {observed_text} · local diagnostic only'
    if diagnostic_failed:
        detail += ' · infrastructure diagnostic failed'
        if diagnostic_error:
            detail += f' · {diagnostic_error}'
    diagnostic_server = diagnostic_receipt.get('server')
    if not isinstance(diagnostic_server, dict):
        diagnostic_server = {}
    provenance = (
        'Provider-side Kaggle observation with a receipt-bound host score; '
        'the score is local diagnostic evidence and is not Kaggle publicScore/privateScore.'
        if host_score_binding_valid else
        'Provider-side Kaggle observation from ROOT_KAGGLE_DISPATCH.json; '
        'no local worker, notebook readiness, or score receipt is inferred.'
    )
    return dict(
        id='kaggle-l4-budgeted-diagnostic',
        title=title,
        hardware=str(dispatch.get('machine_shape') or 'NvidiaL4'),
        provider='Kaggle',
        source='Kaggle private diagnostic',
        status=status,
        phase=phase,
        detail=detail,
        provenance=provenance,
        unit=f'kaggle://{actual_id}' if actual_id else 'kaggle',
        run_directory=str(dispatch_path.parent),
        artifact_root=str(dispatch_path.parent),
        dispatch_receipt=str(dispatch_path),
        requested_kernel_id=requested_id or None,
        kernel_id=actual_id or None,
        actual_id=actual_id or None,
        canonical_url=url or None,
        url=url or None,
        version=dispatch.get('version'),
        private=dispatch.get('is_private') is True,
        accelerator=dispatch.get('notebook_accelerator'),
        machine_shape=dispatch.get('machine_shape'),
        internet=dispatch.get('internet'),
        requested_kernel_timeout_seconds=dispatch.get('requested_kernel_timeout_seconds'),
        source_cells_match_export=dispatch.get('source_cells_match_export'),
        panel=panel,
        panel_label='c3→15',
        training_tasks=3,
        eval_tasks=15,
        provider_status=provider_status,
        provider_status_source=str(provider_path) if provider_matches else str(dispatch_path),
        provider_status_receipt_matches_dispatch=provider_matches,
        provider_status_observed_unix=observed_unix,
        provider_status_observed_at=observed_at,
        provider_status_age_seconds=age_seconds,
        provider_status_stale=provider_stale,
        observation_stale=provider_stale,
        model_readiness=status_receipt.get('model_readiness', 'not_yet_observed'),
        model_readiness_observed=status_receipt.get('model_readiness') not in (None, 'not_yet_observed'),
        model_ready=(True if provider_matches and status_receipt.get('model_readiness') == 'admission_passed' else None),
        local_process_observed=False,
        diagnostic_status=(diagnostic_status or None),
        diagnostic_receipt_status=(diagnostic_receipt_status or None),
        diagnostic_error=(diagnostic_error or None),
        diagnostic_receipt_path=(str(diagnostic_receipt_path) if diagnostic_receipt_path else None),
        diagnostic_receipt_version_bound=bool(provider_matches and diagnostic_receipt_path),
        host_score_path=(str(host_score_path) if host_score_path else None),
        host_score_binding_valid=host_score_binding_valid,
        host_score_available=host_score_binding_valid,
        host_score=host_score_summary,
        host_score_top1_points=(host_scores.get('official_top1_points')
                               if host_score_binding_valid else None),
        host_score_top2_points=(host_scores.get('official_top2_points')
                               if host_score_binding_valid else None),
        host_score_top1_rate=(host_scores.get('official_top1_rate')
                             if host_score_binding_valid else None),
        host_score_top2_rate=(host_scores.get('official_top2_rate')
                             if host_score_binding_valid else None),
        host_score_recorded_tasks=recorded_task_count,
        host_score_recorded_queries=recorded_query_count,
        host_score_censored_tasks=(
            score_panel.get('task_count') - recorded_task_count
            if host_score_binding_valid and recorded_task_count is not None else None
        ),
        outputs_available=(
            status_receipt.get('outputs_available') is True
            and not diagnostic_failed
        ),
        score_available=host_score_binding_valid,
        official_score_available=False,
        score_status='host_scored' if host_score_binding_valid else 'unavailable',
        predicted_score=None,
        arc_score=None,
        speedup_claim=False,
        completed_tasks=recorded_task_count if host_score_binding_valid else None,
        expected_tasks=15,
        finished_unix=(
            diagnostic_receipt.get('finished_unix')
            or diagnostic_server.get('stopped_unix')
            or status_receipt.get('finished_unix')
            or (observed_unix if diagnostic_failed else None)
        ),
    )


def _kaggle_first_candidate_job():
    """Project the root-polled public feasibility diagnostic.

    KAGGLE_STATUS.json is provider API evidence only. It must not make the
    dashboard claim that a four-L4 process, model readiness, predictions, or a
    score was observed.
    """
    status_path = Path(KAGGLE_FIRST_CANDIDATE_STATUS)
    if not status_path.is_file():
        return None
    status_receipt = _read(status_path)
    if not isinstance(status_receipt, dict) or not status_receipt:
        return None
    run_id = str(status_receipt.get('run_id') or '')
    kernel_id = str(status_receipt.get('kernel_id') or '')
    if run_id not in {
        'opencode_kaggle_first_candidate_thinking_repair_feasibility_20260910',
        'opencode_kaggle_first_candidate_thinking_repair_feasibility_v2_20260910',
        'opencode_kaggle_first_candidate_thinking_repair_feasibility_v3_20260910',
    }:
        return None
    push_receipt = _read(Path(KAGGLE_FIRST_CANDIDATE_PUSH))
    if not isinstance(push_receipt, dict):
        push_receipt = {}
    observed_unix = status_receipt.get('observed_unix')
    try:
        observed_unix = float(observed_unix)
    except (TypeError, ValueError):
        observed_unix = None
    age_seconds = None if observed_unix is None else max(0.0, time.time() - observed_unix)
    provider_status = str(
        status_receipt.get('status')
        or status_receipt.get('provider_status')
        or 'UNKNOWN'
    ).upper()
    final_score = _read(status_path.parent / 'HOST_FINAL_SCORE.json')
    host_score_valid = (
        isinstance(final_score, dict)
        and final_score.get('run_id') == run_id
        and final_score.get('model_score_valid') is True
        and final_score.get('expected_tasks') == 15
        and final_score.get('expected_queries') == 23
        and isinstance(final_score.get('official_top2_points'), (int, float))
        and 0 <= final_score['official_top2_points'] <= 15
        and provider_status in {'COMPLETE', 'COMPLETED', 'SUCCEEDED', 'SUCCESS'}
    )
    stale = (
        observed_unix is None
        or age_seconds is None
        or age_seconds > KAGGLE_FIRST_CANDIDATE_STALE_SECONDS
    )
    if host_score_valid:
        stale = False  # An independently scored terminal artifact does not expire.
    if provider_status == 'INFRASTRUCTURE_FAILED':
        status = 'failed'
        stale = False
    elif stale:
        status = 'stale'
    elif provider_status in {'RUNNING', 'STARTING', 'ADMITTING'}:
        status = 'running'
    elif provider_status in {'COMPLETE', 'COMPLETED', 'SUCCEEDED', 'SUCCESS'}:
        status = 'complete'
    elif provider_status in {'FAILED', 'ERROR', 'CANCELLED', 'CANCELED'}:
        status = 'failed'
    elif provider_status in {'QUEUED', 'PENDING', 'CREATED'}:
        status = 'queued'
    else:
        status = 'provider_' + provider_status.lower()

    actual_gpu = status_receipt.get('actual_gpu_telemetry_available') is True
    score_available = status_receipt.get('score_available') is True
    outputs_available = status_receipt.get('outputs_available') is True
    if host_score_valid:
        score_available = outputs_available = True
    public_only = status_receipt.get('public_only') is True
    max_seconds = status_receipt.get('max_total_seconds')
    try:
        max_seconds = float(max_seconds)
    except (TypeError, ValueError):
        max_seconds = None
    concurrency = status_receipt.get('concurrency')
    task_count = status_receipt.get('task_count')
    query_count = status_receipt.get('query_count')
    if provider_status == 'INFRASTRUCTURE_FAILED':
        phase = 'Infrastructure failure before inference · no valid model score'
    elif stale:
        phase = f'STALE Kaggle API {provider_status} · refresh required'
    elif provider_status == 'RUNNING':
        if status_receipt.get('inference_observed') is True:
            phase = 'Four L4s observed · public random15 inference active · score pending'
        elif status_receipt.get('model_startup_observed') is True:
            phase = 'Four L4s observed · workspace and bridge checks passed · model starting'
        else:
            phase = 'Kaggle API RUNNING · actual GPU telemetry not observed · model/results pending'
    elif provider_status in {'COMPLETE', 'COMPLETED', 'SUCCEEDED', 'SUCCESS'}:
        phase = (
            f"Public evaluation · top 2 {final_score['official_top2_points']:g}/15 · "
            f"{final_score.get('status', 'complete').replace('_', ' ')}"
            if host_score_valid else 'Kaggle API COMPLETE · model/results unavailable'
        )
    elif provider_status in {'FAILED', 'ERROR', 'CANCELLED', 'CANCELED'}:
        phase = f'Kaggle API {provider_status} · diagnostic failed or stopped'
    else:
        phase = f'Kaggle API {provider_status} · model/results not observed'

    budget_text = (
        f'{max_seconds / 60:g}-minute startup-inclusive cap'
        if isinstance(max_seconds, (int, float)) and max_seconds > 0
        else 'startup-inclusive cap unavailable'
    )
    panel_text = (
        f'fixed public random15 · {task_count} tasks · {query_count} queries'
        if task_count is not None and query_count is not None
        else 'fixed public random15 panel'
    )
    detail = (
        f'API {provider_status} only · {panel_text} · c{concurrency if concurrency is not None else "—"} '
        f'· {budget_text} · no competition submission'
        f' · GPU telemetry {"available" if actual_gpu else "unavailable"}'
        f' · results/score {"available" if score_available or outputs_available else "unavailable"}'
    )
    if host_score_valid:
        seconds = final_score.get('pipeline_startup_inclusive_seconds')
        elapsed = f'{seconds / 60:.2f} minutes including startup' if isinstance(seconds, (int, float)) else 'runtime unavailable'
        detail = f"Host-scored public evaluation · {panel_text} · c{concurrency} · {elapsed} · no competition submission"
    observed_at = None
    if observed_unix is not None:
        try:
            observed_at = datetime.fromtimestamp(observed_unix, timezone.utc).isoformat()
        except (OverflowError, OSError, ValueError):
            observed_at = None
    url = (
        f'https://www.kaggle.com/code/{kernel_id}'
        if '/' in kernel_id else None
    )
    return dict(
        id='kaggle-first-candidate-feasibility',
        title='Kaggle · first-candidate thinking-repair feasibility · public random15',
        hardware='Kaggle · four L4s',
        provider='Kaggle',
        source='Kaggle private feasibility diagnostic',
        status=status,
        phase=phase,
        detail=detail,
        provenance=(
            'Verified terminal archive and separate HOST_FINAL_SCORE.json; public evaluation host score, not a competition leaderboard score.'
            if host_score_valid else
            'Root-written KAGGLE_STATUS.json and PUSH_RECEIPT.json; provider API lifecycle only. '
            'Actual GPU telemetry, model readiness, predictions, and scores remain unavailable '
            'until separately observed.'
        ),
        unit=f'kaggle://{kernel_id}' if kernel_id else 'kaggle',
        run_directory=str(status_path.parent),
        artifact_root=str(status_path.parent),
        status_receipt=str(status_path),
        push_receipt=str(KAGGLE_FIRST_CANDIDATE_PUSH) if Path(KAGGLE_FIRST_CANDIDATE_PUSH).is_file() else None,
        kernel_id=kernel_id or None,
        actual_id=kernel_id or None,
        canonical_url=url,
        url=url,
        version=status_receipt.get('version') or push_receipt.get('saved_version'),
        private=push_receipt.get('is_private') is True,
        accelerator=push_receipt.get('notebook_accelerator'),
        machine_shape=push_receipt.get('machine_shape'),
        internet=push_receipt.get('enable_internet'),
        provider_status=provider_status,
        provider_status_source=str(status_path),
        provider_status_only=not host_score_valid and not bool(status_receipt.get('model_startup_observed')),
        provider_status_observed_unix=observed_unix,
        provider_status_observed_at=observed_at,
        provider_status_age_seconds=age_seconds,
        provider_status_stale=stale,
        observation_stale=stale,
        actual_gpu_telemetry_available=actual_gpu,
        model_readiness='ready' if status_receipt.get('model_ready') is True else 'not_yet_observed',
        model_readiness_observed=status_receipt.get('model_ready') is True,
        model_ready=True if status_receipt.get('model_ready') is True else None,
        outputs_available=outputs_available,
        score_available=score_available,
        official_score_available=False,
        public_only=public_only,
        competition_submission=False,
        startup_inclusive=True,
        max_total_seconds=max_seconds,
        requested_kernel_timeout_seconds=max_seconds,
        concurrency=concurrency,
        task_count=task_count,
        query_count=query_count,
        panel='fixed public random15',
        panel_label='public random15',
        training_tasks=0,
        eval_tasks=task_count,
        completed_tasks=final_score.get('completed_tasks') if host_score_valid else None,
        expected_tasks=task_count,
        score_status='host_scored_final' if host_score_valid else 'unavailable',
        arc_score=final_score['official_top2_points'] / 15 if host_score_valid else None,
        official_top1_points=final_score.get('official_top1_points') if host_score_valid else None,
        official_top2_points=final_score['official_top2_points'] if host_score_valid else None,
        host_score_receipt=str(status_path.parent / 'HOST_FINAL_SCORE.json') if host_score_valid else None,
        predicted_score=None,
        speedup_claim=False,
        local_process_observed=False,
        finished_unix=None,
    )


def _vast_first_candidate_job():
    root = ARCHIVE / 'opencode_rlm27_first_candidate_thinking_repair_l4_vast_20260910'
    intent = _read(root / 'DISPATCH_INTENT.json')
    if not intent:
        return None
    unit = 'arc-vast-l4-first-candidate-20260910.service'
    try:
        active = _live_unit(_unit(unit))
    except (OSError, subprocess.SubprocessError):
        active = False
    state = _read(root / 'STATUS.json')
    final = _read(root / 'FINAL_RECEIPT.json')
    status = 'running' if active else state.get('status', 'inactive_without_terminal_receipt')
    if not active and status in {'starting', 'running'}:
        status = 'inactive_without_terminal_receipt'
    phase = 'Starting the retained four-L4 instance and model'
    if (root / 'SERVER_READY.json').is_file():
        phase = 'Model ready; checking tool support and starting the solver'
    if state.get('status') == 'running':
        phase = 'Solving public evaluation random15 with first-candidate thinking repair'
    if not active:
        phase = state.get('error') or status
    return dict(id='vast-l4-first-candidate', title='RLM 27B · first candidate then thinking repair · actual four L4s',
                hardware='Vast · 4× L4', status=status, phase=phase,
                detail='ARC-AGI-2 public evaluation · fixed random15, 23 queries · c15 · 60-minute total lifecycle cap including cold startup and archive · host scoring only',
                unit=unit, process_active=active, run_directory=str(root),
                lifecycle_deadline_unix=intent.get('lifecycle_deadline_unix'),
                elapsed_seconds=final.get('elapsed_seconds'), arc_score=None,
                score_status='unavailable', expected_tasks=15)


def _vast_rlm30_c16_job(run_id):
    """Show the owned matched four-L4 calibration without trusting stale markers."""
    root = ARCHIVE / run_id
    intent = _read(root / 'DISPATCH_INTENT.json')
    if not intent:
        return None
    state = _read(root / 'STATUS.json')
    final = _read(root / 'FINAL_RECEIPT.json')
    score = _read(ROOT / 'eval_out' / run_id / 'live_score/LIVE_SCORE.json')
    current = score.get('current') or {}
    helper = _read(root / 'HARD_STOP_HELPER.json')
    pid = helper.get('pid')
    args = _command(['ps', '-p', str(pid), '-o', 'args=']) if isinstance(pid, int) else ''
    active = (not final and '--hard-stop-helper' in args
              and str(root / 'START_TRANSITION_ATTEMPTED.json') in args)
    if final:
        status = 'infrastructure_failure' if score.get('state') == 'infrastructure_failure' else 'completed'
    elif active:
        status = 'running' if state.get('status') == 'running' else 'starting'
    else:
        status = 'inactive_without_terminal_receipt'
    phase = ('Model and solver running' if (root / 'RUNNER_COMMAND.json').is_file()
             else 'Model serving; solver starting' if (root / 'SERVER_READY.json').is_file()
             else 'Loading model after protected RLM transport preflight'
             if (root / 'RLM_SANDBOX_PREFLIGHT.json').is_file()
             else 'Starting retained four-L4 instance')
    if status == 'infrastructure_failure':
        phase = 'All task workers rejected before inference; archived and instance stopped'
    elif status == 'completed':
        phase = 'Archived; instance stopped'
    hits = current.get('top2_query_hits')
    deadline = intent.get('lifecycle_deadline_unix')
    lifecycle = intent.get('lifecycle_seconds')
    live_elapsed = (max(0.0, min(float(lifecycle), time.time() -
                    (float(deadline) - float(lifecycle))))
                    if active and isinstance(deadline, (int, float))
                    and isinstance(lifecycle, (int, float)) and lifecycle > 0
                    else None)
    return dict(
        id='vast-rlm30-c16-' + ('v2' if run_id.endswith('_v2') else 'v1'),
        title='RLM 27B · matched public eval30 · actual four L4s' +
              (' · Landlock retry' if run_id.endswith('_v2') else ' · failed transport'),
        hardware='Vast · 4× L4', status=status, phase=phase,
        detail='ARC-AGI-2 public evaluation · disjoint30, 43 outputs · c16 · cold-start-inclusive one-hour lifecycle · host scoring only',
        process_active=bool(active), run_directory=str(root),
        lifecycle_deadline_unix=intent.get('lifecycle_deadline_unix'),
        elapsed_seconds=(final.get('elapsed_seconds') if final else
                         live_elapsed if live_elapsed is not None else
                         current.get('startup_inclusive_seconds')),
        completed_tasks=(0 if status == 'infrastructure_failure'
                         else current.get('completed_tasks')), expected_tasks=30,
        error_recorded_tasks=(current.get('completed_tasks')
                              if status == 'infrastructure_failure' else None),
        official_top1_points=current.get('top1_query_hits'),
        official_top2_points=hits,
        arc_score=hits / 43 if isinstance(hits, (int, float)) and status != 'infrastructure_failure' else None,
        score_status=('infrastructure_failure' if status == 'infrastructure_failure'
                      else 'host_scored_live' if hits is not None else 'unavailable'),
    )


def _swift_local_pair_job():
    root = ARCHIVE / 'swift_qwen38_27b_local3090_20260913'
    for suffix in ('_retry2', '_retry1'):
        retry = root.with_name(root.name + suffix)
        if (retry / 'PLAN.json').is_file():
            root = retry
            break
    if not (root / 'PLAN.json').is_file():
        return None
    plan = _read(root / 'PLAN.json')
    state = _read(root / 'STATUS.json')
    terminal = _read(root / 'TERMINAL.json')
    unit = _unit('arc-swift-pair-20260913.service')
    active = _live_unit(unit)
    arm = state.get('arm') or 'base'
    arm_starts = {name: _read(root / name / 'STARTED.json') for name in ('base', 'swift')}
    admitted = {name: value for name, value in arm_starts.items()
                if isinstance(value.get('unix'), (int, float))}
    if admitted:
        arm = max(admitted, key=lambda name: admitted[name]['unix'])
    if arm not in {'base', 'swift'}:
        arm = 'base'
    ready = _read(root / arm / 'SERVER_READY.json')
    started = _read(root / arm / 'STARTED.json')
    score = _read(root / f'{arm}-HOST_SCORE.json')
    if (root / 'KNOWN_INTEGRATION_INVALID.json').is_file() or terminal.get('status') == 'infrastructure_failure':
        score = {}
    if terminal:
        status = terminal.get('status', 'failed')
    elif active:
        status = 'running' if ready else 'starting'
    elif (root / 'CONTROLLER_STARTED.json').is_file():
        status = 'inactive_without_terminal_receipt'
    else:
        status = 'prepared'
    phase = ('Waiting for the pinned Swift model download' if not admitted and state.get('status') == 'waiting_for_download'
             else 'Checking pinned model hashes' if not admitted and state.get('status') == 'validating_weights'
             else f'{arm.title()} arm · model loading' if active and not ready
             else f'{arm.title()} arm · OpenCode RLM' if active
             else terminal.get('error') or state.get('status', 'prepared'))
    hits = score.get('top2_hits')
    return dict(id='swift-qwen38-local-pair-20260913',
                title='Swift vs base Qwen3.8-27B · OpenCode pilot',
                hardware='Local RTX 3090 · Q4 GGUF', status=status, phase=phase,
                detail=(f'ARC-AGI-2 public evaluation · four smallest visible-cost tasks from disjoint30 · '
                        f'8 test outputs · c2 · 20 minutes per arm including startup · '
                        f'top 2: {hits}/8' if hits is not None else
                        'ARC-AGI-2 public evaluation · four smallest visible-cost tasks from disjoint30 · '
                        '8 test outputs · c2 · 20 minutes per arm including startup · score pending'),
                process_active=active, run_directory=str(root),
                completed_tasks=score.get('complete_tasks'), expected_tasks=plan.get('task_count'),
                official_query_count=plan.get('query_count'),
                official_top1_points=score.get('top1_hits'), official_top2_points=hits,
                arc_score=score.get('top2_rate'), score_status='host_scored_live' if score else 'unavailable',
                elapsed_seconds=max(0, time.time() - started['unix']) if active and started else score.get('elapsed_seconds'))


def _swift_gh200_job():
    root = ROOT / 'eval_out/swift_qwen38_27b_gh200_20260913_v1'
    prepared = ARCHIVE / 'swift_qwen38_27b_gh200_20260913_v1_prepared'
    if not (prepared / 'PLAN.json').is_file():
        return None
    plan = _read(prepared / 'PLAN.json')
    observed = _read(root / 'STATUS.json')
    terminal = _read(root / 'TERMINAL.json')
    observer_terminal = _read(root / 'OBSERVER_TERMINAL.json')
    score = _read(root / 'HOST_SCORE.json')
    observer = _unit('arc-swift-gh200-observer-20260913.service')
    active = _live_unit(observer)
    raw_status = observed.get('status')
    if terminal:
        status = terminal.get('status', 'failed')
    elif observer_terminal.get('remote_status') == 'inactive_without_terminal':
        status = 'infrastructure_failure'
    elif active and raw_status == 'running':
        status = 'running'
    elif active and raw_status in {'waiting_for_model', 'starting_server'}:
        status = 'queued' if raw_status == 'waiting_for_model' else 'starting'
    elif active:
        status = 'queued'
    else:
        status = 'inactive_without_terminal_receipt'
    phase = ('Pinned GGUF transfer and checksum' if raw_status == 'waiting_for_model'
             else 'Loading Swift on GH200' if raw_status == 'starting_server'
             else 'GH200 Swift OpenCode RLM' if status == 'running'
             else str(terminal.get('error') or status))
    hits = score.get('top2_hits')
    started = _read(root / 'STARTED.json')
    return dict(
        id='swift-qwen38-gh200-pilot-20260913',
        title='Swift Qwen3.8-27B · GH200 OpenCode pilot',
        hardware='GH200 · Q4 GGUF', status=status, phase=phase,
        detail=(f'ARC-AGI-2 public evaluation · same four-task, eight-output Swift panel · '
                f'c2 · 20-minute startup-inclusive clock · top 2: {hits}/8'
                if hits is not None else
                'ARC-AGI-2 public evaluation · same four-task, eight-output Swift panel · '
                'c2 · 20-minute startup-inclusive clock · host score pending'),
        process_active=active, run_directory=str(root),
        remote_run_directory=plan.get('remote_root'),
        completed_tasks=score.get('complete_tasks'), expected_tasks=plan.get('task_count'),
        official_query_count=plan.get('query_count'),
        official_top1_points=score.get('top1_hits'), official_top2_points=hits,
        arc_score=score.get('top2_rate'),
        score_status='host_scored_live' if score else 'unavailable',
        elapsed_seconds=(max(0, time.time() - started['unix'])
                         if status in {'running', 'starting'} and started else
                         terminal.get('startup_inclusive_seconds')),
    )


def _qwen38_gh200_n30_job(arm):
    run_id = f'qwen38_{arm}_gh200_opencode_n30_c16_hour_20260913_v1'
    prepared = ARCHIVE / f'{run_id}_prepared'
    if not (prepared / 'PLAN.json').is_file():
        return None
    root = ROOT / 'eval_out' / run_id
    plan = _read(prepared / 'PLAN.json')
    observed = _read(root / 'STATUS.json')
    terminal = _read(root / 'TERMINAL.json')
    observer_terminal = _read(root / 'OBSERVER_TERMINAL.json')
    score = _read(root / 'HOST_SCORE.json')
    active = _live_unit(_unit(f'arc-qwen38-{arm}-gh200-n30-observer-20260913.service'))
    raw_status = observed.get('status')
    if terminal:
        status = terminal.get('status', 'failed')
    elif observer_terminal.get('remote_status') == 'inactive_without_terminal':
        status = 'infrastructure_failure'
    elif active and raw_status == 'running':
        status = 'running'
    elif active:
        status = 'starting' if raw_status == 'starting_server' else 'queued'
    else:
        status = 'prepared'
    started = _read(root / 'STARTED.json')
    hits = score.get('top2_hits')
    label = 'Swift' if arm == 'swift' else 'Base'
    return dict(
        id=f'qwen38-{arm}-gh200-n30-20260913',
        title=f'{label} Qwen3.8-27B · GH200 OpenCode 30-task',
        hardware='GH200 · Q4 GGUF', status=status,
        phase=(f'{label} OpenCode RLM' if status == 'running' else
               str(terminal.get('error') or raw_status or status)),
        detail=(f'ARC-AGI-2 public eval · 30 tasks, 43 outputs · c16 · '
                f'one-hour startup-inclusive · top 2: {hits}/43' if hits is not None else
                'ARC-AGI-2 public eval · 30 tasks, 43 outputs · c16 · '
                'one-hour startup-inclusive · score pending'),
        process_active=active, run_directory=str(root),
        remote_run_directory=f'/lambda/nfs/east-3/arc2026-drm/runs/{run_id}',
        completed_tasks=score.get('complete_tasks'), expected_tasks=30,
        official_query_count=43, official_top1_points=score.get('top1_hits'),
        official_top2_points=hits, arc_score=score.get('top2_rate'),
        score_status='host_scored_live' if score else 'unavailable',
        elapsed_seconds=(max(0, time.time() - started['unix'])
                         if status in {'running', 'starting'} and started else
                         terminal.get('startup_inclusive_seconds')),
    )


def _build_local_research_snapshot():
    observed = datetime.now(timezone.utc).isoformat()
    jobs = []
    swift = _swift_local_pair_job()
    if swift is not None:
        jobs.append(swift)
    swift_gh200 = _swift_gh200_job()
    if swift_gh200 is not None:
        jobs.append(swift_gh200)
    for arm in ('swift', 'base'):
        job = _qwen38_gh200_n30_job(arm)
        if job is not None:
            jobs.append(job)
    vast_first_candidate = _vast_first_candidate_job()
    if vast_first_candidate is not None:
        jobs.append(vast_first_candidate)
    for run_id in ('opencode_rlm30_c16_l4_vast_20260913_v2',
                   'opencode_rlm30_c16_l4_vast_20260913'):
        matched_l4 = _vast_rlm30_c16_job(run_id)
        if matched_l4 is not None:
            jobs.append(matched_l4)
    kaggle_first_candidate = _kaggle_first_candidate_job()
    if kaggle_first_candidate is not None:
        jobs.append(kaggle_first_candidate)
    kaggle_l4_diagnostic = _kaggle_l4_diagnostic_job()
    if kaggle_l4_diagnostic is not None:
        jobs.append(kaggle_l4_diagnostic)
    early_analysis_coder3 = _local9b_early_analysis_coder3_job()
    if early_analysis_coder3 is not None:
        jobs.append(early_analysis_coder3)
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
        {
            'root': ARCHIVE / 'opencode_local9b_judge27_screen_development15_20260910_direct',
            'unit_name': 'arc-local9b-judge27-direct-seed10-pilot-20260909.service',
            'job_id': 'local9b-judge27-direct-seed10-screen',
            'variant_label': 'direct response · seed 20260910',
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
        result = dict(
            generated_utc=observed,
            jobs=jobs,
            status='ok',
            historical_refresh_pending=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        result = dict(generated_utc=observed, jobs=jobs, status='unavailable', error=str(exc))
    return result



def _fast_local_research_snapshot(previous=None):
    """Return current workload cards without scanning historical archives.

    The full historical card set can require tens of seconds on the mounted
    archive.  Keep the current provider/local cards responsive while that
    read-only work is refreshed in a daemon thread.
    """
    observed = datetime.now(timezone.utc).isoformat()
    jobs = []
    for builder in (_swift_local_pair_job, _swift_gh200_job,
                    lambda: _qwen38_gh200_n30_job('swift'),
                    lambda: _qwen38_gh200_n30_job('base'),
                    _vast_first_candidate_job, _kaggle_first_candidate_job):
        try:
            job = builder()
        except (OSError, subprocess.SubprocessError):
            job = None
        if job is not None:
            jobs.append(job)
    current_ids = {job.get('id') for job in jobs}
    if isinstance(previous, dict):
        jobs.extend(
            job for job in previous.get('jobs', [])
            if isinstance(job, dict) and job.get('id') not in current_ids
        )
    jobs.sort(key=lambda job: 0 if job.get('status') in {'running', 'starting', 'queued'} else 1)
    return dict(
        generated_utc=observed,
        jobs=jobs,
        status='ok',
        historical_refresh_pending=True,
    )


_refreshing = False


def _refresh_local_research_snapshot():
    global _cache, _cached_at, _refreshing
    try:
        result = _build_local_research_snapshot()
    except Exception as exc:  # Keep the lightweight current view available.
        with _lock:
            result = _fast_local_research_snapshot(_cache)
            result['status'] = 'historical_refresh_unavailable'
            result['error'] = str(exc)
            _cache, _cached_at = result, time.monotonic()
            _refreshing = False
        return
    result['historical_refresh_pending'] = False
    with _lock:
        _cache, _cached_at = result, time.monotonic()
        _refreshing = False


def local_research_snapshot():
    """Serve current cards promptly and refresh historical cards off-request."""
    global _cache, _cached_at, _refreshing
    with _lock:
        now = time.monotonic()
        if _cache is not None and now - _cached_at < 10:
            return _cache
        _cache = _fast_local_research_snapshot(_cache)
        _cached_at = now
        if not _refreshing:
            _refreshing = True
            try:
                threading.Thread(
                    target=_refresh_local_research_snapshot,
                    name='dashboard-local-research-refresh',
                    daemon=True,
                ).start()
            except Exception:
                _refreshing = False
        return _cache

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


def _registered_capture_launch(config_path, launch_path, *, execution_id):
    """Validate a versioned capture config and its immutable launch receipt."""
    config_path = Path(config_path)
    launch_path = Path(launch_path)
    if config_path.is_symlink() or launch_path.is_symlink():
        return False, 'Versioned capture config or launch receipt is a symlink.'
    if not config_path.is_file():
        return False, 'Versioned capture config is missing.'
    if not launch_path.is_file():
        return False, 'Versioned capture awaits its matching launch receipt.'
    launch = _read(launch_path)
    if not isinstance(launch, dict):
        return False, 'Versioned capture launch receipt is malformed.'
    argv = launch.get('argv')
    if (launch.get('schema') != 'opencode-capture-watch-launch-v1'
            or launch.get('execution_id') != execution_id
            or not isinstance(argv, list)
            or not argv
            or not all(isinstance(item, str) and item for item in argv)
            or len(argv) < 2
            or argv[-2:] != ['--config', str(config_path)]):
        return False, 'Versioned capture launch receipt does not bind its execution or argv.'
    try:
        config_sha = hashlib.sha256(config_path.read_bytes()).hexdigest()
    except OSError:
        return False, 'Versioned capture config cannot be read.'
    if launch.get('config_sha256') != config_sha:
        return False, 'Versioned capture launch receipt has a config hash mismatch.'
    return True, None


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
    # Only this explicitly registered treatment has versioned pre-inference
    # transitions. Never accept arbitrary paths or silently read v1 scores.
    v3_path = capture_root.parent / 'CONFIG.executionv3.json'
    v3_launch_path = capture_root.parent / 'WATCH_LAUNCH.executionv3.json'
    if capture_dir == EARLY_HYPOTHESIS_CAPTURE_DIR and role == 'treatment' and (
            v3_path.exists() or v3_launch_path.exists()):
        valid, detail = _registered_capture_launch(
            v3_path, v3_launch_path, execution_id='v3',
        )
        if not valid:
            result.update(capture_status='invalid_config', capture_status_detail=detail)
            return result
        config_path, execution_id = v3_path, 'v3'
    v2_path = capture_root.parent / 'CONFIG.executionv2.json'
    if (execution_id == 'v1'
            and capture_dir == EARLY_HYPOTHESIS_CAPTURE_DIR
            and role == 'treatment' and v2_path.is_file()):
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
    if execution_id in {'v2', 'v3'} and (
            status.get('execution_id') != execution_id or status.get('run_id') != expected_run_id):
        result.update(capture_status='awaiting_capture_status',
                      capture_status_detail=f'Waiting for version {execution_id[1:]} status; prior capture is not reused.')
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
