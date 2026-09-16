#!/usr/bin/env python3
"""Prepare an isolated label-blind partial-candidate salvage pilot.

The base solver is the frozen first-candidate/thinking-repair pilot.  This
preparer adds only the existing host-side early-source queue/worker/selector
chain and a bounded checkpoint/consumer treatment in the copied pair runner.
It does not contact a remote host, start a model, dispatch a controller, read
query labels, or alter a shared evaluator.
"""
from __future__ import annotations

import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

REPO = Path(__file__).resolve().parents[1]
RUNS_ROOT = Path('/media/jcole75/8T/arc2026-runs')
SOURCE_RUN_ID = 'opencode_rlm27_first_candidate_thinking_repair_halfbudget_random15_20260910'
SOURCE_ROOT = RUNS_ROOT / f'{SOURCE_RUN_ID}_prepared'
SOURCE_BUNDLE = SOURCE_ROOT / 'bundle'
RUN_ID = 'opencode_rlm27_partial_candidate_salvage_halfbudget_random15_20260910'
OUTPUT_ROOT = RUNS_ROOT / f'{RUN_ID}_prepared'
REMOTE_ROOT = '/lambda/nfs/east-3/arc2026-drm/runs'
REMOTE_OUTPUT = f'{REMOTE_ROOT}/{RUN_ID}'
REMOTE_BUNDLE = f'{REMOTE_OUTPUT}/bundle'
PREDECESSOR = f'{REMOTE_ROOT}/opencode_rlm27_first_candidate_preload_halfbudget_random15_20260910'
CONTAINER = 'arc-rlm27-partial-candidate-salvage-halfbudget-20260910'
PANEL_SHA256 = 'd4c93a58b41b057382028816c95f441bfd3c5bfe57f38bbca0ee36596e43aed0'
SEED = 20260910
TASK_COUNT = 15
QUERY_COUNT = 23
CONCURRENCY = 15
ROOT_CONTEXT = 262144
ROOT_OUTPUT = 32768
SERVER_CONTEXT = 262144
SOLVER_CUTOFF = 990.0
ACCEPTANCE_BUDGET = 1049.0468481779099
SHUTDOWN_RESERVE = 59.04684817790985
RUNNER_PATH = 'scripts/run_rlm_vision_pair.py'
EARLY_FILES = {
    'scripts/opencode_early_snapshot_queue.py': REPO / 'scripts/opencode_early_snapshot_queue.py',
    'scripts/opencode_early_answer_consumer.py': REPO / 'scripts/opencode_early_answer_consumer.py',
    'scripts/opencode_early_answer_worker.py': REPO / 'scripts/opencode_early_answer_worker.py',
    'scripts/opencode_early_submission.py': REPO / 'scripts/opencode_early_submission.py',
    'scripts/opencode_early_candidate_selection.py': REPO / 'scripts/opencode_early_candidate_selection.py',
}

class PreparationError(ValueError):
    pass

def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def sha_file(path: Path) -> str:
    return sha_bytes(path.read_bytes())

def canonical(value: Any) -> str:
    return sha_bytes(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode())

def read_json(path: Path, label: str) -> Any:
    if path.is_symlink() or not path.is_file():
        raise PreparationError(f'{label} must be a regular file: {path}')
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreparationError(f'invalid {label}: {exc}') from exc

def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

def replace_strings(value: Any, old: str, new: str) -> Any:
    if isinstance(value, str):
        return value.replace(old, new)
    if isinstance(value, list):
        return [replace_strings(item, old, new) for item in value]
    if isinstance(value, dict):
        return {key: replace_strings(item, old, new) for key, item in value.items()}
    return value

def verify_manifest(bundle: Path) -> dict[str, str]:
    if not bundle.is_dir() or bundle.is_symlink():
        raise PreparationError(f'invalid source bundle: {bundle}')
    try:
        subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=bundle, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise PreparationError(f'manifest validation failed: {getattr(exc, "stderr", None) or exc}') from exc
    entries: dict[str, str] = {}
    for line in (bundle / 'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        name = name.lstrip('*')
        if name in entries or Path(name).is_absolute() or '..' in Path(name).parts:
            raise PreparationError(f'unsafe manifest entry: {name}')
        entries[name] = digest
    return entries

def rewrite_manifest(bundle: Path) -> str:
    rows: list[str] = []
    for path in sorted(bundle.rglob('*')):
        if not path.is_file() or path.name == 'SHA256SUMS':
            continue
        if path.is_symlink() or '__pycache__' in path.parts or path.suffix == '.pyc':
            raise PreparationError(f'unsafe/cache file in bundle: {path}')
        rows.append(f'{sha_file(path)}  {path.relative_to(bundle).as_posix()}')
    data = ('\n'.join(rows) + '\n').encode()
    (bundle / 'SHA256SUMS').write_bytes(data)
    return sha_bytes(data)

def source_snapshot(bundle: Path) -> dict[str, Any]:
    files: dict[str, str] = {}
    for root in (bundle / 'scripts', bundle / 'src'):
        if root.exists():
            for path in sorted(root.rglob('*.py')):
                files[path.relative_to(bundle).as_posix()] = sha_file(path)
    return {'count': len(files), 'files': files, 'sha256': canonical(files)}

def patch_pair_runner(path: Path) -> dict[str, Any]:
    """Patch only the copied driver with a bounded, identity-owned shadow consumer."""
    original = path.read_text(encoding='utf-8')
    before = sha_bytes(original.encode())
    # Imports are deliberately standard-library only.
    old_import = 'import json\nfrom pathlib import Path\nimport subprocess\nimport time\nimport urllib.request\n'
    new_import = 'import json\nimport os\nfrom pathlib import Path\nimport signal\nimport subprocess\nimport sys\nimport time\nimport urllib.request\n'
    if original.count(old_import) != 1:
        raise PreparationError('pair runner import anchor not found exactly once')
    patched = original.replace(old_import, new_import, 1)

    anchor = '''def validate_early_source_bundle(bundle):\n    """Require the immutable producer/consumer chain when capture is enabled."""\n'''
    addition = '''def validate_candidate_salvage_shadow(plan):\n    """Validate one label-blind host-side salvage shadow arm."""\n    enabled = plan.get('candidate_salvage_shadow', False)\n    if type(enabled) is not bool:\n        raise ValueError('candidate_salvage_shadow must be a boolean')\n    if not enabled:\n        return False\n    if plan.get('early_source_capture', False):\n        raise ValueError('candidate_salvage_shadow cannot be paired with early_source_capture')\n    arms = plan.get('arms')\n    if not isinstance(arms, list) or len(arms) != 1:\n        raise ValueError('candidate_salvage_shadow requires exactly one strict solver arm')\n    if arms[0].get('early_source_prompt', False):\n        raise ValueError('candidate salvage does not enable the early-source prompt')\n    cutoff = plan.get('solver_startup_inclusive_cutoff_seconds')\n    if isinstance(cutoff, bool) or not isinstance(cutoff, (int, float)) or cutoff <= 0:\n        raise ValueError('candidate salvage requires a positive solver cutoff')\n    return True\n\n\n'''
    if patched.count(anchor) != 1:
        raise PreparationError('pair runner bundle anchor not found exactly once')
    patched = patched.replace(anchor, addition + anchor, 1)

    old_capture = """    if not plan.get('early_source_capture', False):\n        if arm.get('early_source_prompt', False):\n            raise ValueError('early_source_prompt requires early_source_capture=true')\n        return None\n    validate_early_source_capture(plan)\n"""
    new_capture = """    capture_enabled = bool(plan.get('early_source_capture', False) or\n                            plan.get('candidate_salvage_shadow', False))\n    if not capture_enabled:\n        if arm.get('early_source_prompt', False):\n            raise ValueError('early_source_prompt requires early_source_capture=true')\n        return None\n    if plan.get('candidate_salvage_shadow', False):\n        validate_candidate_salvage_shadow(plan)\n    else:\n        validate_early_source_capture(plan)\n"""
    if patched.count(old_capture) != 1:
        raise PreparationError('capture command anchor not found exactly once')
    patched = patched.replace(old_capture, new_capture, 1)

    # Insert identity-safe helper functions immediately before the initial checkpoint helper.
    helper_anchor = 'def wait_for_initial_checkpoint(consumer, checkpoint_root, output, *, sleep=time.sleep):\n'
    helpers = r'''def _proc_start_ticks(pid):
    """Return Linux process start ticks, or None if the process is gone."""
    try:
        text = Path(f'/proc/{int(pid)}/stat').read_text(encoding='utf-8')
        after_comm = text.rsplit(') ', 1)[1].split()
        return int(after_comm[19])
    except (OSError, ValueError, IndexError):
        return None


def _consumer_identity(process, command):
    """Capture a process-group identity before a signal can be sent."""
    pid = int(process.pid)
    pgid = os.getpgid(pid)
    start_ticks = _proc_start_ticks(pid)
    if start_ticks is None or pgid != pid:
        raise RuntimeError('owned consumer must be a live new-session process group')
    return {
        'pid': pid, 'pgid': pgid, 'start_ticks': start_ticks,
        'argv_sha256': hashlib.sha256(json.dumps([str(x) for x in command], separators=(',', ':')).encode()).hexdigest(),
        'argv': [str(x) for x in command],
        'identity_scope': 'one consumer process group created with start_new_session=True',
    }


def _assert_owned_consumer(process, identity):
    if int(process.pid) != int(identity['pid']):
        raise RuntimeError('consumer pid identity changed')
    current_ticks = _proc_start_ticks(process.pid)
    if current_ticks != identity['start_ticks']:
        raise RuntimeError('consumer pid was reused')
    if os.getpgid(process.pid) != int(identity['pgid']):
        raise RuntimeError('consumer process group identity changed')


def terminate_owned_consumer(process, identity, output, reason):
    """Terminate only the consumer's own process group, with a bounded wait."""
    result = {'reason': reason, 'requested_unix': time.time(), **identity}
    if process.poll() is not None:
        result.update({'status': 'already_terminal', 'exit_code': process.poll()})
        write_json(output / 'EARLY_CONSUMER_TERMINATION.json', result)
        return process.poll()
    _assert_owned_consumer(process, identity)
    os.killpg(int(identity['pgid']), signal.SIGTERM)
    try:
        exit_code = process.wait(timeout=5)
        result.update({'status': 'sigterm_reaped', 'exit_code': exit_code})
    except subprocess.TimeoutExpired:
        _assert_owned_consumer(process, identity)
        os.killpg(int(identity['pgid']), signal.SIGKILL)
        exit_code = process.wait(timeout=5)
        result.update({'status': 'sigkill_reaped', 'exit_code': exit_code})
    result['reaped_unix'] = time.time()
    write_json(output / 'EARLY_CONSUMER_TERMINATION.json', result)
    return exit_code


def _select_cutoff_snapshot(checkpoint_root, cutoff_unix):
    """Choose the latest already-durable checkpoint at or before cutoff."""
    root = Path(checkpoint_root)
    candidates = []
    for complete_path in sorted((root / 'snapshots').glob('*/COMPLETE.json')):
        if complete_path.is_symlink() or not complete_path.is_file():
            continue
        try:
            complete_bytes = complete_path.read_bytes()
            complete = json.loads(complete_bytes)
            directory = complete_path.parent
            receipt_path = directory / 'receipt.json'
            manifest_path = directory / 'manifest.json'
            submission_path = directory / 'submission.json'
            if any(path.is_symlink() or not path.is_file() for path in (receipt_path, manifest_path, submission_path)):
                continue
            receipt_bytes = receipt_path.read_bytes()
            manifest_bytes = manifest_path.read_bytes()
            submission_bytes = submission_path.read_bytes()
            receipt = json.loads(receipt_bytes)
            if (complete.get('status') != 'complete'
                    or complete.get('snapshot_id') != directory.name
                    or hashlib.sha256(receipt_bytes).hexdigest() != complete.get('receipt_sha256')
                    or hashlib.sha256(manifest_bytes).hexdigest() != complete.get('manifest_sha256')
                    or hashlib.sha256(submission_bytes).hexdigest() != complete.get('submission_sha256')
                    or receipt.get('query_labels_or_solutions_loaded') is not False
                    or receipt.get('scoring_performed') is not False):
                continue
            observed = receipt.get('observed_complete_candidates_unix')
            durable = receipt.get('submission_durable_unix')
            if any(isinstance(value, bool) or not isinstance(value, (int, float))
                   or not math.isfinite(float(value)) or float(value) > float(cutoff_unix)
                   for value in (observed, durable)):
                continue
            if (receipt_path.stat().st_mtime > float(cutoff_unix)
                    or complete_path.stat().st_mtime > float(cutoff_unix)):
                continue
            candidates.append((float(durable), float(observed), directory, receipt))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
            continue
    if not candidates:
        raise RuntimeError('no durable label-free checkpoint exists at or before cutoff')
    candidates.sort(key=lambda row: (row[0], row[1], row[2].name))
    durable, observed, directory, receipt = candidates[-1]
    return directory, receipt, durable, observed


def _strict_records_validity(path):
    """Return provenance flags for strict arm slots, including real [[0]]."""
    if not path.is_file() or path.is_symlink():
        return {}
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError):
        return {}
    rows = payload.get('records') if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        return {}
    result = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        task_id = row.get('task_id')
        index = row.get('test_index')
        if not isinstance(task_id, str) or isinstance(index, bool) or not isinstance(index, int):
            continue
        for slot, key in enumerate(('attempt_1', 'attempt_2')):
            grid = row.get(key)
            if _valid_arc_grid(grid):
                result[(task_id, index, slot)] = True
    return result


def _valid_arc_grid(value):
    """Validate a real ARC grid; [[0]] is valid when provenance says it is."""
    if not isinstance(value, list) or not value or not all(isinstance(row, list) for row in value):
        return False
    width = len(value[0])
    if width <= 0:
        return False
    return all(
        len(row) == width and all(
            isinstance(cell, int) and not isinstance(cell, bool) and 0 <= cell <= 9
            for cell in row
        )
        for row in value
    )


def _side_selection_validity(snapshot_dir, worker_root):
    """Load side-slot provenance from the selected immutable candidate files."""
    result = {}
    try:
        manifest = json.loads((snapshot_dir / 'manifest.json').read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError):
        return result
    selection = manifest.get('selection') if isinstance(manifest, dict) else None
    if not isinstance(selection, dict):
        return result
    candidate_root = Path(worker_root) / 'worker' / 'candidates'
    for task_id, row in selection.items():
        if not isinstance(row, dict):
            continue
        selected = row.get('selected_candidate_ids')
        if not isinstance(selected, list):
            continue
        for slot, candidate_id in enumerate(selected[:2]):
            if not isinstance(candidate_id, str) or '/' in candidate_id or '\\' in candidate_id:
                continue
            path = candidate_root / str(task_id) / f'{candidate_id}.candidate.json'
            try:
                candidate = json.loads(path.read_text(encoding='utf-8'))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError):
                continue
            predictions = candidate.get('predictions') if isinstance(candidate, dict) else None
            if not isinstance(predictions, list):
                continue
            for prediction in predictions:
                if not isinstance(prediction, dict):
                    continue
                index = prediction.get('test_index')
                grid = prediction.get('grid')
                if isinstance(index, int) and not isinstance(index, bool) and _valid_arc_grid(grid):
                    result[(str(task_id), index, slot)] = grid
    return result


def freeze_candidate_checkpoint(plan, capture_commands, bundle, output, started, *, reason, cutoff_unix=None):
    """Derive a combined view from an already-durable cutoff-safe snapshot."""
    if cutoff_unix is None:
        cutoff_unix = float(started) + float(plan['solver_startup_inclusive_cutoff_seconds'])
    try:
        snapshot_dir, receipt, durable, observed = _select_cutoff_snapshot(
            capture_commands['checkpoint_root'], float(cutoff_unix)
        )
        from scripts.opencode_early_answer_worker import publish_immutable
        side_path = snapshot_dir / 'submission.json'
        side = json.loads(side_path.read_text(encoding='utf-8'))
        main_path = output / 'pilot' / 'submission.json'
        main = json.loads(main_path.read_text(encoding='utf-8')) if main_path.is_file() else {}
        strict_validity = _strict_records_validity(output / 'pilot' / 'records.json')
        side_validity = _side_selection_validity(snapshot_dir, capture_commands['worker_root'])

        def grid_key(value):
            return json.dumps(value, sort_keys=True, separators=(',', ':'))

        def strict_grid(task_id, index, slot, value):
            if not _valid_arc_grid(value):
                return None
            if value == [[0]] and (task_id, index, slot) not in strict_validity:
                return None
            return value

        def side_grid(task_id, index, slot, value):
            proven = side_validity.get((task_id, index, slot))
            if proven is not None:
                return [list(row) for row in proven]
            if _valid_arc_grid(value) and value != [[0]]:
                return value
            return None

        combined = {}
        for task_id, side_items in side.items():
            main_items = main.get(task_id, []) if isinstance(main, dict) else []
            out_items = []
            for index, side_item in enumerate(side_items):
                strict_item = main_items[index] if index < len(main_items) and isinstance(main_items[index], dict) else {}
                strict1 = strict_grid(task_id, index, 0, strict_item.get('attempt_1'))
                strict2 = strict_grid(task_id, index, 1, strict_item.get('attempt_2'))
                side1_value = side_item.get('attempt_1') if isinstance(side_item, dict) else None
                side2_value = side_item.get('attempt_2') if isinstance(side_item, dict) else None
                side1 = side_grid(task_id, index, 0, side1_value)
                side2 = side_grid(task_id, index, 1, side2_value)
                chosen = []
                if strict1 is not None:
                    chosen.append(strict1)
                    if strict2 is not None and grid_key(strict2) != grid_key(strict1):
                        chosen.append(strict2)
                    for candidate in (side1, side2):
                        if len(chosen) >= 2:
                            break
                        if candidate is not None and all(grid_key(candidate) != grid_key(existing) for existing in chosen):
                            chosen.append(candidate)
                else:
                    for candidate in (side1, side2):
                        if candidate is not None and all(grid_key(candidate) != grid_key(existing) for existing in chosen):
                            chosen.append(candidate)
                        if len(chosen) >= 2:
                            break
                out_items.append({
                    'attempt_1': chosen[0] if chosen else [[0]],
                    'attempt_2': chosen[1] if len(chosen) > 1 else [[0]],
                })
            combined[task_id] = out_items
        combined_bytes = json.dumps(combined, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
        combined_path = snapshot_dir / 'combined_submission.json'
        publish_immutable(combined_path, combined_bytes)
        combined_info = {
            'path': str(combined_path.resolve()),
            'sha256': hashlib.sha256(combined_bytes).hexdigest(),
            'policy': 'strict-main-attempt1-preserved; strict-distinct-attempt2-preserved; missing-or-duplicate-second-slot-filled-by-training-ranked-side-top2; side-top2-when-strict-attempt1-missing',
            'strict_records_path': str((output / 'pilot' / 'records.json').resolve()),
            'side_selection_manifest': str((snapshot_dir / 'manifest.json').resolve()),
            'query_labels_or_solutions_loaded': False, 'scoring_performed': False,
        }
        value = {
            'status': 'frozen', 'reason': reason,
            'freeze_cutoff_seconds': float(cutoff_unix - float(started)),
            'freeze_cutoff_unix': float(cutoff_unix),
            'source_snapshot_id': snapshot_dir.name,
            'source_snapshot_submission_durable_unix': durable,
            'source_snapshot_observed_complete_candidates_unix': observed,
            'source_snapshot_complete_mtime': (snapshot_dir / 'COMPLETE.json').stat().st_mtime,
            'observed_unix': time.time(), 'startup_inclusive_seconds': time.time() - float(started),
            'late_outputs_censored_after_cutoff': True,
            'query_labels_or_solutions_loaded': False, 'scoring_performed': False,
            'receipt': receipt, 'combined_submission': combined_info,
        }
    except Exception as exc:
        value = {
            'status': 'freeze_error', 'reason': reason,
            'freeze_cutoff_seconds': float(cutoff_unix - float(started)),
            'freeze_cutoff_unix': float(cutoff_unix),
            'observed_unix': time.time(), 'error': str(exc)[:1000],
            'late_outputs_censored_after_cutoff': True,
            'query_labels_or_solutions_loaded': False, 'scoring_performed': False,
        }
        write_json(output / 'EARLY_CUTOFF_CHECKPOINT.json', value)
        raise
    write_json(output / 'EARLY_CUTOFF_CHECKPOINT.json', value)
    return value


'''
    if patched.count(helper_anchor) != 1:
        raise PreparationError('checkpoint helper anchor not found exactly once')
    patched = patched.replace(helper_anchor, helpers + helper_anchor, 1)

    # Replace health loop with a bounded cutoff-aware version.
    old_health_start = '''def wait_for_generation_health(process, base, output, *, consumer=None, probe=None,\n                               clock=time.time, sleep=time.sleep):\n'''
    new_health_start = '''def wait_for_generation_health(process, base, output, *, consumer=None, probe=None,\n                               clock=time.time, sleep=time.sleep, consumer_state=None,\n                               consumer_cutoff_unix=None, on_consumer_cutoff=None):\n'''
    if patched.count(old_health_start) != 1:
        raise PreparationError('health function anchor not found exactly once')
    patched = patched.replace(old_health_start, new_health_start, 1)
    old_health_doc = '''    A consumer that exits before the generation terminal marker is an\n    infrastructure failure: fail visibly while preserving the source and\n    worker records already written by that consumer.\n    """\n    if probe is None:\n        probe = model_health\n    while process.poll() is None:\n        consumer_observation = None\n        if consumer is not None:\n'''
    new_health_doc = '''    A consumer that exits before the generation terminal marker is an\n    infrastructure failure, except for the explicit startup-inclusive cutoff.\n    At cutoff the consumer group is terminated and its durable checkpoint is\n    frozen; producer records after that point remain censored.\n    """\n    if probe is None:\n        probe = model_health\n    if consumer_state is None:\n        consumer_state = {'active_consumer': consumer, 'cutoff_frozen': False}\n    elif 'active_consumer' not in consumer_state:\n        consumer_state['active_consumer'] = consumer\n    while process.poll() is None:\n        active_consumer = consumer_state.get('active_consumer')\n        now = clock()\n        if (active_consumer is not None and consumer_cutoff_unix is not None\n                and now >= consumer_cutoff_unix and not consumer_state.get('cutoff_frozen')):\n            if on_consumer_cutoff is None:\n                raise RuntimeError('consumer cutoff reached without an owner callback')\n            on_consumer_cutoff()\n            consumer_state['cutoff_frozen'] = True\n            consumer_state['active_consumer'] = None\n            active_consumer = None\n        consumer_observation = None\n        if active_consumer is not None:\n'''
    if patched.count(old_health_doc) != 1:
        raise PreparationError('health loop anchor not found exactly once')
    patched = patched.replace(old_health_doc, new_health_doc, 1)
    patched = patched.replace('''                consumer_exit = consumer.poll()\n''', '''                consumer_exit = active_consumer.poll()\n''', 1)
    patched = patched.replace('''        sleep(5)\n    result = process.poll()\n''', '''        delay = 5\n        active_consumer = consumer_state.get('active_consumer')\n        if active_consumer is not None and consumer_cutoff_unix is not None:\n            delay = min(delay, max(0, consumer_cutoff_unix - clock()))\n        sleep(delay)\n    result = process.poll()\n''', 1)

    # Replace generation capture function wholesale between its definition and model_health.
    start = patched.index('def run_generation_with_capture(')
    end = patched.index('\ndef model_health(', start)
    replacement = r'''def run_generation_with_capture(command, env, log, output, base, consumer, *,
                                bundle, plan, started, consumer_identity=None,
                                capture_commands=None, popen=None, probe=None,
                                sleep=time.sleep):
    """Run strict generation while bounding the label-blind shadow consumer."""
    if popen is None:
        popen = subprocess.Popen
    process = popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    state = {'active_consumer': consumer, 'cutoff_frozen': False, 'consumer_exit_code': None}

    def on_cutoff():
        if consumer_identity is None or capture_commands is None:
            raise RuntimeError('candidate salvage cutoff lacks consumer identity')
        exit_code = terminate_owned_consumer(
            consumer, consumer_identity, output, 'startup_inclusive_solver_cutoff'
        )
        state['consumer_exit_code'] = exit_code
        freeze_candidate_checkpoint(
            plan, capture_commands, bundle, output, started,
            reason='startup_inclusive_solver_cutoff',
        )
        capture_commands['cutoff_frozen'] = True
        write_json(output / 'EARLY_CAPTURE_STATUS.json', {
            'status': 'cutoff_frozen', 'consumer_exit_code': exit_code,
            'observed_unix': time.time(),
            'freeze_cutoff_seconds': float(plan['solver_startup_inclusive_cutoff_seconds']),
            'late_outputs_censored_after_cutoff': True,
            'query_labels_or_solutions_loaded': False, 'scoring_performed': False,
        })

    try:
        generation_exit = wait_for_generation_health(
            process, base, output, consumer=consumer, probe=probe, sleep=sleep,
            consumer_state=state,
            consumer_cutoff_unix=started + float(plan['solver_startup_inclusive_cutoff_seconds']),
            on_consumer_cutoff=on_cutoff,
        )
        (output / 'GENERATION_EXIT_CODE').write_text(str(generation_exit))
        (output / 'GENERATION_FROZEN').write_text(str(time.time()))
        (output / 'GENERATION_TERMINAL').write_text(str(time.time()))
        active = state.get('active_consumer')
        cutoff_unix = started + float(plan['solver_startup_inclusive_cutoff_seconds'])
        while active is not None and active.poll() is None:
            remaining = cutoff_unix - time.time()
            if remaining <= 0:
                on_cutoff()
                state['cutoff_frozen'] = True
                state['active_consumer'] = None
                active = None
                break
            try:
                active.wait(timeout=min(1.0, remaining))
            except subprocess.TimeoutExpired:
                continue
        if not state.get('cutoff_frozen'):
            state['consumer_exit_code'] = consumer.poll()
            # The natural-terminal path also receives a cutoff-filtered final
            # pure side-channel and combined snapshot.  This keeps the live
            # final state comparable to a cutoff freeze without admitting any
            # marker published after the absolute deadline.
            final_checkpoint = freeze_candidate_checkpoint(
                plan, capture_commands, bundle, output, started,
                reason='generation_terminal_before_cutoff', cutoff_unix=cutoff_unix,
            )
            capture_commands['final_checkpoint'] = final_checkpoint
            write_json(output / 'EARLY_CAPTURE_STATUS.json', {
                'status': 'drained', 'consumer_exit_code': state['consumer_exit_code'],
                'observed_unix': time.time(), 'late_outputs_censored_after_cutoff': True,
                'freeze_cutoff_unix': cutoff_unix,
                'query_labels_or_solutions_loaded': False, 'scoring_performed': False,
            })
        # A deliberate cutoff is an expected shadow termination, so the main
        # strict run remains judged solely by its generation exit code.
        return process, generation_exit, None if state.get('cutoff_frozen') else state['consumer_exit_code']
    except BaseException:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        raise

'''
    patched = patched[:start] + replacement + patched[end:]

    # Main validation and capture state.
    patched = patched.replace(
        "    early_source_capture = validate_early_source_capture(plan)\n    if early_source_capture:\n        validate_early_source_bundle(bundle)\n",
        "    early_source_capture = validate_early_source_capture(plan)\n    candidate_salvage_shadow = validate_candidate_salvage_shadow(plan)\n    capture_enabled = early_source_capture or candidate_salvage_shadow\n    if capture_enabled:\n        validate_early_source_bundle(bundle)\n",
        1,
    )
    old_restriction = """        if plan.get('shared_task_slots') is not None or early_source_capture:\n            raise ValueError('Matched public evaluation requires isolated sequential arms')\n"""
    new_restriction = """        if plan.get('shared_task_slots') is not None or (early_source_capture and not candidate_salvage_shadow):\n            raise ValueError('Matched public evaluation requires isolated sequential arms')\n"""
    if patched.count(old_restriction) != 1:
        raise PreparationError('public restriction anchor not found exactly once')
    patched = patched.replace(old_restriction, new_restriction, 1)
    # Charge the shadow consumer against the controller's root STARTED clock,
    # which is the same startup-inclusive budget used by the outer wrapper.
    root_started_anchor = "    (root / 'STARTED').write_text(str(time.time()))\n    try:\n"
    root_started_replacement = "    (root / 'STARTED').write_text(str(time.time()))\n    root_started = float((root / 'STARTED').read_text().strip())\n    try:\n"
    if patched.count(root_started_anchor) != 1:
        raise PreparationError('root STARTED anchor not found exactly once')
    patched = patched.replace(root_started_anchor, root_started_replacement, 1)
    patched = patched.replace(
        "            capture_commands = early_source_capture_commands(\n                plan, arm, folder, bundle, started\n            )\n",
        "            capture_commands = early_source_capture_commands(\n                plan, arm, folder, bundle, root_started\n            )\n",
        1,
    )
    # Popen consumer gets a new session and a durable identity receipt.
    old_popen = """                    consumer = subprocess.Popen(\n                        capture_commands['consumer'], cwd=bundle, env=env,\n                        stdout=(folder / 'early_consumer.log').open('w'),\n                        stderr=subprocess.STDOUT,\n                    )\n"""
    new_popen = """                    consumer = subprocess.Popen(\n                        capture_commands['consumer'], cwd=bundle, env=env,\n                        stdout=(folder / 'early_consumer.log').open('w'),\n                        stderr=subprocess.STDOUT, start_new_session=True,\n                    )\n                    consumer_identity = _consumer_identity(consumer, capture_commands['consumer'])\n                    write_json(folder / 'EARLY_CONSUMER_IDENTITY.json', consumer_identity)\n"""
    if patched.count(old_popen) != 1:
        raise PreparationError('consumer Popen anchor not found exactly once')
    patched = patched.replace(old_popen, new_popen, 1)
    # Initialize identity variable per arm.
    patched = patched.replace("            consumer = None\n            generation = None\n", "            consumer = None\n            consumer_identity = None\n            generation = None\n", 1)
    # Replace capture run call.
    old_call = """                        generation, generation_exit, consumer_exit = run_generation_with_capture(\n                            run, env, log, folder, base, consumer, sleep=time.sleep\n                        )\n"""
    new_call = """                        generation, generation_exit, consumer_exit = run_generation_with_capture(\n                            run, env, log, folder, base, consumer, bundle=bundle, plan=plan,\n                            started=root_started, consumer_identity=consumer_identity,\n                            capture_commands=capture_commands, sleep=time.sleep\n                        )\n"""
    if patched.count(old_call) != 1:
        raise PreparationError('capture call anchor not found exactly once')
    patched = patched.replace(old_call, new_call, 1)
    # Distinguish salvage metadata in early_source_commands.
    patched = patched.replace("                        'early_source_capture': True,\n", "                        'early_source_capture': bool(early_source_capture),\n                        'candidate_salvage_shadow': bool(candidate_salvage_shadow),\n", 1)
    patched = patched.replace("                                  'early_source_capture': True})\n", "                                  'early_source_capture': bool(early_source_capture),\n                                  'candidate_salvage_shadow': bool(candidate_salvage_shadow),\n                                  'cutoff_frozen': bool(capture_commands.get('cutoff_frozen', False))})\n", 1)
    # Cleanup: never wait unbounded for a shadow consumer after terminal.
    old_finally = """                if consumer is not None and consumer.poll() is None:\n                    if (folder / 'GENERATION_TERMINAL').is_file() and generation_started:\n                        # Preserve the terminal drain even when a later status\n                        # assertion fails. There is no arbitrary CPU deadline.\n                        consumer.wait()\n                    else:\n                        consumer.terminate()\n                        try:\n                            consumer.wait(timeout=10)\n                        except subprocess.TimeoutExpired:\n                            consumer.kill()\n                            consumer.wait()\n"""
    new_finally = """                if consumer is not None and consumer.poll() is None:\n                    if consumer_identity is None:\n                        consumer.terminate()\n                        try:\n                            consumer.wait(timeout=5)\n                        except subprocess.TimeoutExpired:\n                            consumer.kill(); consumer.wait(timeout=5)\n                    else:\n                        terminate_owned_consumer(\n                            consumer, consumer_identity, folder, 'arm_finally_cleanup'\n                        )\n"""
    if patched.count(old_finally) != 1:
        raise PreparationError('consumer cleanup anchor not found exactly once')
    patched = patched.replace(old_finally, new_finally, 1)
    ast.parse(patched, filename=str(path))
    path.write_text(patched, encoding='utf-8')
    return {
        'path': RUNNER_PATH,
        'before_sha256': before,
        'after_sha256': sha_file(path),
        'delta': 'single strict first-candidate arm plus label-blind host salvage shadow; consumer process group bounded at 990-second startup-inclusive cutoff',
    }


def patch_submission_module(path: Path) -> dict[str, Any]:
    """Add a cutoff filter to the copied host-only publisher."""
    original = path.read_text(encoding='utf-8')
    before = sha_bytes(original.encode())
    old_sig = """def publish_submission(*, worker_root: Path, output_root: Path,
                       challenges_path: Path, run_id: str, run_started_unix: float):
"""
    new_sig = """def publish_submission(*, worker_root: Path, output_root: Path,
                       challenges_path: Path, run_id: str, run_started_unix: float,
                       cutoff_unix: float | None = None):
"""
    if original.count(old_sig) != 1:
        raise PreparationError('publisher signature anchor not found exactly once')
    patched = original.replace(old_sig, new_sig, 1)
    old_validation = """    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id is required")
    challenge_bytes, challenges = _read(challenges_path)
"""
    new_validation = """    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id is required")
    if cutoff_unix is not None:
        if (isinstance(cutoff_unix, bool) or not math.isfinite(float(cutoff_unix))
                or float(cutoff_unix) < float(run_started_unix)):
            raise ValueError("cutoff_unix must be finite and no earlier than run_started_unix")
        cutoff_unix = float(cutoff_unix)
    challenge_bytes, challenges = _read(challenges_path)
"""
    if patched.count(old_validation) != 1:
        raise PreparationError('publisher validation anchor not found exactly once')
    patched = patched.replace(old_validation, new_validation, 1)
    old_call = """        return _publish_locked(worker_root, output_root, challenges, challenge_sha,
                               run_id, float(run_started_unix))
"""
    new_call = """        return _publish_locked(worker_root, output_root, challenges, challenge_sha,
                               run_id, float(run_started_unix), cutoff_unix=cutoff_unix)
"""
    if patched.count(old_call) != 1:
        raise PreparationError('publisher call anchor not found exactly once')
    patched = patched.replace(old_call, new_call, 1)
    old_locked = """def _publish_locked(worker_root, output_root, challenges, challenge_sha, run_id, run_started):  # noqa: PLR0912
    grouped = {task_id: [] for task_id in challenges}
    evidence = []
"""
    new_locked = """def _publish_locked(worker_root, output_root, challenges, challenge_sha, run_id, run_started, *, cutoff_unix=None):  # noqa: PLR0912
    grouped = {task_id: [] for task_id in challenges}
    evidence = []
    excluded_after_cutoff = 0
"""
    if patched.count(old_locked) != 1:
        raise PreparationError('publisher locked anchor not found exactly once')
    patched = patched.replace(old_locked, new_locked, 1)
    old_marker = """        marker_bytes, marker = _read(marker_path)
        if (marker.get("schema_version") != "opencode-early-answer-complete-v1"
"""
    new_marker = """        marker_bytes, marker = _read(marker_path)
        # COMPLETE.json is published after the candidate and receipt.  Its
        # immutable published_unix is the safe durable boundary for accepting
        # a candidate at an absolute solver cutoff. Missing or malformed
        # timestamps fail closed by excluding the candidate.
        if cutoff_unix is not None:
            marker_published = marker.get("published_unix")
            if (isinstance(marker_published, bool)
                    or not isinstance(marker_published, (int, float))
                    or not math.isfinite(float(marker_published))
                    or float(marker_published) > cutoff_unix):
                excluded_after_cutoff += 1
                continue
        if (marker.get("schema_version") != "opencode-early-answer-complete-v1"
"""
    if patched.count(old_marker) != 1:
        raise PreparationError('publisher marker anchor not found exactly once')
    patched = patched.replace(old_marker, new_marker, 1)
    old_state = """             "selection_uses_query_labels": False,
             "expected_tasks": len(challenges),
             "expected_queries": sum(len(t["test"]) for t in challenges.values()),
             "available_queries": available_queries}
"""
    new_state = """             "selection_uses_query_labels": False,
             "expected_tasks": len(challenges),
             "expected_queries": sum(len(t["test"]) for t in challenges.values()),
             "available_queries": available_queries,
             "cutoff_filter_applied": cutoff_unix is not None,
             "cutoff_unix": cutoff_unix,
             "excluded_candidates_after_cutoff": excluded_after_cutoff}
"""
    if patched.count(old_state) != 1:
        raise PreparationError('publisher state anchor not found exactly once')
    patched = patched.replace(old_state, new_state, 1)
    old_receipt = """                   "query_labels_or_solutions_loaded": False,
                   "scoring_performed": False}
"""
    new_receipt = """                   "query_labels_or_solutions_loaded": False,
                   "scoring_performed": False,
                   "cutoff_filter_applied": cutoff_unix is not None,
                   "cutoff_unix": cutoff_unix,
                   "excluded_candidates_after_cutoff": excluded_after_cutoff}
"""
    if patched.count(old_receipt) != 1:
        raise PreparationError('publisher receipt anchor not found exactly once')
    patched = patched.replace(old_receipt, new_receipt, 1)
    old_cli = """    parser.add_argument("--run-started-unix", type=float, required=True)
    args = parser.parse_args()
"""
    new_cli = """    parser.add_argument("--run-started-unix", type=float, required=True)
    parser.add_argument("--cutoff-unix", type=float, default=None,
                        help="absolute cutoff; candidates whose COMPLETE marker is later are excluded")
    args = parser.parse_args()
"""
    if patched.count(old_cli) != 1:
        raise PreparationError('publisher CLI anchor not found exactly once')
    patched = patched.replace(old_cli, new_cli, 1)
    old_main_call = """        run_id=args.run_id, run_started_unix=args.run_started_unix), sort_keys=True))
"""
    new_main_call = """        run_id=args.run_id, run_started_unix=args.run_started_unix,
        cutoff_unix=args.cutoff_unix), sort_keys=True))
"""
    if patched.count(old_main_call) != 1:
        raise PreparationError('publisher main call anchor not found exactly once')
    patched = patched.replace(old_main_call, new_main_call, 1)
    ast.parse(patched, filename=str(path))
    path.write_text(patched, encoding='utf-8')
    return {'path': 'scripts/opencode_early_submission.py', 'before_sha256': before,
            'after_sha256': sha_file(path),
            'delta': 'absolute COMPLETE marker cutoff filter with excluded-candidate receipt fields'}

def update_plan(plan: dict[str, Any], source_plan_sha: str, source_manifest_sha: str, runner_patch: dict[str, Any], snapshot: dict[str, Any]) -> dict[str, Any]:
    plan = replace_strings(plan, SOURCE_RUN_ID, RUN_ID)
    plan.update({
        'run_id': RUN_ID, 'experiment': RUN_ID, 'container': CONTAINER,
        'remote_bundle': REMOTE_BUNDLE, 'remote_output': REMOTE_OUTPUT,
        'prepared_artifact_root': str(OUTPUT_ROOT),
        'dispatch_status': 'prepared_not_dispatched', 'status_at_freeze': 'prepared_not_dispatched',
        'purpose': 'First-candidate/thinking-repair strict RLM control with a label-blind host-side partial-candidate salvage shadow; strict solver output and budget are unchanged.',
        'source_control_bundle': str(SOURCE_BUNDLE), 'source_control_plan_sha256': source_plan_sha,
        'source_control_manifest_sha256': source_manifest_sha,
        'dispatch_source_manifest_sha256': source_manifest_sha,
        'frozen_source_manifest_sha256': source_manifest_sha,
        'candidate_salvage_shadow': True,
        'candidate_salvage_policy': {
            'producer': 'frozen solver emits immutable source snapshots only',
            'worker': 'existing host worker executes training and label-free test inputs in isolated sandbox',
            'selection': 'training exact-pair then cell-fit ranking with distinct-source top2; no query labels',
            'strict_main_submission_unchanged': True,
            'checkpoint_root': 'text/early_checkpoints',
            'cutoff_seconds': SOLVER_CUTOFF,
            'late_outputs': 'censored and excluded from alternate checkpoint',
            'global_budget_includes_consumer': True,
        },
        'early_source_capture': False,
        'early_source_capture_status': 'single-arm salvage shadow, no prompted-pair treatment',
        'query_labels_deployed': False, 'query_outputs_available': False,
        'query_outputs_on_remote': False, 'query_solution_file_read': False,
        'query_execution_by_host_worker': True, 'scoring_performed': False,
        'official_score_claimed': False,
        'solver_startup_inclusive_cutoff_seconds': SOLVER_CUTOFF,
        'external_budget_seconds': SOLVER_CUTOFF,
        'startup_inclusive_budget_seconds': ACCEPTANCE_BUDGET,
        'shutdown_records_reserve_seconds': SHUTDOWN_RESERVE,
        'cutoff_submission_semantics': 'strict solver uses its normal cutoff submission; salvage checkpoint is immutable host-observed state frozen at the 990-second startup-inclusive cutoff, with late worker outputs censored',
        'matched_pair_id': f'{SOURCE_RUN_ID}_partial_salvage_shadow',
        'matched_control_run_id': SOURCE_RUN_ID,
        'matched_treatment_run_id': RUN_ID,
        'matched_pair_role': 'shadow_treatment',
        'historical_match_status': 'isolated_side_channel_followup',
        'source_snapshot': snapshot, 'source_snapshot_sha256': snapshot['sha256'],
        'driver_patch': {
            **(plan.get('driver_patch') if isinstance(plan.get('driver_patch'), dict) else {}),
            'path': RUNNER_PATH, 'changes': ['preserve strict first-candidate/thinking-repair generation', 'add existing label-blind queue/worker/selector shadow', 'identity-safe consumer process-group cutoff and immutable checkpoint'],
            'treatment_sha256': runner_patch['after_sha256'],
        },
        'source_ancestry': {
            **(plan.get('source_ancestry') if isinstance(plan.get('source_ancestry'), dict) else {}),
            'prepared_from_bundle': str(SOURCE_BUNDLE), 'prepared_from_run_id': SOURCE_RUN_ID,
            'prepared_from_plan_sha256': source_plan_sha, 'prepared_from_manifest_sha256': source_manifest_sha,
            'followup_treatment': 'host-side partial candidate salvage shadow; strict first-candidate solver unchanged',
        },
        'comparison_limits': [
            'The strict solver arm is inherited byte-for-byte from the frozen first-candidate/thinking-repair pilot except for copied-driver capture wiring.',
            'Host workers may execute only sanitized training and label-free test inputs; query solutions, labels, scores, and model feedback are unavailable.',
            'Alternate state is frozen at the 990-second startup-inclusive cutoff; late source/worker outputs are retained only as censored audit artifacts.',
            'The extra worker and publication time is inside the same outer budget and is not free throughput.',
        ],
    })
    # Keep the explicit predecessor gate but point it to the latest first-candidate seed09 route.
    for key in ('predecessor', 'predecessor_summary_path'):
        pass
    plan['predecessor'] = PREDECESSOR
    plan['predecessor_summary_path'] = f'{PREDECESSOR}/TERMINAL'
    plan['predecessor_success_marker'] = 'TERMINAL'
    plan['predecessor_failure_policy'] = 'continue_independent_after_terminal'
    plan['predecessor_terminal_marker'] = 'TERMINAL'
    plan['predecessor_assignment'] = 'wait for the first-candidate seed09 predecessor TERMINAL marker; admit independently after terminal'
    plan['predecessor_assignment_note'] = 'This shadow follows the first-candidate/thinking-repair architecture and does not require a predecessor score gate.'
    contract = plan.get('predecessor_contract')
    if isinstance(contract, dict):
        contract.update({'schema': 'opencode-rlm-halfbudget-predecessor-gate-v1', 'path': PREDECESSOR, 'summary_path': f'{PREDECESSOR}/TERMINAL', 'success_marker': 'TERMINAL', 'terminal_marker': 'TERMINAL', 'failure_policy': 'continue_independent_after_terminal', 'operational_gate': 'terminal_only_independent', 'require_no_failed_marker': False, 'require_empty_gpu_after_gate': True})
    return plan

def update_commands(commands: dict[str, Any], plan: dict[str, Any], argv: list[str]) -> dict[str, Any]:
    commands = replace_strings(commands, SOURCE_RUN_ID, RUN_ID)
    commands.update({
        'run_id': RUN_ID, 'matched_pair_id': plan['matched_pair_id'], 'matched_pair_role': 'shadow_treatment',
        'remote_bundle': REMOTE_BUNDLE, 'remote_output': REMOTE_OUTPUT,
        'predecessor': PREDECESSOR, 'predecessor_success_marker': 'TERMINAL',
        'predecessor_failure_policy': 'continue_independent_after_terminal', 'predecessor_terminal_marker': 'TERMINAL',
        'generated_by': Path(__file__).name, 'dispatch_status': 'prepared_not_dispatched',
        'candidate_salvage_shadow': True, 'early_source_capture': False,
        'max_unmodified_solver_steps': plan.get('max_unmodified_solver_steps'),
        'no_write_rescue_disable_thinking': plan.get('no_write_rescue_disable_thinking'),
        'solver_startup_inclusive_cutoff_seconds': SOLVER_CUTOFF,
        'startup_inclusive_budget_seconds': ACCEPTANCE_BUDGET,
        'external_budget_seconds': SOLVER_CUTOFF,
        'argv': argv, 'argv_sha256': canonical(argv),
    })
    parser = commands.get('parser_receipt') if isinstance(commands.get('parser_receipt'), dict) else {}
    parser['argv'] = argv; parser['argv_sha256'] = canonical(argv)
    parser['parser'] = {**parser.get('parser', {}), 'concurrency': CONCURRENCY, 'context_size': ROOT_CONTEXT, 'output_limit': ROOT_OUTPUT, 'solver_startup_inclusive_cutoff_seconds': SOLVER_CUTOFF, 'candidate_salvage_shadow': True, 'query_labels_deployed': False, 'query_solution_file_read': False}
    commands['parser_receipt'] = parser
    return commands

def update_budget(policy: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    policy = replace_strings(policy, SOURCE_RUN_ID, RUN_ID)
    policy.update({
        'run_id': RUN_ID, 'source_run_id': SOURCE_RUN_ID,
        'acceptance_budget_seconds': ACCEPTANCE_BUDGET, 'solver_startup_inclusive_cutoff_seconds': SOLVER_CUTOFF,
        'shutdown_records_reserve_seconds': SHUTDOWN_RESERVE, 'candidate_salvage_shadow': True,
        'global_budget_includes_consumer_and_cleanup': True,
        'alternate_checkpoint_freeze_seconds': SOLVER_CUTOFF,
        'late_outputs_policy': 'censored_after_cutoff', 'query_labels_deployed': False,
        'treatment': 'strict first-candidate/thinking-repair arm plus label-blind host-side partial candidate salvage shadow',
    })
    return policy

def update_server(plan: dict[str, Any]) -> dict[str, Any]:
    controller = [str(plan['python']), '-u', f'{REMOTE_BUNDLE}/scripts/run_rlm_halfbudget_controller.py', '--bundle', REMOTE_BUNDLE]
    return {
        'schema': 'opencode-rlm27-partial-candidate-salvage-halfbudget-server-command-v1',
        'run_id': RUN_ID, 'remote_bundle': REMOTE_BUNDLE, 'remote_output': REMOTE_OUTPUT,
        'container': CONTAINER, 'controller_argv': controller + ['--run'], 'validate_argv': controller, 'launch_argv': controller + ['--run'],
        'prepared_not_dispatched': True, 'predecessor': PREDECESSOR, 'predecessor_success_marker': 'TERMINAL',
        'predecessor_failure_policy': 'continue_independent_after_terminal', 'solver_startup_inclusive_cutoff_seconds': SOLVER_CUTOFF,
        'startup_inclusive_budget_seconds': ACCEPTANCE_BUDGET, 'shutdown_records_reserve_seconds': SHUTDOWN_RESERVE,
        'candidate_salvage_shadow': True, 'global_budget_includes_consumer_and_cleanup': True,
        'alternate_checkpoint_freeze_seconds': SOLVER_CUTOFF, 'late_outputs_policy': 'censored_after_cutoff',
        'query_labels_deployed': False, 'query_solution_file_read': False, 'gpu_action': False, 'queue_action': False,
    }

def changed_paths(source: Path, destination: Path) -> list[str]:
    def collect(root: Path) -> dict[str, Path]:
        return {p.relative_to(root).as_posix(): p for p in root.rglob('*') if p.is_file() and p.name != 'SHA256SUMS' and '__pycache__' not in p.parts and p.suffix != '.pyc'}
    a, b = collect(source), collect(destination)
    return [rel for rel in sorted(set(a) | set(b)) if rel not in a or rel not in b or a[rel].read_bytes() != b[rel].read_bytes()]

def build() -> dict[str, Any]:
    if not SOURCE_BUNDLE.is_dir():
        raise PreparationError(f'missing frozen first-candidate source: {SOURCE_BUNDLE}')
    if OUTPUT_ROOT.exists():
        raise PreparationError(f'refusing to overwrite existing preparation: {OUTPUT_ROOT}')
    source_entries = verify_manifest(SOURCE_BUNDLE)
    source_manifest_sha = sha_file(SOURCE_BUNDLE / 'SHA256SUMS')
    source_plan = read_json(SOURCE_BUNDLE / 'PLAN.json', 'source PLAN.json')
    if source_plan.get('run_id') != SOURCE_RUN_ID:
        raise PreparationError('source plan is not the frozen first-candidate seed10 run')
    for key, expected in {'seed': SEED, 'challenge_sha256': PANEL_SHA256, 'task_count': TASK_COUNT, 'query_count': QUERY_COUNT, 'concurrency': CONCURRENCY, 'root_context_size': ROOT_CONTEXT, 'root_output_limit': ROOT_OUTPUT, 'server_context_limit': SERVER_CONTEXT, 'solver_startup_inclusive_cutoff_seconds': SOLVER_CUTOFF, 'teacher_stage': False, 'solver_tool_first': True}.items():
        if source_plan.get(key) != expected:
            raise PreparationError(f'source setting {key}={source_plan.get(key)!r}, expected {expected!r}')
    if source_plan.get('no_write_rescue_disable_thinking') is not True or source_plan.get('max_unmodified_solver_steps') != 6:
        raise PreparationError('source is not the frozen first-candidate/thinking-repair treatment')
    if source_plan.get('query_solution_file_read') is not False:
        raise PreparationError('source plan query-solution provenance is not label-safe')

    OUTPUT_ROOT.mkdir(parents=True)
    bundle = OUTPUT_ROOT / 'bundle'
    shutil.copytree(SOURCE_BUNDLE, bundle, symlinks=False, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    if set(verify_manifest(bundle)) != set(source_entries):
        raise PreparationError('copied source membership differs before isolated additions')
    for rel, src in EARLY_FILES.items():
        if not src.is_file() or src.is_symlink():
            raise PreparationError(f'missing reusable host-side module: {src}')
        destination = bundle / rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, destination)
    runner_patch = patch_pair_runner(bundle / RUNNER_PATH)
    submission_patch = patch_submission_module(bundle / 'scripts/opencode_early_submission.py')
    snapshot = source_snapshot(bundle)
    plan = update_plan(read_json(bundle / 'PLAN.json', 'copied PLAN.json'), sha_file(SOURCE_BUNDLE / 'PLAN.json'), source_manifest_sha, runner_patch, snapshot)
    plan['driver_patch']['publisher_patch'] = submission_patch
    plan['candidate_salvage_policy']['cutoff_filter'] = 'publisher admits only COMPLETE markers with published_unix <= root STARTED + 990 seconds'
    plan['candidate_salvage_policy']['natural_terminal_checkpoint'] = True
    write_json(bundle / 'PLAN.json', plan)

    # Import only the copied runner; disable bytecode writes to keep the frozen
    # bundle free of generated files.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(bundle / 'scripts'))
    sys.path.insert(0, str(bundle))
    spec = importlib.util.spec_from_file_location('frozen_pair_runner_salvage', bundle / RUNNER_PATH)
    if spec is None or spec.loader is None:
        raise PreparationError('cannot load copied pair runner')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    argv = [str(v) for v in runner.generation_command(plan, plan['arms'][0], Path(REMOTE_OUTPUT) / 'text', Path(REMOTE_BUNDLE))]
    write_json(bundle / 'COMMANDS.json', update_commands(read_json(bundle / 'COMMANDS.json', 'copied COMMANDS.json'), plan, argv))
    write_json(bundle / 'BUDGET_POLICY.json', update_budget(read_json(bundle / 'BUDGET_POLICY.json', 'copied BUDGET_POLICY.json'), plan))
    write_json(bundle / 'SERVER_COMMAND.json', update_server(plan))
    actual_hash = canonical(argv)
    plan['generator_argv_sha256'] = actual_hash
    plan['control_generator_argv_sha256'] = actual_hash
    plan['treatment_generator_argv_sha256'] = actual_hash
    plan['generation_command_owner'] = {'module': RUNNER_PATH, 'argv_must_match_prepared_bundle_driver': True, 'patched_driver_sha256': runner_patch['after_sha256']}
    write_json(bundle / 'PLAN.json', plan)
    cache = bundle / 'scripts' / '__pycache__'
    if cache.exists():
        shutil.rmtree(cache)

    changed = changed_paths(SOURCE_BUNDLE, bundle)
    expected = {'PLAN.json', 'COMMANDS.json', 'BUDGET_POLICY.json', 'SERVER_COMMAND.json', RUNNER_PATH, *EARLY_FILES}
    if set(changed) != expected:
        raise PreparationError(f'unexpected changed paths: {changed}')
    diff = {
        'schema': 'opencode-rlm27-partial-candidate-salvage-halfbudget-diff-v1', 'status': 'prepared_not_dispatched',
        'source_run_id': SOURCE_RUN_ID, 'run_id': RUN_ID, 'changed_paths': changed,
        'base_architecture': 'first-candidate/thinking-repair strict solver',
        'side_channel': {'candidate_salvage_shadow': True, 'modules': sorted(EARLY_FILES), 'selection_training_only': True, 'query_labels_deployed': False, 'strict_main_submission_unchanged': True},
        'budget': {'solver_cutoff_seconds': SOLVER_CUTOFF, 'acceptance_budget_seconds': ACCEPTANCE_BUDGET, 'shutdown_records_reserve_seconds': SHUTDOWN_RESERVE, 'consumer_and_cleanup_counted': True, 'alternate_freeze': SOLVER_CUTOFF, 'late_outputs': 'censored'},
        'runner_patch': runner_patch, 'publisher_patch': submission_patch, 'source_control_manifest_sha256': source_manifest_sha,
        'remote_action': False, 'queue_action': False, 'gpu_action': False, 'inference_executed': False,
    }
    write_json(OUTPUT_ROOT / 'NORMALIZED_DIFF_RECEIPT.json', diff)
    manifest_sha = rewrite_manifest(bundle)
    entries = verify_manifest(bundle)
    local_python = str(REPO / '.venv/bin/python') if (REPO / '.venv/bin/python').is_file() else 'python3'
    validation = [local_python, str(bundle / 'scripts/run_rlm_halfbudget_controller.py'), '--bundle', str(bundle)]
    server = read_json(bundle / 'SERVER_COMMAND.json', 'SERVER_COMMAND.json')
    write_json(OUTPUT_ROOT / 'PREPARED_COMMAND.json', {'schema': 'opencode-rlm27-partial-candidate-salvage-halfbudget-command-v1', 'prepared_only': True, 'run_id': RUN_ID, 'validation_argv': validation, 'remote_validation_argv': server['validate_argv'], 'remote_launch_argv': server['launch_argv'], 'remote_bundle': REMOTE_BUNDLE, 'solver_startup_inclusive_cutoff_seconds': SOLVER_CUTOFF, 'startup_inclusive_budget_seconds': ACCEPTANCE_BUDGET, 'shutdown_records_reserve_seconds': SHUTDOWN_RESERVE, 'candidate_salvage_shadow': True, 'global_budget_includes_consumer_and_cleanup': True, 'alternate_checkpoint_freeze_seconds': SOLVER_CUTOFF, 'late_outputs_policy': 'censored_after_cutoff', 'query_labels_deployed': False})
    receipt = {'schema': 'opencode-rlm27-partial-candidate-salvage-halfbudget-preparation-v1', 'status': 'prepared_not_dispatched', 'run_id': RUN_ID, 'source_run_id': SOURCE_RUN_ID, 'source_control_bundle': str(SOURCE_BUNDLE), 'source_control_plan_sha256': sha_file(SOURCE_BUNDLE / 'PLAN.json'), 'source_control_manifest_sha256': source_manifest_sha, 'bundle': str(bundle), 'remote_bundle': REMOTE_BUNDLE, 'remote_output': REMOTE_OUTPUT, 'predecessor': PREDECESSOR, 'predecessor_success_marker': 'TERMINAL', 'predecessor_failure_policy': 'continue_independent_after_terminal', 'plan_sha256': sha_file(bundle / 'PLAN.json'), 'bundle_manifest_sha256': manifest_sha, 'bundle_manifest_file_count': len(entries), 'normalized_diff_receipt': str(OUTPUT_ROOT / 'NORMALIZED_DIFF_RECEIPT.json'), 'prepared_command': str(OUTPUT_ROOT / 'PREPARED_COMMAND.json'), 'panel_sha256': PANEL_SHA256, 'seed': SEED, 'task_count': TASK_COUNT, 'query_count': QUERY_COUNT, 'concurrency': CONCURRENCY, 'model_id': source_plan.get('model_id'), 'root_context_size': ROOT_CONTEXT, 'root_output_limit': ROOT_OUTPUT, 'server_context_limit': SERVER_CONTEXT, 'solver_startup_inclusive_cutoff_seconds': SOLVER_CUTOFF, 'startup_inclusive_budget_seconds': ACCEPTANCE_BUDGET, 'shutdown_records_reserve_seconds': SHUTDOWN_RESERVE, 'candidate_salvage_shadow': True, 'strict_main_submission_unchanged': True, 'global_budget_includes_consumer_and_cleanup': True, 'alternate_checkpoint_freeze_seconds': SOLVER_CUTOFF, 'late_outputs_policy': 'censored_after_cutoff', 'query_labels_deployed': False, 'query_outputs_available': False, 'query_solution_file_read': False, 'official_score_claimed': False, 'remote_action': False, 'queue_action': False, 'gpu_action': False, 'inference_executed': False, 'prepared_utc': datetime.now(timezone.utc).isoformat()}
    write_json(OUTPUT_ROOT / 'PREPARATION_RECEIPT.json', receipt)
    (OUTPUT_ROOT / 'PREPARATION_NOTES.md').write_text('Prepared only; parent agent owns validation, deployment, and queueing.\nStrict first-candidate/thinking-repair solver remains the base architecture. The host-side shadow uses only immutable source snapshots, training-only metrics, and label-free test execution; its alternate checkpoint freezes at 990 seconds and censors late outputs.\n', encoding='utf-8')
    return {'status': 'prepared_not_dispatched', 'run_id': RUN_ID, 'bundle': str(bundle), 'manifest_sha256': manifest_sha, 'plan_sha256': receipt['plan_sha256'], 'changed_paths': changed, 'actual_argv_sha256': actual_hash}

if __name__ == '__main__':
    try:
        print(json.dumps(build(), indent=2, sort_keys=True))
    except (OSError, PreparationError, ValueError, ImportError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f'preparation_error: {exc}')
