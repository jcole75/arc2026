#!/usr/bin/env python3
"""Serve live encoding progress and already-frozen local scoring artifacts."""
import argparse
import hashlib
import json
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path('/media/jcole75/8T/arc2026-runs/opencode-board-encoding-retry1-v2-20260905')
EVAL_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs/opencode-board-encoding-eval15-20260905')
WAVE2_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs/opencode-board-encoding-wave2-20260905')
EFFICIENCY_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs/arc-efficiency-retry1-20260905')
PSEUDO_ARCHIVE = Path('/media/jcole75/8T/arc2026-runs/arc-pseudocode-retry3-20260905')
state = {'observed_unix': None, 'error': 'Connecting to GH200', 'panels': {}}
lock = threading.Lock()
SEEDED_EVAL_PANELS = tuple(f'seededeval{i}' for i in range(2, 7))
SEEDED_HOLDOUT_PANELS = tuple(f'seededholdout{i}' for i in range(1, 3))


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def official_equivalents(submission, solutions, task_ids):
    totals = [0.0, 0.0]
    for tid in task_ids:
        targets = solutions[tid]
        rows = submission.get(tid, [{} for _ in targets])
        if len(rows) != len(targets) or not targets:
            raise ValueError('Scoring query count differs')
        totals[0] += sum(row.get('attempt_1') == target for row, target in zip(rows, targets)) / len(targets)
        totals[1] += sum(any(row.get(k) == target for k in ('attempt_1', 'attempt_2')) for row, target in zip(rows, targets)) / len(targets)
    return {'top1': totals[0] / len(task_ids), 'top2': totals[1] / len(task_ids),
            'top1_points': totals[0], 'top2_points': totals[1], 'tasks': len(task_ids)}


def score_view(archive, panel):
    # Additional viewer metrics use only the already-frozen, assessed snapshots.
    assessment = read(archive / panel / 'assessment.json')
    scores = read(archive / panel / 'scores.json') if assessment else None
    if not scores or not scores.get('labels_used_only_after_all_arms_frozen'):
        return None
    if (assessment.get('status') != 'ENCODING_STAGE_ASSESSED'
            or assessment.get('panel') != panel or scores.get('panel') != panel
            or assessment.get('scores_sha256') != hashlib.sha256((archive / panel / 'scores.json').read_bytes()).hexdigest()):
        return None
    results = {name: [dict(row) for row in rows if row['cutoff_seconds'] == 3600]
               for name, rows in scores['results'].items()}
    if results:
        def verified(path):
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != scores['source_sha256'].get(str(path)):
                raise ValueError('Scored source identity changed')
            return json.loads(raw)
        solutions = verified(Path(scores['solutions_path']))
        for name, rows in results.items():
            root = archive / panel / name
            task_ids = verified(root / 'panel.json')['dev_task_ids' if panel == 'development' else 'confirm_task_ids']
            started = scores['arm_metadata'][name]['global_started_unix']
            eligible = []
            for receipt in sorted((root / 'publication_observations').glob('*.receipt.json')):
                item = verified(receipt)
                if item['observed_unix'] <= started + 3600:
                    eligible.append((item['observed_unix'], receipt))
            submission = {}
            if eligible:
                receipt = sorted(eligible, key=lambda x: x[0])[-1][1]
                submission = verified(receipt.with_name(receipt.name.replace('.receipt.json', '.submission.json')))
            metrics = official_equivalents(submission, solutions, task_ids)
            if abs(metrics['top2'] - rows[0]['task_macro']) > 1e-12:
                raise ValueError('Viewer top-2 differs from audited score')
            rows[0].update(metrics)
    return {'selected_encoding': assessment['selected_encoding'],
            'candidate_results': assessment['candidate_results'],
            'results': results}


def score_completed_tasks(arm, source):
    solutions = None
    completed = {}
    for task in arm['tasks']:
        predictions = task.get('committed_predictions')
        if predictions is None or task['phase'] != 'complete':
            continue
        if solutions is None:
            solutions = read(ROOT / f'data/arc-agi-2_{source}_solutions.json')
        completed[task['task_id']] = predictions
        metrics = official_equivalents(completed, solutions, [task['task_id']])
        task['test_top1'], task['test_top2'] = metrics['top1'], metrics['top2']
    if solutions is not None:
        arm['live_scores'] = official_equivalents(completed, solutions, [t['task_id'] for t in arm['tasks']])


def score_consensus_ensemble(progress, source='training'):
    """Score a label-free top-two vote across all currently completed arms."""
    arms = progress.get('arms') or []
    if not arms:
        return None
    task_ids = [task['task_id'] for task in arms[0].get('tasks') or []]
    solutions = read(ROOT / f'data/arc-agi-2_{source}_solutions.json')
    submission = {}
    completed_attempts = 0
    for task_id in task_ids:
        per_arm = []
        for arm in arms:
            task = next((item for item in arm.get('tasks', []) if item['task_id'] == task_id), None)
            predictions = task.get('committed_predictions') if task else None
            if predictions is not None and task.get('phase') == 'complete':
                completed_attempts += 1
                per_arm.append(predictions)
        rows = []
        for query_index in range(len(solutions[task_id])):
            counts = {}
            grids = {}
            for predictions in per_arm:
                for slot in ('attempt_1', 'attempt_2'):
                    grid = predictions[query_index].get(slot)
                    if grid is None:
                        continue
                    key = json.dumps(grid, separators=(',', ':'))
                    counts[key] = counts.get(key, 0) + 1
                    grids[key] = grid
            ranked = sorted(counts, key=lambda key: (-counts[key], key))
            rows.append({'attempt_1': grids[ranked[0]] if ranked else None,
                         'attempt_2': grids[ranked[1]] if len(ranked) > 1 else None})
        submission[task_id] = rows
    metrics = official_equivalents(submission, solutions, task_ids)
    oracle_points = 0.0
    for task_id in task_ids:
        hits = []
        for query_index, target in enumerate(solutions[task_id]):
            hit = False
            for arm in arms:
                task = next((item for item in arm.get('tasks', []) if item['task_id'] == task_id), None)
                predictions = task.get('committed_predictions') if task else None
                if predictions is not None and any(predictions[query_index].get(slot) == target for slot in ('attempt_1', 'attempt_2')):
                    hit = True
                    break
            hits.append(hit)
        oracle_points += sum(hits) / len(hits)
    elapsed = max((arm.get('elapsed_seconds') or 0 for arm in arms), default=0)
    return {**metrics, 'oracle_union_points': oracle_points,
            'elapsed_seconds': elapsed, 'completed_task_attempts': completed_attempts,
            'task_attempts_per_hour': completed_attempts * 3600 / elapsed if elapsed else 0,
            'consensus_solves_per_hour': metrics['top2_points'] * 3600 / elapsed if elapsed else 0,
            'oracle_solves_per_hour': oracle_points * 3600 / elapsed if elapsed else 0}


def score_outer_airv_ensemble(progress, source='training'):
    result = score_consensus_ensemble(progress, source)
    if result is None:
        return None
    stats = [arm.get('outer_airv') for arm in progress.get('arms') or []]
    stats = [item for item in stats if item]
    if not stats:
        return result
    attempts = sum(item['attempt_count'] for item in stats)
    verified_attempts = sum(item['training_verified_attempt_count'] for item in stats)
    token_rows = [item.get('tokens') or {} for item in stats]
    total_tokens = sum(item.get('total', 0) for item in token_rows)
    reported_attempts = sum(item.get('reported_attempts', 0) for item in token_rows)
    elapsed = result['elapsed_seconds']
    result.update({
        'completed_task_attempts': attempts,
        'training_verified_attempts': verified_attempts,
        'task_attempts_per_hour': attempts * 3600 / elapsed if elapsed else 0,
        'active_workers': sum(item['active_workers_after_refill'] for item in stats),
        'high_priority_queued': sum(item['high_priority_queued'] for item in stats),
        'diversity_queued': sum(item['diversity_queued'] for item in stats),
        'reported_tokens': total_tokens,
        'reported_token_attempts': reported_attempts,
        'tokens_per_reported_attempt': total_tokens / reported_attempts if reported_attempts else None,
    })
    return result


def refresh():
    global state
    while True:
        try:
            proc = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
                '-i', '/home/jcole75/.ssh/tpu_key', 'ubuntu@192.222.56.189', 'python3 -'],
                input=(ROOT / 'scripts/collect_opencode_encoding_progress.py').read_text(),
                text=True, capture_output=True, timeout=25, check=True)
            snapshot = json.loads(proc.stdout)
            snapshot['scores'] = {p: score_view(ARCHIVE, p) for p in ('development', 'confirmation')}
            snapshot['scores']['eval15'] = score_view(EVAL_ARCHIVE, 'confirmation')
            snapshot['scores']['wave2dev'] = score_view(WAVE2_ARCHIVE, 'development')
            snapshot['scores']['wave2eval'] = score_view(WAVE2_ARCHIVE, 'confirmation')
            for key, panel in (('pseudodev', 'development'), ('pseudoeval', 'confirmation')):
                snapshot['scores'][key] = read(PSEUDO_ARCHIVE / panel / 'pseudocode_scores.json')
            for key, panel in (('fastdev', 'development'), ('fasteval', 'confirmation')):
                snapshot['scores'][key] = read(EFFICIENCY_ARCHIVE / panel / 'efficiency_scores.json')
            snapshot['scores']['singledev'] = None
            snapshot['scores']['relaxeddev'] = None
            snapshot['scores']['strategydev'] = None
            snapshot['scores']['portfoliodev'] = None
            snapshot['scores']['airvdev'] = None
            snapshot['scores']['arclangdev'] = None
            snapshot['scores']['revalidateddev'] = None
            snapshot['scores']['compileddev'] = None
            snapshot['scores']['twopassdev'] = None
            snapshot['scores']['iterativedev'] = None
            snapshot['scores']['generaldev'] = None
            snapshot['scores']['fullcodedev'] = None
            snapshot['scores']['hybriddev'] = None
            snapshot['scores']['guideddev'] = None
            snapshot['scores']['seededdev'] = None
            snapshot['scores']['evalmatcheddev'] = None
            snapshot['scores']['dualairvdev'] = None
            snapshot['scores']['residualdev'] = None
            snapshot['scores']['dualeval15'] = None
            snapshot['scores']['thirdseeddev'] = None
            snapshot['scores']['tripleeval15'] = None
            snapshot['scores']['originaleval15'] = None
            snapshot['scores']['inventorydev'] = None
            snapshot['scores']['seededconfirm'] = None
            snapshot['scores']['seededeval'] = None
            snapshot['scores']['parserdev'] = None
            snapshot['scores']['headroomdev'] = None
            snapshot['scores']['rewritedev'] = None
            snapshot['scores']['qwen9bdev'] = None
            snapshot['scores']['qwen9bthroughput'] = None
            snapshot['scores']['qwen9bdirect'] = None
            snapshot['scores']['qwen9bairv'] = None
            snapshot['scores']['qwen27bairv'] = None
            snapshot['scores']['distillteacher'] = None
            snapshot['scores']['distilleval'] = None
            snapshot['scores']['distill32'] = None
            snapshot['scores']['distilllong'] = None
            snapshot['scores']['distilldirect'] = None
            snapshot['scores']['distillepoch1'] = None
            snapshot['scores']['distilldpo'] = None
            snapshot['scores']['grpoeval'] = None
            snapshot['scores']['joint27eval15'] = None
            snapshot['scores']['airveval15'] = None
            for panel in SEEDED_EVAL_PANELS:
                snapshot['scores'][panel] = None
            for panel in SEEDED_HOLDOUT_PANELS:
                snapshot['scores'][panel] = None
            # User-requested completed-arm visibility. Decisions still come only
            # from the immutable whole-stage coordinator and its original gate.
            for panel, progress in snapshot['panels'].items():
                preview = {}
                solutions = None
                for arm in progress['arms']:
                    score_completed_tasks(arm, 'evaluation' if panel in ('eval15', 'wave2eval', 'pseudoeval', 'fasteval', 'seededeval', 'dualeval15', 'tripleeval15', 'originaleval15', 'joint27eval15', 'airveval15', *SEEDED_EVAL_PANELS, *SEEDED_HOLDOUT_PANELS) else 'training')
                    final_submission = arm.pop('final_submission', None)
                    frozen = arm.pop('frozen_snapshot', None)
                    if frozen is None:
                        continue
                    if solutions is None:
                        source = 'evaluation' if panel in ('eval15', 'wave2eval', 'pseudoeval', 'fasteval', 'seededeval', 'dualeval15', 'tripleeval15', 'originaleval15', 'joint27eval15', 'airveval15', *SEEDED_EVAL_PANELS, *SEEDED_HOLDOUT_PANELS) else 'training'
                        solutions = read(ROOT / f'data/arc-agi-2_{source}_solutions.json')
                    metrics = official_equivalents(frozen['submission'], solutions, [t['task_id'] for t in arm['tasks']])
                    if final_submission is not None:
                        final_metrics = official_equivalents(final_submission, solutions, [t['task_id'] for t in arm['tasks']])
                        metrics['final_top1'] = final_metrics['top1']
                        metrics['final_top2'] = final_metrics['top2']
                        metrics['final_top1_points'] = final_metrics['top1_points']
                        metrics['final_top2_points'] = final_metrics['top2_points']
                        for task in arm['tasks']:
                            task_metrics = official_equivalents(final_submission, solutions, [task['task_id']])
                            task['test_top1'] = task_metrics['top1']
                            task['test_top2'] = task_metrics['top2']
                    preview[arm['name']] = [{'cutoff_seconds': 3600, **metrics,
                        'provenance': {k: v for k, v in frozen.items() if k != 'submission'}}]
                if preview and snapshot['scores'][panel] is None:
                    snapshot['scores'][panel] = {'preliminary': True, 'selected_encoding': None,
                        'candidate_results': {}, 'results': preview}
                if panel == 'qwen9bthroughput':
                    snapshot['throughput_ensemble'] = score_consensus_ensemble(progress)
                if panel == 'qwen9bdirect':
                    snapshot['direct_ensemble'] = score_consensus_ensemble(progress)
                if panel == 'qwen9bairv':
                    snapshot['outer_airv_ensemble'] = score_outer_airv_ensemble(progress)
                if panel == 'qwen27bairv':
                    snapshot['outer_airv_27b'] = score_outer_airv_ensemble(progress)
                for arm in progress['arms']:
                    for task in arm['tasks']:
                        task.pop('committed_predictions', None)
            preview_path = ROOT / 'eval_out/opencode_encoding_completed_arm_preview_20260905.json'
            preview_path.write_text(json.dumps({'observed_unix': snapshot['observed_unix'],
                'status': 'COMPLETED_ARM_VIEW_ONLY', 'scores': snapshot['scores'],
                'selection_rules_changed': False, 'labels_sent_to_gh200': False}, indent=2) + '\n')
            snapshot['eval15_decision'] = read(EVAL_ARCHIVE / 'EVAL15_DECISION.json')
            snapshot['eval15_completion'] = read(EVAL_ARCHIVE / 'COMPLETE.json')
            snapshot['wave2_completion'] = read(WAVE2_ARCHIVE / 'COMPLETE.json')
            snapshot['efficiency_completion'] = read(EFFICIENCY_ARCHIVE / 'COMPLETE.json')
            snapshot['pseudocode_completion'] = read(PSEUDO_ARCHIVE / 'COMPLETE.json')
            snapshot['wave2_queued'] = read(WAVE2_ARCHIVE / 'QUEUED.json')
            snapshot['border_token_screen'] = read(ROOT / 'docs/experiments/opencode_board_encoding_border_token_screen_20260905.json')
            snapshot['decision'] = read(ARCHIVE / 'DEVELOPMENT_DECISION.json')
            snapshot['completion'] = read(ARCHIVE / 'COMPLETE.json')
            snapshot['token_counts'] = read(ROOT / 'docs/experiments/opencode_board_encoding_retry1_token_counts_20260905.json')
            # Reflect the active study in the header.  The older coordinators are
            # already complete, so showing one of them as "inactive" while a
            # newer panel is running makes the dashboard look stale.
            live_panels = [
                (panel, progress) for panel, progress in snapshot['panels'].items()
                if progress.get('service', {}).get('ActiveState') in ('active', 'activating')
                and any(arm.get('status') == 'running' for arm in progress.get('arms', []))
            ]
            if live_panels:
                panel, progress = live_panels[0]
                snapshot['coordinator'] = {**progress['service'], 'panel': panel}
            else:
                snapshot['coordinator'] = {'ActiveState': 'inactive', 'MainPID': '0', 'Result': 'success'}
            with lock:
                state = snapshot
        except Exception as exc:
            with lock:
                state = {**state, 'error': f'Progress refresh failed ({type(exc).__name__}: {exc}); last observation retained.'}
        time.sleep(10)


def task_detail(panel, arm, tid):
    if panel not in ('development', 'confirmation', 'eval15', 'wave2dev', 'wave2eval', 'pseudodev', 'pseudoeval', 'fastdev', 'fasteval', 'singledev', 'relaxeddev', 'strategydev', 'arclangdev', 'revalidateddev', 'compileddev', 'twopassdev', 'iterativedev', 'generaldev', 'fullcodedev', 'hybriddev', 'guideddev', 'seededdev', 'inventorydev', 'seededconfirm', 'seededeval', *SEEDED_EVAL_PANELS, 'parserdev', *SEEDED_HOLDOUT_PANELS, 'headroomdev', 'rewritedev', 'qwen9bdev', 'qwen9bthroughput', 'qwen9bdirect', 'qwen9bairv', 'distillteacher', 'distilleval', 'distill32', 'distilllong', 'distilldirect', 'distillepoch1', 'distilldpo', 'grpoeval', 'joint27eval15', 'airveval15', 'evalmatcheddev', 'dualairvdev', 'residualdev', 'dualeval15', 'thirdseeddev', 'tripleeval15', 'originaleval15', 'portfoliodev', 'airvdev') or not re.fullmatch(r'(digits|lowercase|uppercase|border_case|punctuation|pseudocode|fast|screened|single|integrated|review|portfolio|rot90|flip_h|transpose|arclang|revalidated|compiled|two_pass|iterative|general|original|hybrid|guided|seeded|inventory|seededc|seedede[2-6]?|parser|holdout[12]|headroom|rewrite|original9b|best9b|mixed27to9|direct9to27|digits9b|punctuation9b|lowercase9b|uppercase9b|teacher27b|base9b|distill5|distill10|epoch1think|epoch1direct|dpo|grpo12|evalmatched|candidate|airv27b|residual)-r[01]', arm) or not re.fullmatch(r'[0-9a-f]{8}', tid):
        raise ValueError('Invalid task selection')
    proc = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
        '-i', '/home/jcole75/.ssh/tpu_key', 'ubuntu@192.222.56.189',
        f'python3 - {panel} {arm} {tid}'],
        input=(ROOT / 'scripts/collect_opencode_encoding_progress.py').read_text(),
        text=True, capture_output=True, timeout=25, check=True)
    result = json.loads(proc.stdout)
    result['gold'] = None
    # User-requested task completion scoring is local viewer-only feedback.
    archive, score_panel, source = (EVAL_ARCHIVE, 'confirmation', 'evaluation') if panel == 'eval15' else (ARCHIVE, panel, 'training')
    if panel.startswith(('seededeval', 'seededholdout')) or panel in ('dualeval15', 'tripleeval15', 'originaleval15', 'joint27eval15', 'airveval15'):
        source = 'evaluation'
    if panel in ('wave2dev', 'wave2eval'):
        archive, score_panel, source = WAVE2_ARCHIVE, ('development' if panel == 'wave2dev' else 'confirmation'), ('training' if panel == 'wave2dev' else 'evaluation')
    if panel in ('pseudodev', 'pseudoeval'):
        archive, score_panel, source = PSEUDO_ARCHIVE, ('development' if panel == 'pseudodev' else 'confirmation'), ('training' if panel == 'pseudodev' else 'evaluation')
    if panel in ('fastdev', 'fasteval'):
        archive, score_panel, source = EFFICIENCY_ARCHIVE, ('development' if panel == 'fastdev' else 'confirmation'), ('training' if panel == 'fastdev' else 'evaluation')
    task_complete = bool(result.get('task')) and len(result.get('records', [])) == len(result['task']['test'])
    if task_complete or result.get('generation_frozen') or score_view(archive, score_panel) is not None:
        result['gold'] = read(ROOT / f'data/arc-agi-2_{source}_solutions.json').get(tid)
    return result


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split('?', 1)[0]
        if path == '/api/state':
            with lock:
                body = json.dumps(state).encode()
            content_type = 'application/json'
        elif path == '/api/task':
            query = parse_qs(urlsplit(self.path).query)
            try:
                body = json.dumps(task_detail(*(query.get(k, [''])[0] for k in ('panel', 'arm', 'task')))).encode()
            except ValueError:
                self.send_error(400, 'Invalid task selection')
                return
            except Exception:
                self.send_error(503, 'Task details temporarily unavailable')
                return
            content_type = 'application/json'
        elif path in ('/', '/grouped.html', '/grouped-encodings.html'):
            body = (ROOT / 'dashboard/opencode-encodings.html').read_bytes()
            content_type = 'text/html; charset=utf-8'
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header('Content-Type', content_type)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except BrokenPipeError:
            # A browser refresh may abandon the previous request.  This is not
            # a dashboard failure and should not pollute the service status.
            pass

    def log_message(self, *_):
        pass


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8792)
    args = parser.parse_args()
    threading.Thread(target=refresh, daemon=True).start()
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()
