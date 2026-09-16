#!/usr/bin/env python3
"""Host-only final scoring of the frozen strict-preserving salvage submission.

Never executes candidates, selects using labels, or sends any feedback remotely.
Requires the strict run's independent final score and budget/hash evidence first.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.score_opencode_public_live import score_public_checkpoint, _valid_grid


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def expected_combined(main, side, records):
    available = {(r.get('task_id'), r.get('test_index')) for r in records['records']
                 if r.get('submission_candidate_available') is True}
    combined = {}
    for task, items in side.items():
        rows = []
        for index, item in enumerate(items):
            strict_items = main.get(task, [])
            strict = strict_items[index] if index < len(strict_items) else {}
            first, second = strict.get('attempt_1'), strict.get('attempt_2')
            chosen = []
            if (task, index) in available and _valid_grid(first):
                chosen.append(first)
                if _valid_grid(second) and second != first:
                    chosen.append(second)
            for candidate in (item.get('attempt_1'), item.get('attempt_2')):
                if len(chosen) >= 2:
                    break
                if _valid_grid(candidate) and candidate not in chosen:
                    chosen.append(candidate)
            rows.append({'attempt_1': chosen[0] if chosen else [],
                         'attempt_2': chosen[1] if len(chosen) > 1 else []})
        combined[task] = rows
    return combined


def finalize(run_id):
    repo = Path(__file__).resolve().parents[1]
    control = repo / 'eval_out' / run_id
    archive = Path('/media/jcole75/8T/arc2026-runs') / run_id
    plan = read(control / 'PLAN.json')
    assert plan['candidate_salvage_shadow'] is True
    strict_final = read(control / 'HOST_FINAL_SCORE.json')
    assert strict_final['model_score_valid'] and strict_final['cutoff_predictions_unchanged']
    budget = read(archive / 'BUDGET_RESULT.json')
    assert budget['plan_sha256'] == sha(control / 'PLAN.json')
    freeze_path = archive / 'text/EARLY_CUTOFF_CHECKPOINT.json'
    freeze = read(freeze_path)
    assert freeze['status'] == 'frozen' and freeze['query_labels_or_solutions_loaded'] is False
    receipt = freeze['receipt']
    assert receipt['run_id'] == run_id
    start = float((archive / 'STARTED').read_text())
    assert receipt['submission_durable_unix'] <= start + plan['solver_startup_inclusive_cutoff_seconds']
    snapshot = archive / 'text/early_checkpoints/snapshots' / receipt['snapshot_id']
    marker = read(snapshot / 'COMPLETE.json')
    for name in ['submission', 'manifest', 'receipt']:
        assert sha(snapshot / (name+'.json')) == marker[name+'_sha256']
    manifest = read(snapshot / 'manifest.json')
    assert manifest['run_id'] == run_id and manifest['selection_uses_query_labels'] is False
    assert manifest['challenge_sha256'] == sha(control / 'challenges.json')
    combined_path = snapshot / 'combined_submission.json'
    assert sha(combined_path) == freeze['combined_submission']['sha256']
    main_path, records_path = archive/'text/pilot/submission.json', archive/'text/pilot/records.json'
    for path in [main_path, records_path]:
        assert sha(path) == budget['pre_stop_snapshot']['files'][path.name]['sha256']
        assert sha(path) == budget['post_stop_snapshot']['files'][path.name]['sha256']
    main, records, side, combined = read(main_path), read(records_path), read(snapshot/'submission.json'), read(combined_path)
    assert combined == expected_combined(main, side, records), 'combined policy differs from preregistered strict-preserving policy'
    # Only after validating exact already-frozen predictions do labels enter.
    panel = read(control/'challenges.json')
    all_solutions = read(repo/'data/arc-agi-2_evaluation_solutions.json')
    solutions = {key: all_solutions[key] for key in panel}
    out = {}
    for name, submission, path in [('side', side, snapshot/'submission.json'), ('combined', combined, combined_path)]:
        result = score_public_checkpoint(panel=panel, solutions=solutions, submission=submission,
            records=records, started_unix=start,
            observed_unix=start+strict_final['pipeline_startup_inclusive_seconds'],
            panel_sha256=sha(control/'challenges.json'), submission_sha256=sha(path))
        result.update(run_id=run_id, candidate_policy=name, model_score_valid=True,
            pipeline_startup_inclusive_seconds=strict_final['pipeline_startup_inclusive_seconds'],
            score_points_per_hour=result['official_top2_points']*3600/strict_final['pipeline_startup_inclusive_seconds'],
            strict_main_top2_points=strict_final['official_top2_points'],
            completed_tasks_basis='strict task records only; side candidates do not establish task completion',
            cutoff_receipt_sha256=sha(freeze_path), frozen_snapshot_id=receipt['snapshot_id'],
            query_labels_host_only=True, selection_changed_by_scoring=False,
            goal_score_met=result['official_top2_points']>=6,
            goal_runtime_met=strict_final['goal_runtime_met'])
        out[name] = result
    dest=control/'HOST_SALVAGE_FINAL_SCORE.json'
    assert not dest.exists(), 'refusing to overwrite immutable final salvage result'
    dest.write_text(json.dumps(out,indent=2)+'\n')
    return {name:{k:v[k] for k in ['official_top1_points','official_top2_points','score_points_per_hour','goal_score_met','goal_runtime_met']} for name,v in out.items()}

if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run_id')
    print(json.dumps(finalize(parser.parse_args().run_id),indent=2))
