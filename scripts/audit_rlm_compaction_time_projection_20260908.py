"""Host-only fixed-trace projection; never feeds query scores to inference."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def bound(path):
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def audit(repo):
    comparison_path = repo / 'docs/experiments/opencode_matched_random15_final_comparison_20260908.json'
    cost_path = repo / 'docs/experiments/opencode_rlm_random15_final_native_cost_20260908.json'
    comparison = json.loads(comparison_path.read_text())
    cost = json.loads(cost_path.read_text())
    folder = repo / 'eval_out/opencode_rlm_matched_public_pairs_20260908/random15/live_score/checkpoints/rlm'
    checkpoints = sorted(((path, json.loads(path.read_text())) for path in folder.glob('*.json')),
                         key=lambda pair: pair[1]['checkpoint_sequence'])
    compaction = {r['task_id']: r['assistant_compaction']['wall_seconds_sum'] for r in cost['per_task']}
    first = {}
    bindings = []
    for path, checkpoint in checkpoints:
        assert checkpoint['panel_task_count'] == 15
        assert checkpoint['query_labels_used_only_host_side'] is True
        elapsed = checkpoint.get('checkpoint_startup_inclusive_seconds')
        if elapsed is None:
            continue
        bindings.append(bound(path))
        for row in checkpoint['task_rows']:
            if not row['ready']:
                continue
            task_id = row['task_id']
            if task_id in first:
                assert row['top2_points'] == first[task_id]['points'], 'Candidate changed after first delivery'
                continue
            first[task_id] = {'points': row['top2_points'], 'first_delivery_seconds': elapsed,
                              'compaction_message_seconds': compaction[task_id]}
    assert set(first) == set(comparison['binding']['panel_ids']) == set(compaction)
    assert sum(r['points'] for r in first.values()) == comparison['arms']['rlm']['official_top2_points']
    target = comparison['arms']['original']['startup_inclusive_seconds'] / 2
    scenarios = []
    for removed_fraction in (0.0, 0.5, 1.0):
        projected = sorted((max(0, r['first_delivery_seconds'] - removed_fraction * r['compaction_message_seconds']),
                            task_id, r['points']) for task_id, r in first.items())
        total = 0.0
        threshold = None
        for seconds, task_id, points in projected:
            total += points
            if total >= 6 and threshold is None:
                threshold = seconds
        scenarios.append({'compaction_time_removed_fraction': removed_fraction,
                          'first_six_points_seconds': threshold,
                          'points_at_runtime_target': sum(points for seconds, _, points in projected if seconds <= target),
                          'last_delivery_seconds': max(seconds for seconds, _, _ in projected),
                          'remaining_uniform_speed_factor_to_target': threshold / target})
    return {
        'schema': 'rlm-fixed-trace-compaction-time-projection-v1',
        'status': 'retrospective_projection_not_measured_improvement',
        'baseline_runtime_seconds': comparison['arms']['original']['startup_inclusive_seconds'],
        'target_runtime_seconds': target, 'target_top2_points': 6,
        'observed_final_rlm_points': comparison['arms']['rlm']['official_top2_points'],
        'observed_final_rlm_seconds': comparison['arms']['rlm']['startup_inclusive_seconds'],
        'scenarios': scenarios, 'tasks': first,
        'compaction_output_fraction': cost['aggregate']['compaction_output_fraction_of_assistant_output'],
        'compaction_message_time_fraction': cost['aggregate']['compaction_wall_fraction_of_assistant_message_wall'],
        'bindings': {'comparison': bound(comparison_path), 'cost_audit': bound(cost_path), 'checkpoints': bindings},
        'assumptions': ['Same candidate answers, root trajectories, task starts and checkpoint overhead.',
                        'Subtract each task\'s measured compaction message durations independently.',
                        'Ignore changes in batch size, queueing, memory pressure and root generation caused by changed summaries.'],
        'limitations': ['This is not a forecast or a rigorous speed bound: changed content and GPU contention can alter other work.',
                        'Native message duration sums are not GPU service time.',
                        'Readiness and score are from host-side completed-run checkpoints; this calculation is not a live stopping policy.',
                        'Prior public-panel exposure remains as disclosed in the bound comparison.',
                        'First-six timing is diagnostic; the goal also requires the final policy completion time.'],
        'query_solutions_read': False, 'solver_artifacts_written': False, 'queue_or_gpu_modified': False,
    }


if __name__ == '__main__':
    repo = Path(__file__).resolve().parents[1]
    result = audit(repo)
    output = repo / 'docs/experiments/opencode_rlm_compaction_time_projection_20260908.json'
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'output': str(output), 'scenarios': result['scenarios']}, indent=2))
