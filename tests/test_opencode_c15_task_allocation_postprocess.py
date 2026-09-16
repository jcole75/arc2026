import hashlib
import json

from scripts import audit_opencode_c15_task_allocation_wires_20260915 as wire
from scripts import report_opencode_c15_task_allocation_pair_20260915 as report
from scripts import supervise_opencode_c15_task_allocation_pair_20260915 as supervise


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fake_run(run_id, hits, seconds=3600):
    return {
        'run_id': run_id,
        'panel_sha256': 'panel',
        'charged_seconds': seconds,
        'top1_correct_outputs': hits,
        'top2_correct_outputs': hits,
        'official_top1_points': float(hits),
        'official_top2_points': float(hits),
        'complete_tasks': 20,
        'censored_tasks': 10,
        'top1_fully_solved_tasks': hits,
        'top2_fully_solved_tasks': hits,
        'input_tokens': 100,
        'output_tokens': 50,
        'total_tokens': 150,
        'token_usage_incomplete': False,
        'task_rows': {
            'task': {'query_count': 1, 'top1_hits': min(hits, 1),
                     'top2_hits': min(hits, 1)},
        },
    }


def test_reporter_seals_passing_counterbalanced_pair(tmp_path, monkeypatch):
    rows = [
        {'run_id': 'challenge17', 'seed': 20260917, 'role': 'challenge'},
        {'run_id': 'random17', 'seed': 20260917, 'role': 'random'},
        {'run_id': 'reverse18', 'seed': 20260918, 'role': 'reverse_random'},
        {'run_id': 'challenge18', 'seed': 20260918, 'role': 'challenge'},
    ]
    prep = tmp_path / 'prep.json'
    dispatch = tmp_path / 'dispatch.json'
    pro = tmp_path / 'pro.json'
    audit = tmp_path / 'wire.json'
    output = tmp_path / 'result.json'
    output_md = tmp_path / 'result.md'
    dump(prep, {
        'schema': 'opencode-c15-task-allocation-pair-preparation-v2',
        'status': 'conditional_prepared_waiting_for_transfer_gate',
        'runs': rows,
    })
    dump(dispatch, {
        'status': 'four_preregistered_allocation_arms_queued_not_scored',
        'preparation_sha256': file_sha(prep),
        'runs': [{'run_id': row['run_id']} for row in rows],
    })
    dump(pro, {
        'status': 'gpt6_pro_task_allocation_adjudication_complete',
        'decision': {
            'next_post_freeze_experiment':
                'two_seed_counterbalanced_challenge_vs_seeded_random_admission',
            'development_gate': {'minimum_pooled_gain_outputs_per_hour': 1.0},
        },
    })
    dump(audit, {'status': 'both_pair_shared_task_payloads_match'})
    runs = {
        'challenge17': fake_run('challenge17', 1),
        'random17': fake_run('random17', 3),
        'reverse18': fake_run('reverse18', 4),
        'challenge18': fake_run('challenge18', 2),
    }
    monkeypatch.setattr(report, 'ROOT', tmp_path)
    monkeypatch.setattr(report, 'PREP', prep)
    monkeypatch.setattr(report, 'DISPATCH', dispatch)
    monkeypatch.setattr(report, 'PRO', pro)
    monkeypatch.setattr(report, 'WIRE', audit)
    monkeypatch.setattr(report, 'OUT', output)
    monkeypatch.setattr(report, 'OUT_MD', output_md)
    monkeypatch.setattr(report, 'summarize', lambda run_id, expected_query_count: runs[run_id])
    monkeypatch.setattr(report, 'summarize_curve', lambda root, run_id: {'run_id': run_id})
    monkeypatch.setattr(report, 'deadline_audit', lambda run_id: {
        'post_cutoff_count_proven': True,
        'post_cutoff_scored_prediction_count': 0,
    })

    report.main()

    result = json.loads(output.read_text())
    aggregate = result['aggregate']
    assert aggregate['treatment_top2_correct_outputs'] == 7
    assert aggregate['challenge_top2_correct_outputs'] == 3
    assert aggregate['paired_top2_output_rate_differences'] == [2.0, 2.0]
    assert aggregate['promotion_gate']['passes'] is True
    assert result['decision'] == 'advance_random_admission_to_replication_or_unexposed_confirmation'
    assert 'incomplete and unstarted outputs remain zero' in output_md.read_text()


def test_wire_auditor_terminates_when_prerequisite_fails(tmp_path, monkeypatch):
    dispatch = tmp_path / 'dispatch.json'
    summary = tmp_path / 'summary.json'
    dump(dispatch, {'status': 'not_dispatched_transfer_gate_failed'})
    monkeypatch.setattr(wire, 'DISPATCH', dispatch)
    monkeypatch.setattr(wire, 'SUMMARY', summary)
    monkeypatch.setattr(wire, 'OUT_DIR', tmp_path / 'wire')

    result = wire.audit_once()

    assert result['status'] == 'not_run_transfer_gate_failed'
    assert json.loads(summary.read_text())['status'] == 'not_run_transfer_gate_failed'


def test_supervisor_records_not_run_when_prerequisite_fails(tmp_path, monkeypatch):
    dispatch = tmp_path / 'dispatch.json'
    status = tmp_path / 'status.json'
    dump(dispatch, {'status': 'not_dispatched_transfer_gate_failed'})
    monkeypatch.setattr(supervise, 'DISPATCH', dispatch)
    monkeypatch.setattr(supervise, 'STATUS', status)

    supervise.main()

    assert json.loads(status.read_text())['status'] == 'not_run_transfer_gate_failed'


def test_supervisor_seals_four_terminal_audited_runs(tmp_path, monkeypatch):
    dispatch = tmp_path / 'dispatch.json'
    status = tmp_path / 'status.json'
    audit = tmp_path / 'wire.json'
    result = tmp_path / 'result.json'
    run_ids = ['challenge17', 'random17', 'reverse18', 'challenge18']
    dump(dispatch, {
        'status': 'four_preregistered_allocation_arms_queued_not_scored',
        'runs': [{'run_id': run_id} for run_id in run_ids],
    })
    dump(audit, {'status': 'both_pair_shared_task_payloads_match'})
    dump(result, {
        'decision': 'retain_challenge_order_reference',
        'aggregate': {'promotion_gate': {'passes': False}},
    })
    for run_id in run_ids:
        dump(tmp_path / 'eval_out' / run_id / 'OBSERVER_TERMINAL.json', {})
    monkeypatch.setattr(supervise, 'ROOT', tmp_path)
    monkeypatch.setattr(supervise, 'DISPATCH', dispatch)
    monkeypatch.setattr(supervise, 'STATUS', status)
    monkeypatch.setattr(supervise, 'WIRE', audit)
    monkeypatch.setattr(supervise, 'RESULT', result)
    calls = []
    monkeypatch.setattr(supervise.subprocess, 'run',
                        lambda argv, **kwargs: calls.append(argv))

    supervise.main()

    terminal = json.loads(status.read_text())
    assert terminal['status'] == 'sealed_allocation_result_ready_for_decision'
    assert terminal['allocation_gate_passes'] is False
    assert terminal['selected_next_action'] == 'retain_challenge_order_reference'
    assert len(calls) == 2
