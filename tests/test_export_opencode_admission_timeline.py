from scripts.export_opencode_admission_timeline import build_timeline


def test_timeline_separates_completed_inflight_and_unadmitted():
    plan = {'run_id': 'r', 'task_count': 3, 'concurrency': 2}
    admission = {
        'run_id': 'r', 'task_order': ['a', 'b', 'c'],
        'starts': {'a': 110.0, 'b': 115.0},
        'completed_first_seen': {'a': 130.0},
        'poll_interval_seconds': 5,
        'worker_start_proxy': 'workspace mtime',
        'completion_time_basis': 'first observer sighting',
        'observations': [
            {'observed_unix': 120, 'admitted': 2, 'active': 2, 'queued': 1},
            {'observed_unix': 135, 'admitted': 2, 'active': 1, 'queued': 1},
        ],
    }
    records = {'metadata': {'started_unix': 100.0}}
    budget = {'run_id': 'r', 'started_unix': 90.0,
              'actual_elapsed_seconds': 60.0, 'status': 'budget_censored'}
    result = build_timeline(plan, admission, records, budget)
    assert result['summary'] == {
        'admitted': 2, 'completed': 1, 'censored_inflight': 1,
        'censored_unadmitted': 1, 'queued_observations_after_full_admission': 2,
        'full_slots_in_those_observations': 1,
    }
    assert [row['status'] for row in result['tasks']] == [
        'completed', 'budget_censored_inflight', 'budget_censored_unadmitted']
    assert [row['queue_wait_proxy_seconds'] for row in result['tasks']] == [10.0, 15.0, None]
    assert result['tasks'][0]['active_duration_proxy_seconds'] == 20.0
    assert result['worker_admission_occupancy']['observed_seconds'] == 15.0
    assert result['worker_admission_occupancy']['occupied_slot_seconds'] == 30.0
    assert result['worker_admission_occupancy']['occupancy_fraction'] == 1.0
    assert result['worker_admission_occupancy']['tasks_admitted_after_initial_wave'] == 0


def test_timeline_measures_queued_worker_vacancy_without_claiming_gpu_idle():
    plan = {'run_id': 'r', 'task_count': 4, 'concurrency': 2}
    admission = {
        'run_id': 'r', 'task_order': ['a', 'b', 'c', 'd'],
        'starts': {'a': 110.0, 'b': 111.0, 'c': 136.0},
        'completed_first_seen': {'a': 130.0},
        'poll_interval_seconds': 5,
        'observations': [
            {'observed_unix': 120.0, 'admitted': 2, 'active': 2, 'queued': 2},
            {'observed_unix': 130.0, 'admitted': 2, 'active': 1, 'queued': 2},
            {'observed_unix': 140.0, 'admitted': 3, 'active': 2, 'queued': 1},
            {'observed_unix': 150.0, 'admitted': 3, 'active': 2, 'queued': 1},
        ],
    }
    records = {'metadata': {'started_unix': 100.0}}
    budget = {'run_id': 'r', 'started_unix': 90.0,
              'actual_elapsed_seconds': 60.0, 'status': 'budget_censored'}
    result = build_timeline(plan, admission, records, budget)
    occupancy = result['worker_admission_occupancy']
    assert occupancy['observed_seconds'] == 30.0
    assert occupancy['occupied_slot_seconds'] == 50.0
    assert occupancy['available_slot_seconds'] == 60.0
    assert occupancy['occupancy_fraction'] == 50 / 60
    assert occupancy['tasks_admitted_after_initial_wave'] == 1
