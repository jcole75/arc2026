"""Current-work status must separate live four-L4 calibration from a failed one."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import dashboard_local_research_status as status


def save(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_vast_rlm30_live_requires_exact_helper_and_shows_host_score() -> None:
    run_id = 'opencode_rlm30_c16_l4_vast_20260913_v2'
    with TemporaryDirectory() as directory:
        root = Path(directory)
        archive = root / 'archive'
        work = root / 'work'
        run = archive / run_id
        save(run / 'DISPATCH_INTENT.json', {'lifecycle_deadline_unix': 4600,
                                           'lifecycle_seconds': 3600})
        save(run / 'STATUS.json', {'status': 'running'})
        save(run / 'RUNNER_COMMAND.json', {'argv': ['python3']})
        save(run / 'HARD_STOP_HELPER.json', {'pid': 12345})
        save(work / 'eval_out' / run_id / 'live_score/LIVE_SCORE.json', {
            'state': 'running', 'current': {'top1_query_hits': 1,
                                           'top2_query_hits': 2,
                                           'completed_tasks': 3},
        })
        with patch.object(status, 'ARCHIVE', archive), patch.object(status, 'ROOT', work):
            command = '--hard-stop-helper --ownership-marker ' + str(run / 'START_TRANSITION_ATTEMPTED.json')
            with patch.object(status, '_command', return_value=command), patch.object(status.time, 'time', return_value=2000):
                job = status._vast_rlm30_c16_job(run_id)
            assert job['status'] == 'running'
            assert job['official_top2_points'] == 2
            assert job['arc_score'] == 2 / 43
            assert job['process_active'] is True
            assert job['elapsed_seconds'] == 1000
            assert job['phase'] == 'Model and solver running'
            with patch.object(status, '_command', return_value='unrelated python process'):
                stale = status._vast_rlm30_c16_job(run_id)
            assert stale['status'] == 'inactive_without_terminal_receipt'
            assert stale['process_active'] is False


def test_vast_rlm30_all_worker_failure_is_not_a_model_score() -> None:
    run_id = 'opencode_rlm30_c16_l4_vast_20260913'
    with TemporaryDirectory() as directory:
        root = Path(directory)
        archive = root / 'archive'
        work = root / 'work'
        run = archive / run_id
        save(run / 'DISPATCH_INTENT.json', {'lifecycle_deadline_unix': 100})
        save(run / 'FINAL_RECEIPT.json', {'status': 'stopped', 'elapsed_seconds': 262})
        save(work / 'eval_out' / run_id / 'live_score/LIVE_SCORE.json', {
            'state': 'infrastructure_failure',
            'current': {'top1_query_hits': 0, 'top2_query_hits': 0,
                        'completed_tasks': 30},
        })
        with patch.object(status, 'ARCHIVE', archive), patch.object(status, 'ROOT', work):
            job = status._vast_rlm30_c16_job(run_id)
        assert job['status'] == 'infrastructure_failure'
        assert job['completed_tasks'] == 0
        assert job['error_recorded_tasks'] == 30
        assert job['arc_score'] is None
        assert job['score_status'] == 'infrastructure_failure'
