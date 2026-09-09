import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
import dashboard_local_research_status as dashboard


def _fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard, 'ARCHIVE', tmp_path)
    root = tmp_path / 'opencode_recovery_live_candidate_capture_20260909/coder9/executions/driver_start_v3'
    root.mkdir(parents=True)
    (root / 'LATEST.json').write_text(json.dumps({
        'execution_id': 'driver_start_v3', 'execution_valid': True,
        'full_panel_tasks': 15, 'finished_unix': 1000,
        'prediction_receipt': {'snapshot_id': 'new', 'available_queries': 4,
                               'expected_queries': 23, 'startup_inclusive_seconds': 300},
        'teacher_seconds_charged_separately': 3900,
    }))
    return root


def test_newer_prediction_does_not_inherit_older_checkpoint_score(tmp_path, monkeypatch):
    root = _fixture(tmp_path, monkeypatch)
    (root / 'HOST_SCORE_CURVE.json').write_text(json.dumps({'curve': [
        {'snapshot_id': 'old', 'top1_points': 2, 'top2_points': 3,
         'startup_inclusive_seconds': 200}]}))
    result = dashboard.recovery_early_snapshot('coder9')
    assert result['available_queries'] == 4
    assert result['score_status'] == 'pending'
    assert result['top1_points'] is None and result['top2_points'] is None
    assert result['curve'][0]['top2_points'] == 3


def test_score_bound_to_current_snapshot_is_available(tmp_path, monkeypatch):
    root = _fixture(tmp_path, monkeypatch)
    (root / 'HOST_SCORE_CURVE.json').write_text(json.dumps({'curve': [
        {'snapshot_id': 'new', 'top1_points': 1.5, 'top2_points': 2,
         'startup_inclusive_seconds': 300}]}))
    result = dashboard.recovery_early_snapshot('coder9')
    assert result['score_status'] == 'scored'
    assert result['top1_points'] == 1.5 and result['top2_points'] == 2
    assert result['expected_tasks'] == 15
    assert result['teacher_seconds'] == 3900


def _native_fixture(tmp_path, monkeypatch, *, state='running', snapshot_id='native-new',
                    score_rows=None, include_latest=True):
    """Create only the fixed host-side native capture files, never a run bundle."""
    monkeypatch.setattr(dashboard, 'ARCHIVE', tmp_path)
    root = tmp_path / dashboard.NATIVE_COMPACTION_CAPTURE_DIR / 'control'
    capture = root / 'capture'
    capture.mkdir(parents=True)
    config = {
        'run_id': dashboard.NATIVE_COMPACTION_ARMS['control'],
        'stage': 'text',
        'execution_id': 'v1',
        'output_root': str(capture),
    }
    (root / 'CONFIG.json').write_text(json.dumps(config))
    (capture / 'STATUS.json').write_text(json.dumps({
        'state': state, 'scan_count': 0 if state == 'capture_error' else 2,
        'started_unix': 1000,
    }))
    if include_latest:
        latest_root = capture / 'executions/v1'
        latest_root.mkdir(parents=True)
        (latest_root / 'LATEST.json').write_text(json.dumps({
            'execution_id': 'v1',
            'prediction_receipt': {
                'snapshot_id': snapshot_id,
                'available_queries': 23,
                'expected_queries': 23,
                'startup_inclusive_seconds': 12.5,
                'submission_durable_unix': 1012,
            },
        }))
        (latest_root / 'HOST_SCORE_CURVE.json').write_text(json.dumps({
            'curve': score_rows or [], 'errors': [],
        }))
    return capture


def test_native_capture_error_is_visible_without_inventing_a_score(tmp_path, monkeypatch):
    _native_fixture(tmp_path, monkeypatch, state='capture_error', include_latest=False)
    result = dashboard.native_compaction_early_snapshot('control')
    assert result['available'] is True
    assert result['capture_status'] == 'capture_error'
    assert 'warming' in result['capture_status_detail']
    assert result['prediction_available'] is False
    assert result['top1_points'] is None and result['top2_points'] is None


def test_native_stale_score_is_pending_and_does_not_become_zero(tmp_path, monkeypatch):
    _native_fixture(tmp_path, monkeypatch, score_rows=[{
        'snapshot_id': 'native-old', 'top1_points': 0, 'top2_points': 0,
        'denominator_tasks': 15,
    }])
    result = dashboard.native_compaction_early_snapshot('control')
    assert result['prediction_available'] is True
    assert result['score_status'] == 'pending'
    assert result['top1_points'] is None and result['top2_points'] is None


def test_native_score_is_bound_to_current_snapshot_and_original_denominator(tmp_path, monkeypatch):
    _native_fixture(tmp_path, monkeypatch, score_rows=[{
        'snapshot_id': 'native-new', 'top1_points': 4.0, 'top2_points': 5.0,
        'denominator_tasks': 15, 'available_queries': 23,
    }])
    result = dashboard.native_compaction_early_snapshot('control')
    assert result['score_status'] == 'scored'
    assert result['top1_points'] == 4.0 and result['top2_points'] == 5.0
    assert result['official_top1_points'] == 4.0
    assert result['expected_tasks'] == 15
    assert result['teacher_seconds'] == 0


def test_native_wrong_fixed_config_is_unavailable(tmp_path, monkeypatch):
    capture = _native_fixture(tmp_path, monkeypatch)
    config_path = capture.parent / 'CONFIG.json'
    config = json.loads(config_path.read_text())
    config['run_id'] = 'unexpected-run'
    config_path.write_text(json.dumps(config))
    result = dashboard.native_compaction_early_snapshot('control')
    assert result['available'] is False
    assert result['capture_status'] == 'invalid_config'
    assert result['score_status'] == 'unavailable'


def _early_hypothesis_fixture(tmp_path, monkeypatch, *, state='running',
                              snapshot_id='hypothesis-new', score_rows=None,
                              include_latest=True):
    """Create only the fixed early-hypothesis host capture sidecar."""
    monkeypatch.setattr(dashboard, 'ARCHIVE', tmp_path)
    root = tmp_path / dashboard.EARLY_HYPOTHESIS_CAPTURE_DIR / 'control'
    capture = root / 'capture'
    capture.mkdir(parents=True)
    config = {
        'run_id': dashboard.EARLY_HYPOTHESIS_ARMS['control'],
        'stage': 'text',
        'execution_id': 'v1',
        'output_root': str(capture),
    }
    (root / 'CONFIG.json').write_text(json.dumps(config))
    (capture / 'STATUS.json').write_text(json.dumps({
        'state': state, 'scan_count': 0 if state == 'capture_error' else 2,
        'started_unix': 1000,
    }))
    if include_latest:
        latest_root = capture / 'executions/v1'
        latest_root.mkdir(parents=True)
        (latest_root / 'LATEST.json').write_text(json.dumps({
            'execution_id': 'v1',
            'prediction_receipt': {
                'snapshot_id': snapshot_id,
                'available_queries': 23,
                'expected_queries': 23,
                'startup_inclusive_seconds': 12.5,
                'submission_durable_unix': 1012,
            },
        }))
        (latest_root / 'HOST_SCORE_CURVE.json').write_text(json.dumps({
            'curve': score_rows or [], 'errors': [],
        }))
    return capture


def test_early_hypothesis_stale_score_is_pending(tmp_path, monkeypatch):
    _early_hypothesis_fixture(tmp_path, monkeypatch, score_rows=[{
        'snapshot_id': 'hypothesis-old', 'top1_points': 3, 'top2_points': 4,
        'denominator_tasks': 15,
    }])
    result = dashboard.early_hypothesis_early_snapshot('control')
    assert result['available'] is True
    assert result['prediction_available'] is True
    assert result['score_status'] == 'pending'
    assert result['top1_points'] is None and result['top2_points'] is None
    assert result['scope'].startswith('separate immutable early-hypothesis')


def test_early_hypothesis_score_binds_current_snapshot_and_denominator(tmp_path, monkeypatch):
    _early_hypothesis_fixture(tmp_path, monkeypatch, score_rows=[{
        'snapshot_id': 'hypothesis-new', 'top1_points': 5.0, 'top2_points': 6.0,
        'denominator_tasks': 15,
    }])
    result = dashboard.early_hypothesis_early_snapshot('control')
    assert result['score_status'] == 'scored'
    assert result['top1_points'] == 5.0
    assert result['top2_points'] == 6.0
    assert result['official_top1_points'] == 5.0
    assert result['official_top2_points'] == 6.0


def test_early_hypothesis_wrong_fixed_config_is_unavailable(tmp_path, monkeypatch):
    capture = _early_hypothesis_fixture(tmp_path, monkeypatch)
    config_path = capture.parent / 'CONFIG.json'
    config = json.loads(config_path.read_text())
    config['run_id'] = 'unexpected-run'
    config_path.write_text(json.dumps(config))
    result = dashboard.early_hypothesis_early_snapshot('control')
    assert result['available'] is False
    assert result['capture_status'] == 'invalid_config'
    assert result['score_status'] == 'unavailable'
