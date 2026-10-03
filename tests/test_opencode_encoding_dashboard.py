import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
from urllib.request import urlopen

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
sys.path.insert(0, str(Path(__file__).parents[1]))

spec = importlib.util.spec_from_file_location('encoding_dashboard', Path(__file__).parents[1] / 'scripts/serve_opencode_encoding_dashboard.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_rlvr_summary_refreshes_results_without_polling_full_traces(monkeypatch, tmp_path):
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    path=tmp_path/'eval_out/rlvr_public15_live.json'
    data={'generated_unix':1,'arms':[{'arm':'trained','status':'complete','top2_hits':4}],
          'details':{'trained/a':{'reasoning':['full archived trace']}},
          'recent_evaluations':[{'run_label':'R56','status':'running'}],
          'training_status':{'status':'invalid'}}
    write_json(path,data)
    first=module.rlvr_public_snapshot()
    assert 'details' not in first and first['arms'][0]['top2_hits']==4
    assert first is module.rlvr_public_snapshot()
    body=json.loads(module.qwen38_snapshot_body())
    assert body['recent_evaluations'][0]['run_label']=='R56'
    assert body['training_status']['status']=='invalid'
    assert json.loads(path.read_text())['details']==data['details']
    data['generated_unix']=2
    data['arms'][0]['top2_hits']=5
    write_json(path,data)
    assert module.rlvr_public_snapshot()['arms'][0]['top2_hits']==5


def test_qwen38_snapshot_cache_rejects_transient_partial_scan(monkeypatch, tmp_path):
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    good = {
        'generated_unix': 1,
        'arms': [{'run_id': f'run-{index}'} for index in range(10)],
    }
    partial = {'generated_unix': 2, 'arms': [{'run_id': 'run-0'}]}
    module._qwen38_snapshot_cache.update(body=None, expires=0.0, last_good=None)
    monkeypatch.setattr(module, 'qwen38_gh200_snapshot', lambda: good)
    assert len(json.loads(module.qwen38_snapshot_body())['arms']) == 10

    module._qwen38_snapshot_cache.update(body=None, expires=0.0)
    monkeypatch.setattr(module, 'qwen38_gh200_snapshot', lambda: partial)
    recovered = json.loads(module.qwen38_snapshot_body())
    assert len(recovered['arms']) == 10
    assert 'incomplete archive scan was rejected' in recovered['snapshot_warning']


def test_qwen38_expired_cache_returns_stale_body_and_refreshes_off_thread(monkeypatch, tmp_path):
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    started = []

    class FakeThread:
        def __init__(self, *, target, daemon):
            self.target = target
            self.daemon = daemon

        def start(self):
            started.append((self.target, self.daemon))

    cached = json.dumps({
        'generated_unix': 1,
        'arms': [{'run_id': f'run-{index}'} for index in range(10)],
    }).encode()
    module._qwen38_snapshot_cache.update(
        body=cached, expires=0.0, last_good=None, refreshing=False,
    )
    monkeypatch.setattr(module.threading, 'Thread', FakeThread)

    assert module.qwen38_snapshot_body() == cached
    assert module._qwen38_snapshot_cache['refreshing'] is True
    assert started == [(module._refresh_qwen38_snapshot_in_background, True)]


def test_qwen38_current_header_keeps_prepared_allocation_block_visible():
    html = (Path(__file__).parents[1] / 'dashboard/opencode-encodings.html').read_text()
    assert 'Current GH200 allocation confirmation' in html
    assert 'allocationCounts.running' in html
    assert 'allocationExperiment.purpose' in html
    assert 'paused behind current prompt run' in html


def test_rlvr_live_snapshot_preserves_work_and_deduplicates_training_arm(monkeypatch, tmp_path):
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    arm = {'arm': 'rlvr-training', 'status': 'running', 'complete_tasks': 63}
    work = {'run_id': 'r27', 'phase': 'updating', 'completed_updates': 63}
    write_json(tmp_path / 'eval_out/rlvr_public15_live.json', {
        'generated_unix': module.time.time(), 'arms': [arm], 'current_work': work,
    })
    monkeypatch.setitem(module._qwen38_snapshot_cache, 'last_good', {
        'arms': [dict(arm, complete_tasks=62), {'arm': 'history', 'status': 'complete'}],
    })
    result = json.loads(module.qwen38_snapshot_body())
    assert result['rlvr_current_work'] == work
    assert result['arms'] == [arm, {'arm': 'history', 'status': 'complete'}]
    assert result['snapshot_warning'] is None


def test_score_timeline_body_reuses_archive_heavy_projection(monkeypatch):
    calls = []
    module._score_timelines_cache.update(body=None, expires=0.0)
    monkeypatch.setattr(module, 'score_timelines_snapshot',
                        lambda: calls.append(True) or {'series': [], 'notes': []})
    assert module.score_timelines_body() == module.score_timelines_body()
    assert len(calls) == 1


def test_all9b_training_panel_is_receipt_gated_and_label_safe():
    payload = module.rlm_all9b_training_snapshot()
    assert payload['run_id'] == 'opencode_rlm_all9b_training15_20260908'
    assert payload['scope'] == 'PUBLIC TRAINING'
    assert payload['training_only'] is True
    assert payload['labels_used_only_host_side'] is True
    assert payload['source']['challenge_sha256'] == (
        '8da48cdb70c3525764b6a5ae10be0db26df0163cbe6eee60c800898ead403dc0'
    )
    if payload.get('visible'):
        assert payload.get('activated') is True
        assert [arm['arm'] for arm in payload.get('arms', [])] == ['text']
        assert 'Qwen3.5-9B' in payload.get('arms', [{}])[0].get('title', '')


def test_all9b_dashboard_html_starts_hidden_and_polls_explicit_route():
    html = (Path(__file__).parents[1] / 'dashboard/opencode-encodings.html').read_text()
    assert '<section id="rlm-all9b-current-section" hidden>' in html
    assert '<a hidden id="rlm-all9b-nav"' in html
    assert '/api/gh200-rlm-all9b-training15' in html
    assert "loadResearchTask('rlmall9b','text'" in html
    assert 'Retired before inference' in html
    assert 'Historical artifacts remain preserved' in html


def _write_all9b_public_eval_fixture(tmp_path, *, receipt_plan_sha=None,
                                     score_panel_ids=None):
    control = tmp_path / 'all9b-public'
    control.mkdir(parents=True)
    task_ids = [f'task{i:02d}' for i in range(15)]
    challenges = {
        task_id: {
            'train': [],
            'test': [{'input': [[0]]}] * (2 if i < 8 else 1),
        }
        for i, task_id in enumerate(task_ids)
    }
    challenges_path = control / 'challenges.json'
    challenges_path.write_text(json.dumps(challenges))
    plan = {
        'run_id': 'opencode_rlm_all9b_random15_20260908',
        'public_eval_single_arm': True,
        'public_eval_comparison': False,
        'arms': [{'name': 'text', 'vision': False}],
        'model': 'Qwen3.5-9B BF16',
        'panel': 'random15',
        'task_ids': task_ids,
        'task_count': 15,
        'query_count': 23,
        'concurrency': 15,
        'challenge_sha256': hashlib.sha256(challenges_path.read_bytes()).hexdigest(),
        'known_training_collection_overlap_ids': ['task01'],
        'exposure_limitation': 'one prior training overlap disclosed',
    }
    plan_path = control / 'PLAN.json'
    plan_path.write_text(json.dumps(plan))
    plan_sha = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    receipt = {
        'run_id': 'opencode_rlm_all9b_random15_20260908',
        'pid': 1234,
        'plan_sha256': receipt_plan_sha if receipt_plan_sha is not None else plan_sha,
    }
    (control / 'DISPATCH_RECEIPT.json').write_text(json.dumps(receipt))
    score = {
        'status': 'running',
        'panel_ids': score_panel_ids if score_panel_ids is not None else task_ids,
        'arms': {
            'text': {
                'status': 'running',
                'complete_tasks': 0,
                'official_top1_points': 0.0,
                'official_top2_points': 7.0,
                'task_rows': [],
            },
        },
    }
    (control / 'live_score').mkdir()
    (control / 'live_score/LIVE_SCORE.json').write_text(json.dumps(score))
    (control / 'LIVE_STATUS.json').write_text(json.dumps({'status': 'running'}))
    return control, plan_sha, task_ids


def test_all9b_public_eval_rejects_old_shape_and_wrong_receipt_hash(monkeypatch, tmp_path):
    control = tmp_path / 'old'
    control.mkdir()
    (control / 'PLAN.json').write_text(json.dumps({
        'run_id': 'opencode_rlm_all9b_random15_20260908',
        'public_eval_comparison': True,
        'arms': [{'name': 'original'}, {'name': 'rlm'}],
    }))
    monkeypatch.setattr(module, 'RLM_ALL9B_PUBLIC_EVAL_CONTROL', control)
    payload = module.rlm_all9b_public_eval_snapshot()
    assert payload['status'] == 'prepared'
    assert payload['plan_valid'] is False
    assert payload['source']['task_ids'] == []
    assert payload['official_top2_points'] is None

    control, plan_sha, _ = _write_all9b_public_eval_fixture(
        tmp_path / 'wrong-receipt', receipt_plan_sha='wrong',
    )
    monkeypatch.setattr(module, 'RLM_ALL9B_PUBLIC_EVAL_CONTROL', control)
    payload = module.rlm_all9b_public_eval_snapshot()
    assert payload['plan_valid'] is True
    assert payload['receipt_plan_valid'] is False
    assert payload['dispatch_receipt_valid'] is False
    assert payload['status'] == 'prepared'
    assert payload['official_top2_points'] is None
    assert plan_sha != 'wrong'


def test_all9b_public_eval_rejects_score_from_different_panel(monkeypatch, tmp_path):
    control, _plan_sha, task_ids = _write_all9b_public_eval_fixture(
        tmp_path / 'wrong-panel', score_panel_ids=['different-panel'],
    )
    monkeypatch.setattr(module, 'RLM_ALL9B_PUBLIC_EVAL_CONTROL', control)
    # The score-binding fixture is intentionally live-like, but its lifecycle
    # must not inherit TERMINAL/COMPLETED markers from a real archive.
    monkeypatch.setattr(module, 'RLM_ALL9B_PUBLIC_EVAL_ARCHIVE', tmp_path / 'empty-archive')
    payload = module.rlm_all9b_public_eval_snapshot()
    assert payload['dispatch_receipt_valid'] is True
    assert payload['score_binding_valid'] is False
    assert payload['status'] == 'running'
    assert payload['official_top2_points'] is None
    assert payload['source']['task_ids'] == task_ids
    assert all(row['status'] == 'running' for row in payload['rows'])


def test_all9b_public_eval_dashboard_html_identifies_single_arm_provenance():
    html = (Path(__file__).parents[1] / 'dashboard/opencode-encodings.html').read_text()
    assert 'id="rlm-all9b-public-eval-current-section"' in html
    assert '/api/gh200-rlm-all9b-public-eval15' in html
    assert "loadResearchTask(\\'rlmall9bpublic\\'" in html
    assert 'prior training overlap' in html
    assert 'official task-macro equivalents' in html
    assert 'prepared until corrected plan and matching dispatch receipt' in html



def _write_nonthinking_public_eval_fixture(tmp_path, *, receipt_plan_sha=None,
                                           score_panel_ids=None):
    control = tmp_path / 'nonthinking-public'
    control.mkdir(parents=True)
    task_ids = [f'task{i:02d}' for i in range(15)]
    challenges = {
        task_id: {
            'train': [],
            'test': [{'input': [[0]]}] * (2 if i < 8 else 1),
        }
        for i, task_id in enumerate(task_ids)
    }
    challenges_path = control / 'challenges.json'
    challenges_path.write_text(json.dumps(challenges))
    plan = {
        'run_id': 'opencode_rlm_nonthinking_summary_random15_20260908',
        'public_eval_single_arm': True,
        'public_eval_comparison': False,
        'arms': [{'name': 'text', 'vision': False,
                  'compaction_policy': 'qwen27_nonthinking_matched'}],
        'model': 'Qwen3.8-27B NVFP4',
        'panel': 'random15',
        'task_ids': task_ids,
        'task_count': 15,
        'query_count': 23,
        'concurrency': 15,
        'challenge_sha256': hashlib.sha256(challenges_path.read_bytes()).hexdigest(),
        'known_training_collection_overlap_ids': ['task01'],
        'exposure_limitation': 'one prior training overlap disclosed',
        'root_thinking_preserved': True,
    }
    plan_path = control / 'PLAN.json'
    plan_path.write_text(json.dumps(plan))
    plan_sha = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    receipt = {
        'run_id': 'opencode_rlm_nonthinking_summary_random15_20260908',
        'pid': 5678,
        'plan_sha256': receipt_plan_sha if receipt_plan_sha is not None else plan_sha,
    }
    (control / 'DISPATCH_RECEIPT.json').write_text(json.dumps(receipt))
    score = {
        'status': 'running',
        'panel_ids': score_panel_ids if score_panel_ids is not None else task_ids,
        'arms': {
            'text': {
                'status': 'running',
                'complete_tasks': 0,
                'official_top1_points': 0.0,
                'official_top2_points': 0.0,
                'task_rows': [],
            },
        },
    }
    (control / 'live_score').mkdir()
    (control / 'live_score/LIVE_SCORE.json').write_text(json.dumps(score))
    (control / 'LIVE_STATUS.json').write_text(json.dumps({'status': 'running'}))
    return control, plan_sha, task_ids


def test_nonthinking_public_eval_prepared_until_strict_receipt(monkeypatch, tmp_path):
    control, plan_sha, task_ids = _write_nonthinking_public_eval_fixture(tmp_path)
    monkeypatch.setattr(module, 'RLM_NONTHINKING_PUBLIC_EVAL_CONTROL', control)
    # Keep the live public archive's terminal markers from contaminating this
    # temporary lifecycle fixture.
    monkeypatch.setattr(module, 'RLM_NONTHINKING_PUBLIC_EVAL_ARCHIVE', tmp_path / 'empty-archive')
    payload = module.rlm_nonthinking_public_eval_snapshot()
    assert payload['run_id'] == 'opencode_rlm_nonthinking_summary_random15_20260908'
    assert payload['model'] == 'Qwen3.8-27B NVFP4'
    assert payload['plan_valid'] is True
    assert payload['dispatch_receipt_valid'] is True
    assert payload['status'] == 'running'
    assert payload['source']['task_ids'] == task_ids
    assert 'qwen27_nonthinking_matched' in payload['provenance']
    assert 'Root thinking policy remains unchanged' in payload['provenance']
    assert payload['official_top2_points'] == 0.0
    assert plan_sha == payload['plan_sha256']



def test_nonthinking_public_eval_projects_queued_receipt(monkeypatch, tmp_path):
    control, _plan_sha, _task_ids = _write_nonthinking_public_eval_fixture(tmp_path)
    score_path = control / 'live_score' / 'LIVE_SCORE.json'
    score = json.loads(score_path.read_text())
    score['status'] = 'queued'
    score_path.write_text(json.dumps(score))
    (control / 'LIVE_STATUS.json').write_text(json.dumps({'status': 'queued'}))
    monkeypatch.setattr(module, 'RLM_NONTHINKING_PUBLIC_EVAL_CONTROL', control)
    monkeypatch.setattr(module, 'RLM_NONTHINKING_PUBLIC_EVAL_ARCHIVE', tmp_path / 'empty-archive')
    payload = module.rlm_nonthinking_public_eval_snapshot()
    assert payload['dispatch_receipt_valid'] is True
    assert payload['status'] == 'queued'
    assert payload['state']['active'] is True
    assert payload['completed_tasks'] == 0
    assert payload['official_top2_points'] == 0.0


def test_nonthinking_public_eval_rejects_wrong_receipt_and_panel(monkeypatch, tmp_path):
    control, _plan_sha, task_ids = _write_nonthinking_public_eval_fixture(
        tmp_path / 'wrong-receipt', receipt_plan_sha='wrong',
    )
    monkeypatch.setattr(module, 'RLM_NONTHINKING_PUBLIC_EVAL_CONTROL', control)
    monkeypatch.setattr(module, 'RLM_NONTHINKING_PUBLIC_EVAL_ARCHIVE', tmp_path / 'empty-archive')
    payload = module.rlm_nonthinking_public_eval_snapshot()
    assert payload['plan_valid'] is True
    assert payload['receipt_plan_valid'] is False
    assert payload['dispatch_receipt_valid'] is False
    assert payload['status'] == 'prepared'
    assert payload['official_top2_points'] is None

    control, _plan_sha, task_ids = _write_nonthinking_public_eval_fixture(
        tmp_path / 'wrong-panel', score_panel_ids=['not-a-task'],
    )
    monkeypatch.setattr(module, 'RLM_NONTHINKING_PUBLIC_EVAL_CONTROL', control)
    monkeypatch.setattr(module, 'RLM_NONTHINKING_PUBLIC_EVAL_ARCHIVE', tmp_path / 'empty-archive')
    payload = module.rlm_nonthinking_public_eval_snapshot()
    assert payload['dispatch_receipt_valid'] is True
    assert payload['score_binding_valid'] is False
    assert payload['status'] == 'running'
    assert payload['official_top2_points'] is None
    assert payload['source']['task_ids'] == task_ids


def test_nonthinking_public_eval_task_detail_routes_to_evaluation_panel(monkeypatch, tmp_path):
    run_id = 'opencode_rlm_nonthinking_summary_random15_20260908'
    control = tmp_path / 'eval_out' / run_id
    control.mkdir(parents=True)
    task_ids = [f'task{i:02d}' for i in range(15)]
    challenges = {task_id: {'train': [], 'test': [{'input': [[0]]}]}
                  for task_id in task_ids}
    challenge_path = control / 'challenges.json'
    challenge_path.write_text(json.dumps(challenges))
    plan = {
        'run_id': run_id,
        'public_eval_single_arm': True,
        'public_eval_comparison': False,
        'arms': [{'name': 'text'}],
        'task_ids': task_ids,
        'task_count': 15,
        'query_count': 15,
        'challenge_sha256': hashlib.sha256(challenge_path.read_bytes()).hexdigest(),
    }
    (control / 'PLAN.json').write_text(json.dumps(plan))
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    monkeypatch.setattr(module, 'RESEARCH_ARCHIVE_ROOT', tmp_path / 'archive')
    detail = module.research_task_detail('rlmnonthinkingpublic', 'text', 'task00')
    assert detail['task_id'] == 'task00'
    assert detail['arm'] == 'text'
    assert detail['provenance'].startswith('Public EVALUATION task · Qwen3.8-27B NVFP4')
    assert detail['gold'] is None



def test_nonthinking_public_eval_http_route_projects_queued_snapshot(monkeypatch, tmp_path):
    control, _plan_sha, _task_ids = _write_nonthinking_public_eval_fixture(tmp_path)
    score_path = control / 'live_score' / 'LIVE_SCORE.json'
    score = json.loads(score_path.read_text())
    score['status'] = 'queued'
    score_path.write_text(json.dumps(score))
    (control / 'LIVE_STATUS.json').write_text(json.dumps({'status': 'queued'}))
    monkeypatch.setattr(module, 'RLM_NONTHINKING_PUBLIC_EVAL_CONTROL', control)
    monkeypatch.setattr(module, 'RLM_NONTHINKING_PUBLIC_EVAL_ARCHIVE', tmp_path / 'empty-archive')
    server = module.ThreadingHTTPServer(('127.0.0.1', 0), module.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(
            f'http://127.0.0.1:{server.server_port}/api/gh200-rlm-nonthinking-public-eval15',
            timeout=5,
        ) as response:
            payload = json.loads(response.read())
        assert payload['run'] == 'rlmnonthinkingpublic'
        assert payload['status'] == 'queued'
        assert payload['model'] == 'Qwen3.8-27B NVFP4'
        assert payload['dispatch_receipt_valid'] is True
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_nonthinking_public_eval_dashboard_html_identifies_provenance_and_route():
    html = (Path(__file__).parents[1] / 'dashboard/opencode-encodings.html').read_text()
    assert 'id="rlm-nonthinking-public-eval-current-section"' in html
    assert 'Qwen3.8-27B NVFP4 RLM · random15 · nonthinking compaction' in html
    assert '/api/gh200-rlm-nonthinking-public-eval15' in html
    assert "loadResearchTask(\\'rlmnonthinkingpublic\\'" in html
    assert 'root thinking policy remains unchanged' in html


def test_scores_hidden_until_matching_assessment_exists(tmp_path):
    panel = tmp_path / 'development'
    panel.mkdir()
    scores = panel / 'scores.json'
    scores.write_text(json.dumps({'labels_used_only_after_all_arms_frozen': True,
                                 'panel': 'development', 'results': {}}))
    assert module.score_view(tmp_path, 'development') is None
    assessment = {'status': 'ENCODING_STAGE_ASSESSED', 'panel': 'development',
                  'scores_sha256': 'wrong', 'selected_encoding': None, 'candidate_results': {}}
    (panel / 'assessment.json').write_text(json.dumps(assessment))
    assert module.score_view(tmp_path, 'development') is None
    assessment['scores_sha256'] = hashlib.sha256(scores.read_bytes()).hexdigest()
    (panel / 'assessment.json').write_text(json.dumps(assessment))
    assert module.score_view(tmp_path, 'development') is not None


def _make_early_dashboard_artifacts(tmp_path, *, with_score=True, with_completion=True):
    """Create real publisher/scorer artifacts for the dashboard projection tests."""
    from scripts import opencode_early_answer_worker as early_worker
    from scripts import opencode_early_submission as publisher
    from scripts import score_opencode_early_submission as scorer

    challenges = {
        'abcdef12': {
            'train': [{'input': [[1]], 'output': [[2]]}],
            'test': [{'input': [[4]]}],
        },
    }
    challenges_path = tmp_path / 'challenges.json'
    challenges_path.write_text(json.dumps(challenges))
    worker_root = tmp_path / 'worker'
    checkpoint_root = tmp_path / 'checkpoints'
    score_root = tmp_path / 'scores'
    run_id = 'dashboard-early-test'
    source = b'def transform(grid):\n    return [[(cell + 1) % 10 for cell in row] for row in grid]\n'
    config = early_worker.WorkerConfig()
    result = early_worker.run_worker({
        'schema_version': early_worker.REQUEST_SCHEMA_VERSION,
        'run_id': run_id,
        'task_id': 'abcdef12',
        'snapshot_ordinal': 0,
        'source_state': 'nonstub_executable',
        'source_bytes': source,
        'source_sha256': hashlib.sha256(source).hexdigest(),
        'training_metrics': {
            'exact_pairs': 1, 'pair_count': 1, 'cell_correct': 1, 'cell_count': 1,
        },
        'training_verifier_sha256': None,
        'challenge_manifest_sha256': hashlib.sha256(challenges_path.read_bytes()).hexdigest(),
        'query_specs': [{'test_index': 0, 'input': [[4]]}],
        'source_observed_unix': 100.0,
        'task_terminal_at_source_observation': False,
        'lifecycle_evidence': 'in_process_evaluator_event',
        'execution_policy_sha256': config.sha256(),
    }, worker_root, config)
    assert result['status'] in {'published', 'published_partial'}
    publish_options = {
        'worker_root': worker_root,
        'output_root': checkpoint_root,
        'challenges_path': challenges_path,
        'run_id': run_id,
        'run_started_unix': 90.0,
    }
    checkpoint = publisher.publish_submission(**publish_options)
    score = None
    if with_score:
        solutions_path = tmp_path / 'solutions.json'
        solutions_path.write_text(json.dumps({'abcdef12': [[[5]]]}))
        score = scorer.score_checkpoint(
            checkpoint_dir=Path(checkpoint['submission_path']).parent,
            solutions_path=solutions_path,
            output_root=score_root,
        )
    completion_path = None
    if with_completion:
        completion_path = tmp_path / 'LIVE_STATUS.json'
        completion_path.write_text(json.dumps({
            'status': 'complete', 'completed_tasks': 1, 'expected_tasks': 1,
            'completed_queries': 1, 'final': True,
        }))
    metadata = {
        'schema_version': 'opencode-early-submission-dashboard-v1',
        'enabled': True,
        'run_id': run_id,
        'title': 'PUBLIC EVALUATION · early answers',
        'scope': 'PUBLIC EVALUATION',
        'provenance': 'fixed test panel; host-only score receipt',
        'model': 'test model',
        'expected_tasks': 1,
        'expected_queries': 1,
        'checkpoint_root': str(checkpoint_root),
        'worker_root': str(worker_root),
        'host_score_root': str(score_root) if with_score else None,
        'task_completion_path': str(completion_path) if completion_path else None,
        'leaderboard_eligible': False,
    }
    return metadata, checkpoint, score


def test_early_submission_dashboard_requires_explicit_opt_in(monkeypatch, tmp_path):
    metadata, _checkpoint, _score = _make_early_dashboard_artifacts(tmp_path)
    # The artifacts exist, but an absent metadata registry must not cause the
    # dashboard to scan or infer them.
    metadata_path = tmp_path / 'not_declared.json'
    monkeypatch.setattr(module, 'EARLY_SUBMISSION_METADATA', metadata_path)
    snapshot = module.early_submission_snapshot()
    assert snapshot['opt_in'] is False
    assert snapshot['status'] == 'unavailable'
    assert snapshot['score'] is None


def test_l4_9b_early_pilot_template_is_inactive_and_matches_controller_paths(tmp_path):
    plan = json.loads((Path(__file__).parents[1] /
                       'eval_out/opencode_rlm_qwen35_9b_training15_l4_20260908/PLAN.json').read_text())
    pilot_root = tmp_path / 'pilot-root'
    bundle_root = tmp_path / 'frozen-bundle'
    score_root = tmp_path / 'host-scores'
    metadata = module.early_submission_l4_pilot_metadata_template(
        plan, pilot_root, bundle_root, host_score_root=score_root,
    )

    assert metadata['enabled'] is False
    assert metadata['status'] == 'prepared_not_dispatched'
    assert metadata['run_id'] == plan['run_id']
    assert metadata['scope'] == 'PUBLIC TRAINING'
    assert metadata['leaderboard_eligible'] is False
    assert metadata['progress_root'] == str(pilot_root / 'early_queue')
    assert metadata['consumer_root'] == str(pilot_root / 'early_worker')
    assert metadata['worker_root'] == str(pilot_root / 'early_worker' / 'worker')
    assert metadata['checkpoint_root'] == str(pilot_root / 'early_checkpoints')
    assert metadata['records_path'] == str(pilot_root / 'pilot' / 'records.json')
    assert metadata['task_completion_path'] == str(pilot_root / 'FINAL_STATUS.json')
    assert metadata['challenges_path'] == str(bundle_root / 'challenges.json')
    assert metadata['host_score_root'] == str(score_root)


def test_early_submission_dashboard_separates_capture_rejection_training_and_host_score(
    monkeypatch, tmp_path,
):
    metadata, _checkpoint, _score = _make_early_dashboard_artifacts(tmp_path)
    challenges_path = tmp_path / 'challenges.json'
    queue_root = tmp_path / 'early_queue'
    marker_dir = queue_root / 'requests' / 'abcdef12'
    marker_dir.mkdir(parents=True)
    (marker_dir / 'source.COMPLETE.json').write_text(json.dumps({
        'status': 'complete', 'task_id': 'abcdef12',
    }))
    worker_root = Path(metadata['worker_root'])
    failure_root = worker_root / 'failures'
    failure_root.mkdir(parents=True)
    (failure_root / 'reject.receipt.json').write_text(json.dumps({
        'status': 'rejected', 'failure_kind': 'candidate_rejection',
        'task_id': 'abcdef12',
    }))
    metrics_root = worker_root / 'training_metrics' / 'abcdef12'
    metrics_root.mkdir(parents=True)
    (metrics_root / 'request.policy.json').write_text(json.dumps({
        'schema_version': 'opencode-early-answer-training-metrics-v1',
        'training_metrics': {'exact_pairs': 1, 'pair_count': 1,
                             'cell_correct': 1, 'cell_count': 1},
        'training_metrics_provenance': {'query_labels_loaded': False},
    }))
    records_path = tmp_path / 'records.json'
    records_path.write_text(json.dumps({'records': [{
        'task_id': 'abcdef12', 'training_ok_final': True,
    }]}))
    metadata.update({
        'challenges_path': str(challenges_path),
        'progress_root': str(queue_root),
        'consumer_root': str(tmp_path / 'consumer'),
        'records_path': str(records_path),
    })
    metadata_path = tmp_path / 'EARLY_SUBMISSION_DASHBOARD.json'
    metadata_path.write_text(json.dumps(metadata))
    monkeypatch.setattr(module, 'EARLY_SUBMISSION_METADATA', metadata_path)

    snapshot = module.early_submission_snapshot()
    progress = snapshot['progress']
    row = progress['rows'][0]
    assert progress['source_snapshots'] == 1
    assert progress['candidate_published'] == 1
    assert progress['candidate_rejected'] == 1
    assert progress['training_verified_tasks'] == 1
    assert progress['training_checked_tasks'] == 1
    assert progress['training_pass_tasks'] == 1
    assert progress['training_failed_tasks'] == 0
    assert progress['completed_tasks'] == 1
    assert row['candidate_state'] == 'candidate_published'
    assert row['training_verification'] == 'pass'
    assert row['training_passes'] == 1
    assert row['training_failures'] == 0
    assert row['task_record'] == 'complete'
    assert row['available_queries'] == 1
    assert row['official_top1_points'] == 1.0
    assert row['official_top2_points'] == 1.0


def test_early_dashboard_distinguishes_checked_failure_and_interim_records(
    monkeypatch, tmp_path,
):
    metadata, _checkpoint, _score = _make_early_dashboard_artifacts(
        tmp_path, with_score=False, with_completion=False,
    )
    metrics_root = Path(metadata['worker_root']) / 'training_metrics' / 'abcdef12'
    metrics_root.mkdir(parents=True)
    (metrics_root / 'failed.json').write_text(json.dumps({
        'schema_version': 'opencode-early-answer-training-metrics-v1',
        'training_metrics': {'exact_pairs': 0, 'pair_count': 1,
                             'cell_correct': 0, 'cell_count': 1},
        'training_metrics_provenance': {'query_labels_loaded': False},
    }))
    records_path = tmp_path / 'records.json'
    records_path.write_text(json.dumps({'records': [{
        'task_id': 'abcdef12', 'status': 'complete',
    }]}))
    status_path = tmp_path / 'CONTROLLER_STATUS.json'
    status_path.write_text(json.dumps({
        'status': 'running', 'completed_tasks': None,
        'expected_tasks': 1, 'terminal': False,
    }))
    metadata.update({
        'records_path': str(records_path),
        'task_completion_path': str(status_path),
    })
    metadata_path = tmp_path / 'EARLY_SUBMISSION_DASHBOARD.json'
    metadata_path.write_text(json.dumps(metadata))
    monkeypatch.setattr(module, 'EARLY_SUBMISSION_METADATA', metadata_path)

    snapshot = module.early_submission_snapshot()
    progress = snapshot['progress']
    row = progress['rows'][0]
    assert progress['training_checked_tasks'] == 1
    assert progress['training_pass_tasks'] == 0
    assert progress['training_failed_tasks'] == 1
    assert progress['training_verified_tasks'] == 0
    assert row['training_verification'] == 'checked_fail'
    assert row['training_passes'] == 0
    assert row['training_failures'] == 1
    assert row['task_record'] == 'complete'
    assert snapshot['task_completion']['status'] == 'running'
    assert snapshot['task_completion']['completed_tasks'] == 1
    assert snapshot['task_completion']['source'].startswith('declared records_path')


def test_early_submission_dashboard_projects_real_publisher_and_host_score(monkeypatch, tmp_path):
    metadata, checkpoint, score = _make_early_dashboard_artifacts(tmp_path)
    metadata_path = tmp_path / 'EARLY_SUBMISSION_DASHBOARD.json'
    metadata_path.write_text(json.dumps(metadata))
    monkeypatch.setattr(module, 'EARLY_SUBMISSION_METADATA', metadata_path)

    snapshot = module.early_submission_snapshot()

    assert snapshot['opt_in'] is True
    assert snapshot['status'] == 'complete'
    assert snapshot['scope'] == 'PUBLIC EVALUATION'
    assert snapshot['leaderboard_eligible'] is False
    assert snapshot['prediction_available'] == {
        'queries': 1, 'expected_queries': 1, 'tasks': 1, 'expected_tasks': 1,
    }
    # Task terminality comes from the declared run status, independently of
    # the publisher's selected-answer availability.
    assert snapshot['task_completion']['status'] == 'complete'
    assert snapshot['checkpoint']['snapshot_id'] == checkpoint['snapshot_id']
    assert snapshot['checkpoint']['startup_inclusive_seconds'] >= 10
    assert snapshot['score']['official_top1_points'] == score['top1_points'] == 1.0
    assert snapshot['score']['official_top2_points'] == score['top2_points'] == 1.0
    assert snapshot['score']['official_top1_rate'] == 1.0
    assert snapshot['score']['official_top2_rate'] == 1.0
    assert snapshot['score']['full_denominator'] is True
    candidate = snapshot['candidates']['selected'][0]
    assert candidate['source_sha256']
    assert candidate['training_metrics'] == {
        'exact_pairs': 1, 'pair_count': 1, 'cell_correct': 1, 'cell_count': 1,
    }
    assert snapshot['candidates']['training_metrics_available'] is True


def test_early_submission_dashboard_projects_deduplicated_tokens_and_task_time(
    monkeypatch, tmp_path,
):
    metadata, _checkpoint, _score = _make_early_dashboard_artifacts(tmp_path)
    records_path = tmp_path / 'records.json'
    stage = {
        'name': 'solver', 'seconds': 12.0,
        'model_result': {
            'usage': {'input_tokens': 100, 'output_tokens': 20, 'total_tokens': 120},
            'usage_accounting': {
                'scope': 'completed_steps_only',
                'interrupted_generation_tokens_included': False,
            },
        },
    }
    # Two query rows carry the same task execution and native stage trace.
    # The dashboard must count the provider usage and seconds once.
    records_path.write_text(json.dumps({'records': [
        {'task_id': 'abcdef12', 'test_index': 0, 'training_ok_final': True,
         'seconds': 12.5, 'stages': [stage]},
        {'task_id': 'abcdef12', 'test_index': 0, 'training_ok_final': True,
         'seconds': 12.5, 'stages': [stage]},
    ]}))
    metadata.update({'records_path': str(records_path), 'concurrency': 15})
    metadata_path = tmp_path / 'EARLY_SUBMISSION_DASHBOARD.json'
    metadata_path.write_text(json.dumps(metadata))
    monkeypatch.setattr(module, 'EARLY_SUBMISSION_METADATA', metadata_path)

    snapshot = module.early_submission_snapshot()

    assert snapshot['concurrency'] == 15
    assert snapshot['configured_concurrency'] == 15
    assert snapshot['observed_concurrency'] is None
    assert snapshot['tokens']['prompt'] == 100
    assert snapshot['tokens']['completion'] == 20
    assert snapshot['tokens']['total'] == 120
    assert snapshot['tokens']['available'] is True
    assert snapshot['tokens']['incomplete'] is True
    assert snapshot['tokens_per_completed_item'] == 120
    assert snapshot['solver_seconds_total'] == 12.5
    row = snapshot['progress']['rows'][0]
    assert row['seconds'] == 12.5
    assert row['tokens'] == {'prompt': 100, 'completion': 20, 'total': 120}
    assert row['token_usage_incomplete'] is True
    assert row['tokens_per_completed_item'] == 120


def test_early_submission_dashboard_keeps_score_unavailable_without_receipt(monkeypatch, tmp_path):
    metadata, _checkpoint, _score = _make_early_dashboard_artifacts(
        tmp_path, with_score=False, with_completion=False,
    )
    metadata_path = tmp_path / 'EARLY_SUBMISSION_DASHBOARD.json'
    metadata_path.write_text(json.dumps(metadata))
    monkeypatch.setattr(module, 'EARLY_SUBMISSION_METADATA', metadata_path)

    snapshot = module.early_submission_snapshot()

    assert snapshot['status'] == 'checkpoint_available'
    assert snapshot['prediction_available']['queries'] == 1
    assert snapshot['task_completion']['status'] == 'unknown'
    assert snapshot['score'] is None


def test_early_submission_dashboard_uses_only_fresh_declared_sync_health_for_running(
    monkeypatch, tmp_path,
):
    metadata, _checkpoint, _score = _make_early_dashboard_artifacts(
        tmp_path, with_score=False, with_completion=False,
    )
    health_path = tmp_path / 'SYNC_HEALTH.json'
    health_path.write_text(json.dumps({
        'status': 'running', 'observed_unix': module.time.time(),
        'controller_status': {'status': 'running', 'stale': False},
    }))
    metadata['sync_health_path'] = str(health_path)
    metadata_path = tmp_path / 'EARLY_SUBMISSION_DASHBOARD.json'
    metadata_path.write_text(json.dumps(metadata))
    monkeypatch.setattr(module, 'EARLY_SUBMISSION_METADATA', metadata_path)

    running = module.early_submission_snapshot()
    assert running['status'] == 'running'
    assert running['task_completion']['status'] == 'running'
    assert running['runtime_health']['status'] == 'running'

    health_path.write_text(json.dumps({
        'status': 'running', 'observed_unix': 0,
        'controller_status': {'status': 'running', 'stale': False},
    }))
    stale = module.early_submission_snapshot()
    assert stale['task_completion']['status'] == 'unknown'
    assert stale['runtime_health'] is None


def test_local_early_pair_timing_separates_shared_sequence_and_arm_intervals(
    monkeypatch, tmp_path,
):
    """The local pair uses the shared server clock without charging peer wait to an arm."""
    pair = tmp_path / 'local-pair'
    server_clock = pair / 'SERVER_CLOCK.json'
    write_json(server_clock, {
        'launch_started_unix': 100.0,
        'server_ready_unix': 110.0,
        'slots': 4,
        'slot_context': 131072,
    })
    runs = {}
    for arm, started, dispatched in (
        ('control', 112.0, 115.0), ('early_source', 126.0, 127.0),
    ):
        archive = pair / arm
        archive.mkdir(parents=True)
        arm_clock = archive / 'ARM_CLOCK.json'
        write_json(arm_clock, {
            'arm': arm,
            'arm_started_unix': started,
            'generation_dispatched_unix': dispatched,
            'server_launch_unix': 100.0,
            'server_ready_unix': 110.0,
            'server_startup_seconds': 10.0,
        })
        write_json(archive / 'DISPATCH.json', {
            'run_id': f'{module.LOCAL_EARLY_PAIR_RUN_ID}_{arm}',
            'generation_dispatched_unix': dispatched,
        })
        if arm == 'control':
            (archive / 'TERMINAL').write_text('125.0')
            write_json(archive / 'FINAL_STATUS.json', {
                'status': 'complete', 'generation_exit_code': 0,
                'consumer_exit_code': 0,
            })
            write_json(archive / 'ARM_RESULT.json', {'status': 'complete'})
        else:
            write_json(archive / 'CONTROLLER_STATUS.json', {
                'status': 'running', 'observed_unix': 130.0,
            })
        runs[f'{module.LOCAL_EARLY_PAIR_RUN_ID}:{arm}'] = {
            'schema_version': module.EARLY_SUBMISSION_SCHEMA,
            'enabled': True,
            'pair_run_id': module.LOCAL_EARLY_PAIR_RUN_ID,
            'run_id': f'{module.LOCAL_EARLY_PAIR_RUN_ID}_{arm}',
            'arm': arm,
            'runtime_provenance': {
                'server_clock_path': str(server_clock),
                'arm_clock_path': str(arm_clock),
                'shared_server_startup': True,
            },
            'sync_config': {
                'archive_root': str(archive),
                'shared_server_clock_path': str(server_clock),
                'arm_clock_path': str(arm_clock),
            },
        }
    metadata_path = tmp_path / 'early_submission_dashboard.json'
    write_json(metadata_path, {'runs': runs})
    control = runs[f'{module.LOCAL_EARLY_PAIR_RUN_ID}:control']
    early = runs[f'{module.LOCAL_EARLY_PAIR_RUN_ID}:early_source']

    control_timing = module._local_early_pair_timing(
        control, metadata_path,
        score={'status': 'interim_prediction_checkpoint',
               'official_top2_points': 6.0},
        now=130.0,
    )
    assert control_timing['scope'] == 'local_early_source_pair'
    assert control_timing['status'] == 'pair_terminal_pending'
    assert control_timing['is_final'] is False
    assert control_timing['server_startup_seconds'] == 10.0
    assert control_timing['shared_first_arm_preflight_seconds'] == 2.0
    assert control_timing['arm_setup_seconds'] == 3.0
    assert control_timing['arm_generation_elapsed_seconds'] == 10.0
    # The shared sequence reaches the still-running treatment observation;
    # it must not be mistaken for the control arm's generation duration.
    assert control_timing['shared_sequence_elapsed_seconds'] == 30.0
    assert control_timing['standalone_reconstructed_seconds'] == 25.0

    early_timing = module._local_early_pair_timing(
        early, metadata_path,
        score={'status': 'interim_prediction_checkpoint',
               'official_top2_points': 6.0},
        now=130.0,
    )
    assert early_timing['status'] == 'running'
    assert early_timing['arm_setup_seconds'] == 1.0
    assert early_timing['arm_generation_elapsed_seconds'] == 3.0
    assert early_timing['standalone_reconstructed_seconds'] == 16.0
    assert early_timing['standalone_reconstruction_status'] == 'provisional'
    assert early_timing['interim_top2_points_per_standalone_hour'] == pytest.approx(1350.0)

    # A pair is only allowed to become complete after the second terminal
    # marker, final status, and final host score are all present.
    (pair / 'early_source' / 'TERMINAL').write_text('135.0')
    write_json(pair / 'early_source' / 'FINAL_STATUS.json', {
        'status': 'complete', 'generation_exit_code': 0,
        'consumer_exit_code': 0,
    })
    write_json(pair / 'early_source' / 'ARM_RESULT.json', {'status': 'complete'})
    final_timing = module._local_early_pair_timing(
        early, metadata_path,
        score={'status': 'final', 'score_is_final': True,
               'official_top2_points': 6.0},
        now=140.0,
    )
    assert final_timing['status'] == 'complete'
    assert final_timing['is_final'] is True
    assert final_timing['pair_terminal'] is True
    assert final_timing['shared_sequence_elapsed_seconds'] == 35.0
    assert final_timing['arm_generation_elapsed_seconds'] == 8.0


def test_early_submission_authoritative_provider_stop_preserves_banked_score(
    monkeypatch, tmp_path,
):
    metadata, _checkpoint, _score = _make_early_dashboard_artifacts(tmp_path)
    metadata['runtime_provenance'] = {'instance_id': 50208893}
    metadata_path = tmp_path / 'EARLY_SUBMISSION_DASHBOARD.json'
    metadata_path.write_text(json.dumps(metadata))
    write_stop = tmp_path / 'eval_out/vast_l4_joint_stop_20260908/API_STATUS.json'
    write_stop.parent.mkdir(parents=True)
    write_stop.write_text(json.dumps({
        'observed_utc': '2026-09-08T08:40:52Z',
        'instances': [{'id': 50208893, 'actual_status': 'exited',
                       'intended_status': 'stopped', 'cur_state': 'stopped'}],
    }))
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    monkeypatch.setattr(module, 'EARLY_SUBMISSION_METADATA', metadata_path)

    snapshot = module.early_submission_snapshot()

    assert snapshot['status'] == 'provider_interrupted'
    assert snapshot['provider_lifecycle']['instance_id'] == 50208893
    assert snapshot['task_completion']['status'] == 'provider_interrupted'
    assert snapshot['score']['status'] == 'banked_interim_provider_interrupted'
    assert snapshot['score']['score_is_final'] is False
    assert snapshot['score']['official_top1_points'] == 1.0
    assert snapshot['score']['banked_official_top1_points'] == 1.0


def test_early_submission_dashboard_http_route_uses_declared_registry(monkeypatch, tmp_path):
    metadata, _checkpoint, _score = _make_early_dashboard_artifacts(tmp_path)
    metadata_path = tmp_path / 'EARLY_SUBMISSION_DASHBOARD.json'
    metadata_path.write_text(json.dumps({'current_run': 'declared', 'runs': {
        'declared': metadata,
    }}))
    monkeypatch.setattr(module, 'EARLY_SUBMISSION_METADATA', metadata_path)
    server = module.ThreadingHTTPServer(('127.0.0.1', 0), module.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(f'http://127.0.0.1:{server.server_port}/api/opencode-early-submission',
                     timeout=5) as response:
            payload = json.loads(response.read())
        assert payload['opt_in'] is True
        assert payload['run_key'] == 'declared'
        assert payload['score']['full_denominator'] is True
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_early_submission_registry_keeps_multiple_opted_in_runs_separate(
    monkeypatch, tmp_path,
):
    first_root = tmp_path / 'first'
    second_root = tmp_path / 'second'
    first_root.mkdir()
    second_root.mkdir()
    first, _checkpoint, _score = _make_early_dashboard_artifacts(first_root)
    second, _checkpoint, _score = _make_early_dashboard_artifacts(second_root)
    # The artifacts are intentionally independent even though this fixture
    # uses the same tiny task id.  Registry keys, titles, and declared roots
    # must remain distinct in the aggregate projection.
    first['title'] = 'first early run'
    first['checkpoint_root'] = str(first_root / 'checkpoints')
    first['worker_root'] = str(first_root / 'worker')
    second['title'] = 'second early run'
    second['checkpoint_root'] = str(second_root / 'checkpoints')
    second['worker_root'] = str(second_root / 'worker')
    metadata_path = tmp_path / 'EARLY_SUBMISSION_DASHBOARD.json'
    metadata_path.write_text(json.dumps({
        'schema_version': 'opencode-early-submission-dashboard-v1',
        'current_run': 'first-key',
        'runs': {'first-key': first, 'second-key': second},
    }))
    monkeypatch.setattr(module, 'EARLY_SUBMISSION_METADATA', metadata_path)

    registry = module.early_submission_registry_snapshot()

    assert registry['opt_in'] is True
    assert registry['status'] == 'complete'
    assert registry['active_run_count'] == 0
    assert registry['opted_in_run_count'] == 2
    assert list(registry['runs']) == ['first-key', 'second-key']
    assert registry['runs']['first-key']['run_key'] == 'first-key'
    assert registry['runs']['first-key']['title'] == 'first early run'
    assert registry['runs']['second-key']['run_key'] == 'second-key'
    assert registry['runs']['second-key']['title'] == 'second early run'
    assert registry['runs']['first-key']['checkpoint']['submission_path'] != registry[
        'runs']['second-key']['checkpoint']['submission_path']


def test_early_submission_registry_http_route_exposes_each_run(monkeypatch, tmp_path):
    metadata, _checkpoint, _score = _make_early_dashboard_artifacts(tmp_path)
    metadata_path = tmp_path / 'EARLY_SUBMISSION_DASHBOARD.json'
    metadata_path.write_text(json.dumps({
        'current_run': 'one', 'runs': {
            'one': metadata,
            'two': {**metadata, 'title': 'second declared run'},
        },
    }))
    monkeypatch.setattr(module, 'EARLY_SUBMISSION_METADATA', metadata_path)
    server = module.ThreadingHTTPServer(('127.0.0.1', 0), module.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(
            f'http://127.0.0.1:{server.server_port}/api/opencode-early-submission-runs',
            timeout=5,
        ) as response:
            payload = json.loads(response.read())
        assert payload['active_run_count'] == 0
        assert payload['opted_in_run_count'] == 2
        assert set(payload['runs']) == {'one', 'two'}
        assert payload['runs']['one']['run_key'] == 'one'
        assert payload['runs']['two']['title'] == 'second declared run'
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_early_submission_registry_default_follows_running_sibling(monkeypatch, tmp_path):
    """A completed declared arm must not hide a still-running pair arm."""
    metadata_path = tmp_path / 'EARLY_SUBMISSION_DASHBOARD.json'
    metadata_path.write_text(json.dumps({
        'current_run': 'pair:control',
        'runs': {
            'pair:control': {'run_id': 'control'},
            'pair:early_source': {'run_id': 'early'},
            'historical': {'run_id': 'historical'},
        },
    }))
    snapshots = {
        'pair:control': {
            'run_key': 'pair:control', 'opt_in': True,
            'status': 'complete',
        },
        'pair:early_source': {
            'run_key': 'pair:early_source', 'opt_in': True,
            'status': 'running',
        },
        'historical': {
            'run_key': 'historical', 'opt_in': True,
            'status': 'provider_interrupted',
        },
    }
    monkeypatch.setattr(
        module, 'early_submission_snapshot',
        lambda metadata_path=None, run_key=None: snapshots[run_key],
    )

    registry = module.early_submission_registry_snapshot(metadata_path)

    assert registry['current_run'] == 'pair:early_source'
    assert list(registry['runs']) == [
        'pair:early_source', 'pair:control', 'historical',
    ]
    assert registry['active_run_count'] == 1
    # An explicit detail selection still bypasses the default selector.
    assert module._early_select_current_run(
        json.loads(metadata_path.read_text()), metadata_path,
        snapshots=snapshots,
    ) == 'pair:early_source'
    assert module._early_metadata_entry(
        json.loads(metadata_path.read_text()), metadata_path, 'pair:control'
    )[1] == 'pair:control'


def test_early_submission_pair_pending_does_not_claim_complete(
    monkeypatch, tmp_path,
):
    """Task records can finish before the shared pair and final host score."""
    metadata, _checkpoint, _score = _make_early_dashboard_artifacts(tmp_path)
    metadata.update({
        'pair_run_id': module.LOCAL_EARLY_PAIR_RUN_ID,
        'arm': 'control',
    })
    metadata_path = tmp_path / 'EARLY_SUBMISSION_DASHBOARD.json'
    metadata_path.write_text(json.dumps(metadata))
    monkeypatch.setattr(module, 'EARLY_SUBMISSION_METADATA', metadata_path)
    monkeypatch.setattr(
        module, '_local_early_pair_timing',
        lambda metadata, metadata_path, *, score=None, now=None: {
            'status': 'pair_terminal_pending',
            'is_final': False,
            'pair_terminal': False,
            'arm_terminal': True,
            'score_final': False,
        },
    )

    snapshot = module.early_submission_snapshot()

    assert snapshot['status'] == 'checkpoint_available'
    assert snapshot['task_completion']['status'] == 'complete'
    assert snapshot['timing']['status'] == 'pair_terminal_pending'
    assert snapshot['score']['score_is_final'] is False


def test_early_submission_panel_is_hidden_until_opt_in_response():
    html = (Path(__file__).parents[1] / 'dashboard/opencode-encodings.html').read_text()
    assert '<a hidden href="#early-submission-current-heading">' in html
    assert '<section id="early-submission-current-section" hidden>' in html
    assert '<section id="early-submission-runs-section" hidden>' in html
    assert "fetch('/api/opencode-early-submission-runs'" in html
    assert 'Concurrency configured / observed' in html
    assert 'one run cannot overwrite another' in html
    assert 'function hideEarlySubmission()' in html
    assert 'Configured concurrency' in html
    assert 'Observed overlap' in html
    assert 'Total tokens' in html
    assert 'Solver seconds' in html
    assert 'id="early-submission-current-progress"' in html
    assert 'Per-task capture, verification, and score status' in html
    assert 'Candidate state' in html
    assert 'Elapsed from run origin' in html
    assert 'shared sequence' in html
    assert 'arm generation' in html
    assert 'standalone projection' in html
    assert 'final score pending' in html
    assert 'RUNNING · partial' in html
    assert 'Projected top-2/hr' in html
    assert 'not model generation time' in html
    assert 'id="matched-public-pairs-task-details"' in html
    assert '<th>Task ID</th>' in html
    assert 'Task-level boards, predictions, prompts, model output, and scores' in html
    assert 'if(!s||s.opt_in!==true){hideEarlySubmission();return}' in html
    # The matched public-evaluation pair fetch is intentionally between the
    # opt-in early-submission handling and the historical RLM eval fetch.
    # The live page wraps both success and error updates to preserve scroll.
    assert "preserveRefreshViewport(()=>{hideEarlySubmission()})" in html
    pairs_fetch = html.index("fetch('/api/gh200-rlm-matched-public-pairs'")
    historical_fetch = html.index("fetch('/api/gh200-rlm-eval15'")
    assert pairs_fetch < historical_fetch
    assert "preserveRefreshViewport(()=>renderMatchedPublicPairs(data))" in html
    assert 'interim official-equivalent top-2 points/hour' in html
    assert 'banked top-2 divided by actual startup-inclusive wall time' in html
    assert 'never uses checkpoint age' in html


def test_vast_l4fix4_panel_reads_only_the_local_adapter(monkeypatch, tmp_path):
    from watch_vast_l4fix4_dashboard import load_vast_snapshot

    config = tmp_path / 'config.json'
    config.write_text(json.dumps({
        'run_id': 'vastl4fix4',
        'state': 'running',
        'tasks': [{'task_id': 'a', 'phase': 'code', 'tokens': {'total': 7}}],
        'archive_root': '/media/jcole75/8T/arc2026-runs/vastl4fix4',
    }))
    monkeypatch.setattr(module, 'VAST_PANEL_CONFIG', config)
    snapshot = module.vast_l4fix4_snapshot()

    assert snapshot['run_id'] == 'vastl4fix4'
    assert snapshot['tasks'][0]['task_id'] == 'a'
    assert snapshot['state']['active'] is True
    assert snapshot['source']['archive_root'].startswith('/media/jcole75/8T/')
    assert load_vast_snapshot(config)['run_id'] == 'vastl4fix4'


def test_current_gh200_eval_panel_uses_settings_for_encoding_and_host_scores(monkeypatch, tmp_path):
    control = tmp_path / 'eval15'
    (control / 'live_score').mkdir(parents=True)
    (control / 'PLAN.json').write_text(json.dumps({
        'task_count': 2,
        'concurrency': 15,
        'startup_inclusive_budget_seconds': 1380,
        'panel_source': 'fixed 15-item ARC2 public-evaluation panel outside holdout30',
        'query_labels_on_generation_host': False,
        'challenge_sha256': 'abc',
        'arms': {
            'original_digits': {'board_encoding': 'digits', 'policy': 'Original structured executable OpenCode'},
            # Deliberately stale name: the settings are authoritative.
            'v3_punctuation': {'board_encoding': 'digits', 'policy': 'Single v3 pseudocode-prepass executable policy'},
        },
    }))
    (control / 'live_score' / 'LIVE_SCORE.json').write_text(json.dumps({
        'all_arms_frozen': False,
        'generated_utc': '2026-09-07T16:00:00Z',
        'panel_ids': ['a1b2c3d4', 'e5f6a7b8'],
        'remote_run_root': '/lambda/nfs/current',
        'score_is_diagnostic_until_frozen': True,
        'arms': {
            'original_digits': {
                'complete_tasks': 2, 'panel_task_count': 2,
                'available_query_rows': 3,
                'official_top1_points': 0.5, 'official_top2_points': 1.0,
                'official_top1_rate': 0.25, 'official_top2_rate': 0.5,
                'submission_snapshot': 'available',
                'task_rows': [{'task_id': 'a1b2c3d4', 'ready': True,
                               'top1_points': 0.5, 'top2_points': 1.0}],
            },
            'v3_digits': {
                'complete_tasks': 0, 'panel_task_count': 2,
                'submission_snapshot': 'unavailable_or_partial', 'task_rows': [],
            },
        },
    }))
    monkeypatch.setattr(module, 'GH200_EVAL15_CONTROL', control)

    snapshot = module.gh200_eval15_snapshot()

    assert snapshot['state']['name'] == 'running'
    assert snapshot['source']['holdout_excluded'] is True
    assert snapshot['source']['query_labels_used_only_host_side'] is True
    first, second = snapshot['arms']
    assert first['board_encoding'] == 'digits'
    assert second['name'] == 'v3_digits'
    assert second['board_encoding'] == 'digits'
    assert first['official_top2_points'] == 1.0
    assert snapshot['tasks'][0]['top2_points'] == 1.0
    assert all(row['board_encoding'] == 'digits' for row in snapshot['tasks'])


def _matched_pair_fixture(monkeypatch, tmp_path, panel='random15', dispatched=False):
    control_root = tmp_path / 'eval_out/opencode_rlm_matched_public_pairs_20260908'
    control = control_root / panel
    archive = tmp_path / 'runs' / ('opencode_rlm_matched_random15_20260908'
                                   if panel == 'random15'
                                   else 'opencode_rlm_matched_confirmation15_20260908')
    tasks = {'a1b2c3d4': {'train': [], 'test': [{'input': [[0]]}],
                          }, 'e5f6a7b8': {'train': [], 'test': [{'input': [[1]]}]}}
    plan = {
        'run_id': ('opencode_rlm_matched_random15_20260908'
                   if panel == 'random15'
                   else 'opencode_rlm_matched_confirmation15_20260908'),
        'experiment': 'fixture', 'panel': panel, 'model': 'Qwen3.8-27B NVFP4',
        'task_count': 2, 'query_count': 2, 'task_ids': list(tasks),
        'challenge_sha256': 'fixture-sha', 'concurrency': 15,
        'remote_output': '/lambda/nfs/test',
        'arms': [{'name': 'original', 'policy': 'original'},
                 {'name': 'rlm', 'policy': 'rlm'}],
    }
    (control / 'PLAN.json').parent.mkdir(parents=True)
    (control / 'PLAN.json').write_text(json.dumps(plan))
    (control / 'challenges.json').write_text(json.dumps(tasks))
    if dispatched:
        (control / 'DISPATCH_RECEIPT.json').write_text(json.dumps({
            'run_id': plan['run_id'], 'controller_pid': 123,
            'dispatched_unix': 100.0, 'status': 'queued',
        }))
    monkeypatch.setattr(module, 'MATCHED_PUBLIC_PAIR_CONTROL', control_root)
    monkeypatch.setattr(module, 'MATCHED_PUBLIC_PAIR_SPECS', {
        panel: {'label': 'uniform random15' if panel == 'random15' else 'confirmation15',
                'panel': panel, 'run_id': plan['run_id'], 'archive': archive},
    })
    return control, archive, plan, tasks


def test_matched_public_pair_plan_is_prepared_until_dispatch_receipt(monkeypatch, tmp_path):
    _matched_pair_fixture(monkeypatch, tmp_path, dispatched=False)

    snapshot = module.matched_public_pair_snapshot('random15')

    assert snapshot['scope'] == 'PUBLIC EVALUATION'
    assert snapshot['status'] == 'prepared'
    assert snapshot['prepared'] is True
    assert snapshot['dispatch_receipt_present'] is False
    assert len(snapshot['arms']) == 2
    assert snapshot['arms'][0]['official_top2_points'] is None
    assert snapshot['target']['official_top2_rate'] == 0.4


def test_matched_public_pair_discloses_plan_learning_exposure(monkeypatch, tmp_path):
    control, _archive, plan, _tasks = _matched_pair_fixture(
        monkeypatch, tmp_path, dispatched=False,
    )
    plan['learning_exposure'] = ['a1b2c3d4', 'e5f6a7b8']
    (control / 'PLAN.json').write_text(json.dumps(plan))

    snapshot = module.matched_public_pair_snapshot('random15')
    source = snapshot['source']

    assert source['known_training_collection_overlap_ids'] == [
        'a1b2c3d4', 'e5f6a7b8',
    ]
    assert source['prior_training_overlap_count'] == 2
    assert '2 task(s)' in source['prior_training_overlap_disclosure']


def test_matched_pair_token_projection_preserves_explicit_unavailable_zero():
    unavailable = module._matched_pair_arm_tokens({
        'tokens': {'prompt': 0, 'completion': 0, 'total': 0,
                   'available': False, 'exact': False},
    })
    measured = module._matched_pair_arm_tokens({
        'tokens': {'prompt': 12, 'completion': 8, 'total': 20,
                   'available': True, 'exact': True},
    })

    assert unavailable == {
        'available': False, 'exact': False, 'incomplete': False,
        'prompt': 0, 'completion': 0, 'total': 0,
    }
    assert measured['available'] is True
    assert measured['exact'] is True
    assert measured['total'] == 20


def test_matched_public_pair_projects_live_host_scores_and_arm_states(monkeypatch, tmp_path):
    control, _archive, _plan, _tasks = _matched_pair_fixture(
        monkeypatch, tmp_path, dispatched=True,
    )
    (control / 'live_score').mkdir()
    (control / 'live_score/LIVE_SCORE.json').write_text(json.dumps({
        'all_arms_frozen': False, 'generated_utc': '2026-09-08T12:00:00Z',
        'panel_ids': ['a1b2c3d4', 'e5f6a7b8'],
        'arms': {
            'original': {'started': True, 'complete_tasks': 1, 'panel_task_count': 2,
                         'official_top1_points': 0.5, 'official_top2_points': 0.5,
                         'task_rows': [{'task_id': 'a1b2c3d4', 'ready': True,
                                        'top1_points': 0.5, 'top2_points': 0.5}],
                         'clock': {'startup_inclusive_elapsed_seconds': 20.0}},
            'rlm': {'started': False, 'complete_tasks': 0, 'panel_task_count': 2,
                    'task_rows': []},
        },
    }))

    snapshot = module.matched_public_pair_snapshot('random15')

    assert snapshot['status'] == 'running'
    original, rlm = snapshot['arms']
    assert original['status'] == 'running'
    assert rlm['status'] == 'queued'
    assert original['official_top2_points'] == 0.5
    assert original['clock']['startup_inclusive_elapsed_seconds'] == 20.0
    assert snapshot['rows'][0]['top2_points'] == 0.5
    assert snapshot['source']['query_labels_used_only_host_side'] is True
    assert snapshot['dispatch']['controller_pid'] == 123


def test_matched_public_pair_projects_identity_bound_vllm_server_metrics(monkeypatch, tmp_path):
    control, _archive, plan, _tasks = _matched_pair_fixture(
        monkeypatch, tmp_path, dispatched=True,
    )
    plan.update({'container': 'matched-container', 'model_port': 8016})
    (control / 'PLAN.json').write_text(json.dumps(plan))
    (control / 'live_score').mkdir()
    (control / 'live_score/LIVE_SCORE.json').write_text(json.dumps({
        'all_arms_frozen': False, 'generated_utc': '2026-09-08T12:00:00Z',
        'panel_ids': ['a1b2c3d4', 'e5f6a7b8'],
        'arms': {
                'original': {'status': 'running', 'vllm_runtime_metrics': {
                    'status': 'available', 'available': True, 'exact': False,
                    'incomplete': True, 'run_id': plan['run_id'], 'arm': 'original',
                    'container': 'matched-container', 'model_port': 8016,
                    'observed_utc': '2026-09-08T12:01:00Z',
                    'prompt_tokens_total': 100, 'generation_tokens_total': 20,
                    'running_requests': 2, 'waiting_requests': 1,
                    'counter_scope': 'vLLM server-lifetime cumulative counters',
                }, 'vllm_runtime_metrics_last_observed': {
                    'status': 'last_observed', 'available': True, 'exact': False,
                    'incomplete': True, 'historical': True, 'fresh': False,
                    'run_id': plan['run_id'], 'arm': 'original',
                    'container': 'matched-container', 'model_port': 8016,
                    'observed_utc': '2026-09-08T12:00:30Z',
                    'as_of_observed_utc': '2026-09-08T12:00:30Z',
                    'prompt_tokens_total': 90, 'generation_tokens_total': 18,
                    'running_requests': 1, 'waiting_requests': 0,
                    'counter_scope': 'last-observed vLLM server-lifetime cumulative counters',
                }},
            'rlm': {'status': 'running', 'vllm_runtime_metrics': {
                'status': 'available', 'available': True, 'run_id': 'wrong-run',
                'arm': 'rlm', 'prompt_tokens_total': 999,
            }},
        },
    }))

    snapshot = module.matched_public_pair_snapshot('random15')
    original, rlm = snapshot['arms']

    metrics = original['server_metrics']
    assert metrics['status'] == 'available'
    assert metrics['prompt_tokens_total'] == 100
    assert metrics['generation_tokens_total'] == 20
    assert metrics['running_requests'] == 2
    assert metrics['waiting_requests'] == 1
    assert metrics['usage_is_billed_or_per_item'] is False
    last = original['server_metrics_last_observed']
    assert last['status'] == 'last_observed'
    assert last['available'] is True
    assert last['historical'] is True
    assert last['fresh'] is False
    assert last['prompt_tokens_total'] == 90
    assert last['as_of_observed_utc'] == '2026-09-08T12:00:30Z'
    assert rlm['server_metrics']['status'] == 'unavailable'
    assert 'identity' in rlm['server_metrics']['error']


def test_matched_public_pair_dashboard_has_separate_vllm_metrics_table():
    html = (Path(__file__).parents[1] / 'dashboard/opencode-encodings.html').read_text()
    assert 'matched-public-pairs-server-metrics' in html
    assert 'server-lifetime cumulative counters' in html
    assert 'not billed or itemized' in html
    assert 'Last observed (as-of)' in html


def test_matched_public_pair_live_clock_uses_observer_time(monkeypatch, tmp_path):
    control, archive, _, _ = _matched_pair_fixture(monkeypatch, tmp_path, dispatched=True)
    (archive / 'rlm').mkdir(parents=True)
    (archive / 'rlm/GLOBAL_STARTED_UNIX').write_text('100')
    write_json(control / 'live_score/LIVE_SCORE.json', {
        'generated_utc': '1970-01-01T00:03:20+00:00',
        'arms': {'rlm': {'status': 'running', 'clock': {}}},
    })
    snapshot = module.matched_public_pair_snapshot('random15')
    clock = next(arm['clock'] for arm in snapshot['arms'] if arm['name'] == 'rlm')
    assert clock['startup_inclusive_elapsed_seconds'] == 100
    assert clock['provisional'] is True
    assert snapshot['target']['max_startup_inclusive_seconds'] is None


def test_matched_public_pair_rejects_mismatched_or_pidless_dispatch_receipt(monkeypatch, tmp_path):
    control, _archive, plan, _tasks = _matched_pair_fixture(
        monkeypatch, tmp_path, dispatched=True,
    )
    receipt_path = control / 'DISPATCH_RECEIPT.json'
    receipt = json.loads(receipt_path.read_text())
    receipt['run_id'] = 'some-other-run'
    receipt['controller_pid'] = 0
    receipt_path.write_text(json.dumps(receipt))

    snapshot = module.matched_public_pair_snapshot('random15')

    assert snapshot['status'] == 'prepared'
    assert snapshot['prepared'] is True
    assert snapshot['dispatch_receipt_present'] is True
    assert snapshot['dispatch_receipt_valid'] is False
    assert snapshot['dispatch']['run_id'] == plan['run_id']
    assert snapshot['dispatch']['controller_pid'] is None


@pytest.mark.parametrize('status,exit_code,elapsed,expected', [
    ('complete', 0, 2100.5326, 1050.2663),
    ('running', 0, 2100.5326, None),
    ('complete', 1, 2100.5326, None),
    ('complete', 0, None, None),
    ('complete', 0, float('inf'), None),
    ('complete', 0, -1, None),
])
def test_matched_runtime_target_requires_successful_completed_original(
    monkeypatch, tmp_path, status, exit_code, elapsed, expected,
):
    control, _, _, _ = _matched_pair_fixture(monkeypatch, tmp_path, dispatched=True)
    write_json(control / 'live_score/LIVE_SCORE.json', {
        'arms': {'original': {
            'status': status, 'complete_tasks': 2,
            'clock': {'startup_inclusive_elapsed_seconds': elapsed,
                      'generation_exit_code': exit_code},
        }},
    })
    target = module.matched_public_pair_snapshot('random15')['target']
    assert target['official_top2_points'] == 1
    assert target['score_unit'] == 'test_output'
    assert target['max_startup_inclusive_seconds'] == expected
    assert target['runtime_status'] == (
        'measured' if expected is not None else 'awaiting_completed_original'
    )


def test_matched_pair_uses_identity_bound_output_scores_for_kaggle_gate(
    monkeypatch, tmp_path,
):
    control, _archive, plan, tasks = _matched_pair_fixture(
        monkeypatch, tmp_path, dispatched=True,
    )
    tasks['e5f6a7b8']['test'].append({'input': [[2]]})
    plan['query_count'] = 3
    (control / 'PLAN.json').write_text(json.dumps(plan))
    (control / 'challenges.json').write_text(json.dumps(tasks))
    write_json(control / 'live_score/LIVE_SCORE.json', {
        'arms': {'original': {'status': 'complete', 'complete_tasks': 2,
                              'official_top2_points': 1.0}},
    })
    receipt = {
        'run_id': plan['run_id'], 'arm': 'original',
        'query_count': 3, 'task_count': 2, 'run_terminal': True,
        'submission_consistent_with_records': True,
        'current': {'top1_query_hits': 1, 'top2_query_hits': 2},
    }
    write_json(control / 'live_score/OFFICIAL_QUERY_SCORE_original.json', receipt)

    snapshot = module.matched_public_pair_snapshot('random15')
    original = next(arm for arm in snapshot['arms'] if arm['name'] == 'original')
    assert original['official_top2_points'] == 1.0  # historical task macro
    assert original['query_score']['top2_query_hits'] == 2
    assert original['query_score_status'] == 'final'
    assert snapshot['target']['official_top2_points'] == 2  # ceil(40% of 3)
    assert snapshot['target']['query_count'] == 3

    receipt['run_id'] = 'wrong-run'
    write_json(control / 'live_score/OFFICIAL_QUERY_SCORE_original.json', receipt)
    original = next(arm for arm in module.matched_public_pair_snapshot('random15')['arms']
                    if arm['name'] == 'original')
    assert original['query_score'] is None
    assert original['query_score_status'] == 'unavailable'


def test_rlm30_dashboard_selects_context_followup_only_after_it_starts(
    monkeypatch, tmp_path,
):
    c12 = tmp_path / 'c12'
    ctx65 = tmp_path / 'ctx65'
    ctx65_c15 = tmp_path / 'ctx65_c15'
    rescue50 = tmp_path / 'rescue50'
    disjoint = tmp_path / 'disjoint'
    c16_disjoint = tmp_path / 'c16_disjoint'
    c16_sjf = tmp_path / 'c16_sjf'
    batch8192 = tmp_path / 'batch8192'
    original_disjoint = tmp_path / 'original_disjoint'
    challenge_order = tmp_path / 'challenge_order'
    c12.mkdir()
    ctx65.mkdir()
    ctx65_c15.mkdir()
    rescue50.mkdir()
    disjoint.mkdir()
    c16_disjoint.mkdir()
    c16_sjf.mkdir()
    batch8192.mkdir()
    original_disjoint.mkdir()
    challenge_order.mkdir()
    (c12 / 'STARTED').write_text('1')
    (ctx65 / 'QUEUED').write_text('1')
    monkeypatch.setattr(module, 'RLM30_C12_ARCHIVE', c12)
    monkeypatch.setattr(module, 'RLM30_CTX65_ARCHIVE', ctx65)
    monkeypatch.setattr(module, 'RLM30_CTX65_C15_ARCHIVE', ctx65_c15)
    monkeypatch.setattr(module, 'RLM30_CTX65_C15_RESCUE50_ARCHIVE', rescue50)
    monkeypatch.setattr(module, 'RLM30_CTX65_C15_DISJOINT_ARCHIVE', disjoint)
    monkeypatch.setattr(module, 'RLM30_CTX65_C16_DISJOINT_ARCHIVE', c16_disjoint)
    monkeypatch.setattr(module, 'RLM30_CTX65_C16_SJF_ARCHIVE', c16_sjf)
    monkeypatch.setattr(module, 'RLM30_BATCH8192_ARCHIVE', batch8192)
    monkeypatch.setattr(module, 'ORIGINAL_DISJOINT30_ARCHIVE', original_disjoint)
    monkeypatch.setattr(module, 'ORIGINAL_CHALLENGEORDER30_ARCHIVE', challenge_order)
    assert module.rlm30_dashboard_selection()[0] == module.RLM30_C12_RUN_ID
    (ctx65 / 'STARTED').write_text('2')
    assert module.rlm30_dashboard_selection()[0] == module.RLM30_CTX65_RUN_ID
    (ctx65_c15 / 'QUEUED').write_text('3')
    assert module.rlm30_dashboard_selection()[0] == module.RLM30_CTX65_RUN_ID
    (ctx65_c15 / 'STARTED').write_text('4')
    assert module.rlm30_dashboard_selection()[0] == module.RLM30_CTX65_C15_RUN_ID
    (rescue50 / 'QUEUED').write_text('5')
    assert module.rlm30_dashboard_selection()[0] == module.RLM30_CTX65_C15_RUN_ID
    (rescue50 / 'STARTED').write_text('6')
    assert module.rlm30_dashboard_selection()[0] == module.RLM30_CTX65_C15_RESCUE50_RUN_ID


def test_rlm30_dashboard_separates_official_query_hits_from_task_macro(
    monkeypatch, tmp_path,
):
    run_id = 'score-fixture'
    control = tmp_path / 'control'
    archive = tmp_path / 'archive'
    matched = tmp_path / 'matched'
    monkeypatch.setattr(
        module, 'rlm30_dashboard_selection',
        lambda: (run_id, control, archive, matched),
    )
    write_json(control / 'PLAN.json', {'run_id': run_id, 'challenge_sha256': 'panel'})
    write_json(matched / 'PLAN.json', {'challenge_sha256': 'panel'})
    write_json(control / 'live_score/LIVE_SCORE.json', {
        'status': 'running', 'run_terminal': False,
        'arms': {'text': {
            'task_rows': [{'task_id': str(i)} for i in range(30)],
            'official_top1_points': 4.0, 'official_top2_points': 4.0,
        }},
    })
    write_json(control / 'live_score/OFFICIAL_QUERY_SCORE.json', {
        'run_id': run_id,
        'current': {'query_count': 40, 'top1_query_hits': 5,
                    'top2_query_hits': 6},
        'curve': [{'elapsed_seconds': 120, 'top1_query_hits': 5,
                   'top2_query_hits': 6, 'complete_tasks': 5}],
    })
    write_json(control / 'live_score/checkpoints/text/0001.json', {
        'checkpoint_startup_inclusive_seconds': 120,
        'official_top1_points': 4, 'official_top2_points': 4,
    })
    snapshot = module.rlm30_current_snapshot()
    assert snapshot['official_top2_points'] == 6
    assert snapshot['official_query_count'] == 40
    assert snapshot['task_macro_top2_points'] == 4
    assert snapshot['curve'][0]['top2_points'] == 6
    assert snapshot['task_macro_curve'][0]['top2_points'] == 4


def test_matched_public_pair_terminal_incomplete_overrides_unstarted_arm(monkeypatch, tmp_path):
    control, _archive, _plan, _tasks = _matched_pair_fixture(
        monkeypatch, tmp_path, dispatched=True,
    )
    (control / 'live_score').mkdir()
    (control / 'live_score/LIVE_SCORE.json').write_text(json.dumps({
        'status': 'terminal_incomplete', 'run_terminal': True,
        'all_arms_frozen': False, 'panel_ids': ['a1b2c3d4', 'e5f6a7b8'],
        'arms': {
            # The failed arm has no started marker and no rows.  It must not
            # reappear as queued after the run has terminally stopped.
            'original': {'status': 'failed', 'complete_tasks': 0,
                         'task_rows': []},
            'rlm': {'status': 'queued', 'complete_tasks': 0,
                    'task_rows': []},
        },
    }))

    snapshot = module.matched_public_pair_snapshot('random15')

    assert snapshot['status'] == 'terminal_incomplete'
    assert snapshot['state']['final'] is True
    assert snapshot['terminal_incomplete'] is True
    assert {arm['status'] for arm in snapshot['arms']} == {'failed', 'terminal_incomplete'}
    assert all(row['status'] in {'failed', 'terminal_incomplete'}
               for row in snapshot['rows'])


def test_matched_public_pairs_snapshot_keeps_both_prepared_panels(monkeypatch, tmp_path):
    root = tmp_path / 'eval_out/opencode_rlm_matched_public_pairs_20260908'
    specs = {}
    for panel, run_id, label in (
        ('random15', 'opencode_rlm_matched_random15_20260908', 'uniform random15'),
        ('confirmation15', 'opencode_rlm_matched_confirmation15_20260908', 'confirmation15'),
    ):
        control = root / panel
        (control / 'PLAN.json').parent.mkdir(parents=True, exist_ok=True)
        (control / 'PLAN.json').write_text(json.dumps({
            'run_id': run_id, 'panel': panel, 'task_count': 15,
            'task_ids': [], 'arms': [{'name': 'original'}, {'name': 'rlm'}],
        }))
        specs[panel] = {'label': label, 'panel': panel, 'run_id': run_id,
                        'archive': tmp_path / 'archive' / run_id}
    monkeypatch.setattr(module, 'MATCHED_PUBLIC_PAIR_CONTROL', root)
    monkeypatch.setattr(module, 'MATCHED_PUBLIC_PAIR_SPECS', specs)

    snapshot = module.gh200_rlm_matched_public_pairs_snapshot()

    assert snapshot['status'] == 'prepared'
    assert [pair['panel'] for pair in snapshot['pairs']] == ['random15', 'confirmation15']
    assert all(pair['scope'] == 'PUBLIC EVALUATION' for pair in snapshot['pairs'])


def test_vast_current_selects_fp8_matrix_and_labels_training(monkeypatch, tmp_path):
    matrix = tmp_path / 'eval_out' / 'vast_l4_9b_fp8_matrix_20260907'
    matrix.mkdir(parents=True)
    (matrix / 'LIVE_STATUS.json').write_text(json.dumps({
        'status': 'running', 'run': 'wrong-internal-label',
        'arms': [{'name': '9b_images', 'status': 'running', 'complete': 0,
                  'task_count': 15, 'top1': 0, 'top2': 0}],
        'provenance': 'ARC-AGI-2 public TRAINING15 matrix',
    }))
    monkeypatch.setattr(module, 'ROOT', tmp_path)

    snapshot = module.vast_l4_current_snapshot()

    assert snapshot['run'] == 'l49matrix'
    assert snapshot['scope'] == 'PUBLIC TRAINING'
    assert 'PUBLIC TRAINING' in snapshot['provenance']
    assert snapshot['arms'][0]['name'] == '9b_images'


def test_matrix_research_detail_reads_arm_archive_and_prompts(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'vast_l4_9b_fp8_matrix_20260907'
    (control / 'bundle').mkdir(parents=True)
    task = {'train': [{'input': [[0]], 'output': [[1]]}],
            'test': [{'input': [[2]]}]}
    (control / 'bundle' / 'challenges.json').write_text(json.dumps({'abc12345': task}))
    (control / 'bundle' / 'PLAN.json').write_text(json.dumps({'arms': ['9b_images', '9b_text']}))
    archive = tmp_path / 'runs' / 'vast_l4_9b_fp8_matrix_20260907' / '9b_images' / 'pilot'
    (archive / 'abc12345').mkdir(parents=True)
    (archive / 'abc12345' / 'analysis.prompt.txt').write_text('analysis prompt')
    (archive / 'abc12345' / 'code.prompt.txt').write_text('code prompt')
    (archive / 'records.json').write_text(json.dumps({'records': [{
        'task_id': 'abc12345', 'training_ok': True,
        'candidates': [[[1]]], 'source': 'def transform(grid): return grid',
        'stages': [{'name': 'analysis', 'content': 'model output', 'reasoning': 'reason'}],
    }]}))
    data = tmp_path / 'data'
    data.mkdir()
    (data / 'arc-agi-2_training_solutions.json').write_text(json.dumps({'abc12345': [[[1]]]}))
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    monkeypatch.setattr(module, 'RESEARCH_ARCHIVE_ROOT', tmp_path / 'runs')

    detail = module.research_task_detail('l49matrix', '9b_images', 'abc12345')

    assert detail['provenance'] == 'Public TRAINING task'
    assert detail['prompts'] == {'analysis': 'analysis prompt', 'code': 'code prompt'}
    assert detail['candidates'] == [[[1]]]
    assert detail['source'].startswith('def transform')


def test_summary_pair_current_is_training_only_and_uses_named_policy_arms(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'opencode_rlm_summary_pair_training15_20260908'
    (control / 'bundle').mkdir(parents=True)
    tasks = {
        'abc12345': {'train': [{'input': [[0]], 'output': [[1]]}],
                     'test': [{'input': [[2]]}]},
        'def67890': {'train': [{'input': [[3]], 'output': [[4]]}],
                     'test': [{'input': [[5]]}, {'input': [[6]]}]},
    }
    (control / 'bundle' / 'PLAN.json').write_text(json.dumps({
        'task_ids': list(tasks), 'concurrency': 15,
        'model': 'Qwen3.8-27B NVFP4', 'source': 'ARC-AGI-2 public training',
        'challenge_sha256': 'summary-sha',
        'matched_settings': 'same text interface and seed',
    }))
    (control / 'bundle' / 'challenges.json').write_text(json.dumps(tasks))
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    monkeypatch.setattr(module, 'RLM_SUMMARY_PAIR_ARCHIVE',
                        tmp_path / 'runs' / 'opencode_rlm_summary_pair_training15_20260908')

    snapshot = module.rlm_summary_pair_snapshot()

    assert snapshot['run'] == 'rlmsummary'
    assert snapshot['status'] == 'queued'
    assert snapshot['scope'] == 'PUBLIC TRAINING'
    assert snapshot['training_only'] is True
    assert snapshot['expected_tasks'] == 2
    assert snapshot['expected_queries'] == 3
    assert [arm['arm'] for arm in snapshot['arms']] == [
        'default_summary', 'nonthinking_summary'
    ]
    assert all(arm['vision'] is False for arm in snapshot['arms'])
    assert snapshot['source']['query_outputs_on_remote'] is False
    assert snapshot['source']['query_labels_used_only_host_side'] is True
    assert 'PUBLIC EVALUATION' not in snapshot['provenance']
    assert snapshot['shared_slot_events']['available'] is False
    assert all(arm['shared_slot_timing_summary']['completed_timed_tasks'] == 0
               for arm in snapshot['arms'])
    assert set(snapshot['shared_slot_timing_summaries']) == {
        'default_summary', 'nonthinking_summary'
    }


def test_summary_pair_current_uses_dispatched_shared_slot_runtime_plan(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'opencode_rlm_summary_pair_training15_20260908'
    (control / 'bundle').mkdir(parents=True)
    tasks = {
        'abc12345': {'train': [{'input': [[0]], 'output': [[1]]}],
                     'test': [{'input': [[2]]}]},
    }
    (control / 'bundle' / 'PLAN.json').write_text(json.dumps({
        'task_ids': list(tasks), 'concurrency': 15,
        'model': 'preserved-plan', 'source': 'ARC-AGI-2 public training',
        'challenge_sha256': 'old-sha',
    }))
    (control / 'bundle_shared_slots').mkdir()
    (control / 'bundle_shared_slots' / 'PLAN.json').write_text(json.dumps({
        'task_ids': list(tasks), 'concurrency': 15,
        'model': 'runtime-plan', 'source': 'ARC-AGI-2 public training',
        'challenge_sha256': 'runtime-sha', 'shared_task_slots': 15,
        'shared_server_startup': True,
    }))
    (control / 'bundle' / 'challenges.json').write_text(json.dumps(tasks))
    (control / 'DISPATCH_RECEIPT.json').write_text(json.dumps({
        'runtime_bundle': 'bundle_shared_slots',
    }))
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    monkeypatch.setattr(module, 'RLM_SUMMARY_PAIR_ARCHIVE',
                        tmp_path / 'runs' / 'opencode_rlm_summary_pair_training15_20260908')

    snapshot = module.rlm_summary_pair_snapshot()

    assert snapshot['model'] == 'runtime-plan'
    assert snapshot['shared_task_slots'] == 15
    assert snapshot['shared_server_startup'] is True
    assert snapshot['source']['runtime_plan_path'].endswith('bundle_shared_slots/PLAN.json')
    write_json(control / 'LIVE_STATUS.json', {
        'status': 'queued', 'shared_task_slots': None,
        'shared_server_startup': None, 'runtime_plan_path': str(control/'bundle/PLAN.json'),
        'shared_slot_events': {
            'available': True, 'peak_active_leases': 2,
            'last_event_active_lease_count': 1,
        },
    })
    refreshed = module.rlm_summary_pair_snapshot()
    assert refreshed['shared_task_slots'] == 15
    assert refreshed['shared_server_startup'] is True
    assert refreshed['runtime_plan_path'].endswith('bundle_shared_slots/PLAN.json')
    assert refreshed['shared_slot_events']['peak_active_leases'] == 2


def test_summary_pair_research_detail_accepts_both_arms(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'opencode_rlm_summary_pair_training15_20260908'
    (control / 'bundle').mkdir(parents=True)
    task = {'train': [{'input': [[0]], 'output': [[1]]}],
            'test': [{'input': [[2]]}]}
    (control / 'bundle' / 'PLAN.json').write_text(json.dumps({
        'task_ids': ['abc12345'], 'arms': [
            {'name': 'default_summary', 'vision': False},
            {'name': 'nonthinking_summary', 'vision': False},
        ]
    }))
    (control / 'bundle' / 'challenges.json').write_text(json.dumps({'abc12345': task}))
    data = tmp_path / 'data'
    data.mkdir()
    (data / 'arc-agi-2_training_solutions.json').write_text(
        json.dumps({'abc12345': [[[1]]]})
    )
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    monkeypatch.setattr(module, 'RESEARCH_ARCHIVE_ROOT', tmp_path / 'runs')

    for arm in ('default_summary', 'nonthinking_summary'):
        detail = module.research_task_detail('rlmsummary', arm, 'abc12345')
        assert detail['arm'] == arm
        assert detail['provenance'] == 'Public TRAINING task · RLM compaction-policy comparison'
        assert detail['gold'] == [[[1]]]


def test_nvarc_current_staged_snapshot_is_public_eval_and_label_safe(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'nvarc_random_eval15_20260907'
    control.mkdir(parents=True)
    tasks = {
        'a1b2c3d4': {'train': [{'input': [[0]], 'output': [[1]]}],
                     'test': [{'input': [[2]]}]},
        'e5f6a7b8': {'train': [{'input': [[3]], 'output': [[4]]}],
                     'test': [{'input': [[5]]}, {'input': [[6]]}]},
    }
    (control / 'challenges.json').write_text(json.dumps(tasks))
    (control / 'PLAN.json').write_text(json.dumps({
        'status': 'staged_runtime_pending',
        'bundle': {'source_manifest': 'eval_out/opencode_random_eval15_20260907/MANIFEST.json',
                   'challenge_sha256': 'abc', 'query_count': 3,
                   'query_labels_in_bundle': False, 'task_count': 2},
        'label_safety': {'host_side_scoring_required': True},
        'model': {'lineage': 'NVARC Qwen3-4B step93000'},
    }))
    (control / 'REMOTE_PREP_STATUS.json').write_text(json.dumps({
        'status': 'prepared', 'vast_instance_id': '50192591',
        'host': 'root@example:40124',
    }))
    monkeypatch.setattr(module, 'ROOT', tmp_path)

    snapshot = module.nvarc_current_snapshot()

    assert snapshot['status'] == 'prepared'
    assert snapshot['scope'] == 'PUBLIC EVALUATION'
    assert snapshot['expected_tasks'] == 2
    assert snapshot['completed_tasks'] == 0
    assert snapshot['official_top1_points'] is None
    assert snapshot['official_top2_points'] is None
    assert snapshot['source']['query_count'] == 3
    assert snapshot['source']['query_labels_used_only_host_side'] is True
    assert snapshot['source']['solutions_in_generation_bundle'] is False
    assert snapshot['source']['instance_id'] == 50208893
    assert snapshot['tokens']['available'] is False


def test_nvarc_current_uses_live_receipt_clock_and_does_not_replay_stale_prep_warning(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'nvarc_random_eval15_20260907'
    control.mkdir(parents=True)
    (control / 'challenges.json').write_text(json.dumps({
        'a1b2c3d4': {'train': [], 'test': [{'input': [[0]]}]},
    }))
    (control / 'PLAN.json').write_text(json.dumps({
        'bundle': {'query_labels_in_bundle': False, 'task_count': 1,
                   'query_count': 1},
        'label_safety': {'host_side_scoring_required': True},
    }))
    (control / 'REMOTE_PREP_STATUS.json').write_text(json.dumps({
        'remote_access_observation': {'interpretation': 'stale setup warning'},
    }))
    (control / 'REMOTE_RUN_2GPU_STATUS.json').write_text(json.dumps({
        'state': 'running',
        'started_utc': '2026-09-07T22:54:41.131Z',
        'latest_observation_utc': '2026-09-07T22:55:54.922Z',
        'vast_instance_id': 50208893,
        'host': 'root@ssh1.vast.ai:18892',
    }))
    monkeypatch.setattr(module, 'ROOT', tmp_path)

    snapshot = module.nvarc_current_snapshot()

    assert snapshot['status'] == 'running'
    assert snapshot['wall_seconds_startup_inclusive'] == pytest.approx(73.791)
    assert snapshot['wall_time_basis'].startswith('latest remote status')
    assert snapshot['warning'] is None
    assert snapshot['source']['instance_id'] == 50208893
    assert snapshot['source']['host'] == 'root@ssh1.vast.ai:18892'


def test_nvarc_current_scores_only_complete_synced_predictions(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'nvarc_random_eval15_20260907'
    run = control / 'replacement2' / 'run'
    run.mkdir(parents=True)
    tasks = {
        'a1b2c3d4': {'train': [], 'test': [{'input': [[0]]}]},
        'e5f6a7b8': {'train': [], 'test': [{'input': [[0]]}, {'input': [[0]]}]},
    }
    (control / 'challenges.json').write_text(json.dumps(tasks))
    (control / 'PLAN.json').write_text(json.dumps({
        'bundle': {'challenge_sha256': 'abc', 'query_count': 3,
                   'query_labels_in_bundle': False, 'task_count': 2},
        'label_safety': {'host_side_scoring_required': True},
    }))
    (run / 'submission.json').write_text(json.dumps({
        'a1b2c3d4': [{'attempt_1': [[1]], 'attempt_2': [[9]]}],
        'e5f6a7b8': [{'attempt_1': [[8]], 'attempt_2': [[2]]},
                     {'attempt_1': [[7]], 'attempt_2': [[6]]}],
    }))
    (run / 'merged_summary.json').write_text(json.dumps({
        'prediction_only': True, 'run_valid': True,
        'elapsed_seconds': 42.5,
    }))
    (tmp_path / 'data').mkdir()
    (tmp_path / 'data' / 'arc-agi-2_evaluation_solutions.json').write_text(json.dumps({
        'a1b2c3d4': [[[1]]],
        'e5f6a7b8': [[[8]], [[0]]],
    }))
    monkeypatch.setattr(module, 'ROOT', tmp_path)

    snapshot = module.nvarc_current_snapshot()

    assert snapshot['status'] == 'complete'
    assert snapshot['completed_tasks'] == 2
    assert snapshot['official_top1_points'] == 1.5
    assert snapshot['official_top2_points'] == 1.5
    assert snapshot['rows'][0]['official_top1_points'] == 1.0
    assert snapshot['rows'][0]['official_top2_points'] == 1.0
    assert snapshot['rows'][1]['official_top1_points'] == .5
    assert snapshot['rows'][1]['official_top2_points'] == .5
    assert snapshot['wall_seconds_startup_inclusive'] == 42.5


def test_nvarc_research_detail_keeps_two_predictions_and_eval_boards(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'nvarc_random_eval15_20260907'
    control.mkdir(parents=True)
    task_id = 'a1b2c3d4'
    task = {'train': [{'input': [[0]], 'output': [[1]]}],
            'test': [{'input': [[2]]}]}
    (control / 'challenges.json').write_text(json.dumps({task_id: task}))
    (control / 'PLAN.json').write_text(json.dumps({'bundle': {
        'query_labels_in_bundle': False, 'task_count': 1, 'query_count': 1}}))
    run = control / 'run'
    run.mkdir()
    (run / 'submission.json').write_text(json.dumps({task_id: [
        {'attempt_1': [[3]], 'attempt_2': [[4]]},
    ]}))
    (tmp_path / 'data').mkdir()
    (tmp_path / 'data' / 'arc-agi-2_evaluation_solutions.json').write_text(
        json.dumps({task_id: [[[4]]]})
    )
    monkeypatch.setattr(module, 'ROOT', tmp_path)

    detail = module.research_task_detail('nvarc', 'nvarc', task_id)

    assert detail['provenance'].startswith('Public EVALUATION task')
    assert detail['task'] == task
    assert detail['nvarc_attempts'] == [{'attempt_1': [[3]], 'attempt_2': [[4]]}]
    assert detail['candidates'] == [[[3]]]
    assert detail['gold'] == [[[4]]]


def test_trainrepl_detail_includes_task_scoped_training_only_journal(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'opencode_training_repl_train15_20260907'
    (control / 'bundle').mkdir(parents=True)
    task = {'train': [{'input': [[0]], 'output': [[1]]}],
            'test': [{'input': [[2]]}]}
    (control / 'bundle' / 'challenges.json').write_text(json.dumps({'abc12345': task}))
    archive = tmp_path / 'runs' / 'opencode_training_repl_train15_20260907'
    record_dir = archive / 'pilot'
    scratch = record_dir / 'scratch' / 'scratch_abc12345'
    scratch.mkdir(parents=True)
    (record_dir / 'records.json').write_text(json.dumps({'records': [
        {'task_id': 'abc12345', 'training_ok': True, 'attempt_1': [[[1]]],
         'prompt': 'training prompt'},
    ]}))
    (scratch / 'training_repl_journal.jsonl').write_text(
        '{"time": 1, "code": "print(1)", "stdout": "1"}\n'
        'not-json\n'
        '{"time": 2, "code": "print(2)", "stdout": "2"}\n'
    )
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    monkeypatch.setattr(module, 'RESEARCH_ARCHIVE_ROOT', tmp_path / 'runs')

    detail = module.research_task_detail('trainrepl', 'reserved', 'abc12345')

    journal = detail['training_repl_journal']
    assert detail['provenance'] == 'Public TRAINING task'
    assert journal['scope'] == 'training_only'
    assert journal['path'].endswith('pilot/scratch/scratch_abc12345/training_repl_journal.jsonl')
    assert [entry['stdout'] for entry in journal['entries']] == ['1', '2']


def test_trainrepl_detail_omits_unscoped_journal(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'opencode_training_repl_train15_20260907'
    (control / 'bundle').mkdir(parents=True)
    (control / 'bundle' / 'challenges.json').write_text(json.dumps({
        'abc12345': {'train': [], 'test': [{'input': [[2]]}]},
    }))
    record_dir = tmp_path / 'runs' / 'opencode_training_repl_train15_20260907' / 'pilot'
    record_dir.mkdir(parents=True)
    (record_dir / 'records.json').write_text(json.dumps({'records': []}))
    # A run-level journal cannot be attributed to one task because the native
    # server journal schema has no task identifier.
    (record_dir / 'training_repl_journal.jsonl').write_text(
        '{"time": 1, "code": "print(1)"}\n'
    )
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    monkeypatch.setattr(module, 'RESEARCH_ARCHIVE_ROOT', tmp_path / 'runs')

    detail = module.research_task_detail('trainrepl', 'reserved', 'abc12345')

    assert detail['training_repl_journal'] is None


def test_vast_current_selects_original_random15_and_labels_evaluation(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'vast_l4_original_eval15_20260907'
    (control / 'bundle').mkdir(parents=True)
    (control / 'bundle' / 'PLAN.json').write_text(json.dumps({
        'dataset': 'ARC-AGI-2 public EVALUATION, uniform random15 from the 105 IDs remaining after the prior smallest15, 23 queries',
        'task_count': 15,
        'concurrency': 15,
    }))
    (control / 'LIVE_STATUS.json').write_text(json.dumps({
        'status': 'running', 'arms': [{'name': 'original_digits', 'status': 'running',
                                       'complete': 0, 'task_count': 15, 'top1': 0, 'top2': 0}],
        'rows': [], 'concurrency': 15,
    }))
    monkeypatch.setattr(module, 'ROOT', tmp_path)

    snapshot = module.vast_l4_current_snapshot()

    assert snapshot['run'] == 'l4originaleval'
    assert snapshot['scope'] == 'PUBLIC EVALUATION'
    assert 'uniform random15 from the 105' in snapshot['provenance']
    assert '23 queries' in snapshot['provenance']


def test_vast_current_selects_corrected_native_original_after_dispatch(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'opencode_original_random15_l4_native_tools_verified_20260908'
    control.mkdir(parents=True)
    (control / 'PLAN_DRAFT.json').write_text(json.dumps({
        'status': 'review_pending_not_dispatched', 'panel': {'task_count': 15, 'query_count': 23},
    }))
    # The native observer publishes this only after the actual run is live.
    (control / 'LIVE_STATUS.json').write_text(json.dumps({
        'status': 'running', 'arms': [{'name': 'original_native', 'status': 'running',
                                       'complete': 2, 'task_count': 15, 'top1': 1, 'top2': 2}],
        'rows': [], 'concurrency': 15,
        'provenance': 'PUBLIC EVALUATION · verified native tools · host-only scoring',
    }))
    monkeypatch.setattr(module, 'ROOT', tmp_path)

    snapshot = module.vast_l4_current_snapshot()

    assert snapshot['run'] == 'l4originalnative'
    assert snapshot['scope'] == 'PUBLIC EVALUATION'
    assert snapshot['arms'][0]['name'] == 'original_native'
    assert 'verified native tools' in snapshot['provenance']


def test_vast_current_preserves_native_unknown_terminal_status(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'opencode_original_random15_l4_native_tools_verified_20260908'
    control.mkdir(parents=True)
    (control / 'LIVE_STATUS.json').write_text(json.dumps({
        'status': 'unknown', 'terminal_status': 'unknown',
        'liveness': 'remote_controller_pid_probe_failed',
        'arms': [{'name': 'original_native', 'status': 'unknown',
                  'complete': 1, 'task_count': 15, 'top1': 1, 'top2': 1}],
        'rows': [], 'concurrency': 15,
        'provenance': 'PUBLIC EVALUATION · verified native tools · host-only scoring',
    }))
    monkeypatch.setattr(module, 'ROOT', tmp_path)

    snapshot = module.vast_l4_current_snapshot()

    assert snapshot['run'] == 'l4originalnative'
    assert snapshot['status'] == 'unknown'
    assert snapshot['terminal_status'] == 'unknown'
    assert snapshot['liveness'] == 'remote_controller_pid_probe_failed'


def test_vast_current_provider_stop_overrides_native_status_and_keeps_bank(
    monkeypatch, tmp_path,
):
    control = tmp_path / 'eval_out/opencode_original_random15_l4_native_tools_verified_20260908'
    control.mkdir(parents=True)
    (control / 'PLAN.json').write_text(json.dumps({'instance_id': 50192591}))
    (control / 'LIVE_STATUS.json').write_text(json.dumps({
        'status': 'unknown', 'arms': [{'name': 'original_native', 'status': 'unknown',
                                       'complete': 15, 'task_count': 15,
                                       'top1': 1.0, 'top2': 1.0,
                                       'official_top1_points': 1.0,
                                       'official_top2_points': 1.0,
                                       'score_status': 'final'}],
        'rows': [{'arm': 'original_native', 'task_id': 'abc12345',
                  'status': 'complete', 'top1': 1.0, 'top2': 1.0,
                  'top1_points': 1.0, 'top2_points': 1.0}],
        'concurrency': 15,
    }))
    stop = tmp_path / 'eval_out/vast_l4_joint_stop_20260908/API_STATUS.json'
    stop.parent.mkdir(parents=True)
    stop.write_text(json.dumps({
        'observed_utc': '2026-09-08T08:40:52Z',
        'instances': [{'id': 50192591, 'actual_status': 'exited',
                       'intended_status': 'stopped', 'cur_state': 'stopped'}],
    }))
    monkeypatch.setattr(module, 'ROOT', tmp_path)

    snapshot = module.vast_l4_current_snapshot()

    assert snapshot['run'] == 'l4originalnative'
    assert snapshot['status'] == 'provider_interrupted'
    assert snapshot['state'] == {'name': 'provider_interrupted', 'active': False, 'final': False}
    assert snapshot['arms'][0]['score_status'] == 'banked_provider_interrupted'
    assert snapshot['arms'][0]['score_is_final'] is False
    assert snapshot['arms'][0]['banked_top2_points'] == 1.0
    assert snapshot['arms'][0]['official_top2_points'] is None


def test_vast_current_does_not_promote_native_review_draft(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'opencode_original_random15_l4_native_tools_verified_20260908'
    control.mkdir(parents=True)
    (control / 'PLAN_DRAFT.json').write_text(json.dumps({
        'status': 'review_pending_not_dispatched', 'panel': {'task_count': 15, 'query_count': 23},
    }))
    monkeypatch.setattr(module, 'ROOT', tmp_path)

    snapshot = module.vast_l4_current_snapshot()

    assert snapshot.get('run') != 'l4originalnative'


def test_vast_current_exposes_prepared_original_random15_without_records(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'vast_l4_original_eval15_20260907'
    (control / 'bundle').mkdir(parents=True)
    (control / 'bundle' / 'PLAN.json').write_text(json.dumps({
        'task_count': 15, 'concurrency': 15,
    }))
    monkeypatch.setattr(module, 'ROOT', tmp_path)

    snapshot = module.vast_l4_current_snapshot()

    assert snapshot['status'] == 'queued'
    assert snapshot['run'] == 'l4originaleval'
    assert snapshot['scope'] == 'PUBLIC EVALUATION'
    assert snapshot['arms'][0]['complete'] == 0
    assert snapshot['rows'] == []


def test_vast_current_marks_stale_unreachable_original_eval_unconfirmed(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'vast_l4_original_eval15_20260907'
    (control / 'bundle').mkdir(parents=True)
    (control / 'bundle' / 'PLAN.json').write_text(json.dumps({
        'task_count': 15, 'concurrency': 15,
    }))
    (control / 'LIVE_STATUS.json').write_text(json.dumps({
        'generated_utc': '2026-09-07T22:16:27.678816+00:00',
        'status': 'running', 'arms': [{'name': 'original_digits', 'status': 'running',
                                       'complete': 0, 'task_count': 15, 'top1': 0,
                                       'top2': 0}],
        'rows': [{'task_id': 'a1b2c3d4', 'status': 'running',
                  'top1': None, 'top2': None}],
    }))
    (control / 'REMOTE_CONNECTIVITY_20260907.json').write_text(json.dumps({
        'instance_id': 50192591,
        'observed_utc': '2026-09-07T22:24:00Z',
        'api_status': 'running',
        'ssh_observations': [{'result': 'SSH banner timed out'}],
        'interpretation': 'SSH unavailable after the run; terminal status is unknown',
    }))
    monkeypatch.setattr(module, 'ROOT', tmp_path)

    snapshot = module.vast_l4_current_snapshot()

    assert snapshot['run'] == 'l4originaleval'
    assert snapshot['status'] == 'connection_lost'
    assert snapshot['terminal_status'] == 'unknown'
    assert snapshot['last_known_status'] == 'running'
    assert 'no score' in snapshot['warning'].lower()
    assert snapshot['arms'][0]['status'] == 'connection_lost'
    assert snapshot['arms'][0]['top2'] is None
    assert snapshot['rows'][0]['status'] == 'connection_lost'
    assert snapshot['rows'][0]['top2'] is None


def test_original_random15_research_detail_uses_evaluation_solutions(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'vast_l4_original_eval15_20260907'
    (control / 'bundle').mkdir(parents=True)
    task = {'train': [{'input': [[0]], 'output': [[1]]}],
            'test': [{'input': [[2]]}, {'input': [[4]]}]}
    (control / 'bundle/challenges.json').write_text(json.dumps({'abc12345': task}))
    archive = tmp_path / 'runs/vast_l4_original_eval15_20260907/public/pilot'
    archive.mkdir(parents=True)
    (archive / 'records.json').write_text(json.dumps({'records': [
        {'task_id': 'abc12345', 'test_index': i, 'training_ok_final': True,
         'attempt_1': grid, 'prompt': 'native solver prompt',
         'solver_source_final': 'def transform(grid): return grid'}
        for i, grid in [(1, [[5]]), (0, [[3]])]]}))
    (tmp_path / 'data').mkdir()
    (tmp_path / 'data/arc-agi-2_evaluation_solutions.json').write_text(json.dumps({'abc12345': [[[3]], [[5]]]}))
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    monkeypatch.setattr(module, 'RESEARCH_ARCHIVE_ROOT', tmp_path / 'runs')
    detail = module.research_task_detail('l4originaleval', 'original_digits', 'abc12345')
    assert detail['provenance'] == 'Public EVALUATION task'
    assert detail['gold'] == detail['candidates'] == [[[3]], [[5]]]
    assert detail['prompts'] == {'solver': 'native solver prompt'}
    assert detail['training_ok'] is True


def test_native_original_research_detail_uses_native_archive_and_frozen_panel(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'opencode_original_random15_l4_native_tools_verified_20260908'
    control.mkdir(parents=True)
    # During remote admission the native control may not have a copied bundle;
    # the dashboard is allowed to use the already frozen prompt-only panel.
    panel = tmp_path / 'eval_out' / 'opencode_random_eval15_20260907'
    panel.mkdir(parents=True)
    task = {'train': [{'input': [[0]], 'output': [[1]]}],
            'test': [{'input': [[2]]}, {'input': [[4]]}]}
    (panel / 'challenges.json').write_text(json.dumps({'abc12345': task}))
    archive = tmp_path / 'runs/opencode_original_random15_l4_native_tools_verified_20260908/pilot'
    archive.mkdir(parents=True)
    (archive / 'records.json').write_text(json.dumps({'records': [
        {'task_id': 'abc12345', 'test_index': i, 'training_ok_final': True,
         'attempt_1': grid, 'prompt': 'native tools solver prompt',
         'solver_source_final': 'def transform(grid): return grid'}
        for i, grid in [(1, [[5]]), (0, [[3]])]]}))
    (tmp_path / 'data').mkdir()
    (tmp_path / 'data/arc-agi-2_evaluation_solutions.json').write_text(
        json.dumps({'abc12345': [[[3]], [[5]]]})
    )
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    monkeypatch.setattr(module, 'RESEARCH_ARCHIVE_ROOT', tmp_path / 'runs')

    detail = module.research_task_detail('l4originalnative', 'original_native', 'abc12345')

    assert detail['provenance'] == 'Public EVALUATION task'
    assert detail['gold'] == detail['candidates'] == [[[3]], [[5]]]
    assert detail['prompts'] == {'solver': 'native tools solver prompt'}
    assert detail['training_ok'] is True


def test_failure_replay_panel_projects_frozen_records_without_outputs_or_labels(monkeypatch, tmp_path):
    archive = tmp_path / 'replay'
    run = archive / 'run'
    (run / 'results').mkdir(parents=True)
    (run / 'COMPLETED').write_text('done')
    (run / 'GENERATION_EXIT_CODE').write_text('0')
    (run / 'RUNNER_EXIT_CODE').write_text('0')
    (run / 'EXECUTION_SETTINGS.json').write_text(json.dumps({'concurrency': 30}))
    (archive / 'ARCHIVE_RECEIPT.json').write_text(json.dumps({'schema': 'receipt-v1'}))
    (run / 'results' / 'records.json').write_text(json.dumps({
        'completed_jobs': 2,
        'settings': {'scheduled_jobs': 2},
        'records': [
            {'task_id': 'a1b2c3d4', 'arm': 'fresh', 'training_ok': False,
             'error': 'MISMATCH expected labels should remain private', 'seconds': 12,
             'source': 'secret program', 'stages': [{'model_result': {'usage': {
                 'prompt_tokens': 10, 'completion_tokens': 4}}}]},
            {'task_id': 'a1b2c3d4', 'arm': 'repair_nothink', 'training_ok': True,
             'error': '', 'seconds': 4, 'source': 'secret program', 'stages': []},
        ],
    }))
    monkeypatch.setattr(module, 'FAILURE_REPLAY_ARCHIVE', archive)

    snapshot = module.failure_replay_snapshot()

    assert snapshot['state']['name'] == 'complete'
    assert snapshot['scheduled_jobs'] == snapshot['completed_jobs'] == 2
    assert snapshot['concurrency'] == 30
    assert snapshot['arms'][0]['training_passes'] == 0
    assert snapshot['arms'][1]['training_passes'] == 1
    assert snapshot['rows'][0]['outcome'] == 'training mismatch'
    assert snapshot['rows'][0]['tokens']['total'] == 14
    assert 'source' not in snapshot['rows'][0]
    assert 'error' not in snapshot['rows'][0]
    assert 'secret' not in json.dumps(snapshot)


def test_gh200_handoff_panel_reports_training_only_timing_and_tokens(monkeypatch, tmp_path):
    archive = tmp_path / 'handoff'
    run = archive / 'run'
    (run / 'results').mkdir(parents=True)
    (run / 'COMPLETED').write_text('done')
    (run / 'GLOBAL_STARTED_UNIX').write_text('100')
    (run / 'SERVER_STARTUP_SECONDS').write_text('12.5')
    (run / 'EXECUTION_SETTINGS.json').write_text(json.dumps({
        'model_id': 'qwen38-test', 'concurrency': 14,
        'budget_seconds': 900, 'query_inputs_visible': True,
        'query_labels_deployed': False, 'query_outputs_available': False,
        'prior_arm': 'repair_think4k',
    }))
    (run / 'PLAN.json').write_text(json.dumps({'cohort': {'concurrency': 14}}))
    (run / 'results' / 'records.json').write_text(json.dumps({
        'completed_jobs': 2,
        'settings': {'scheduled_jobs': 2},
        'records': [
            {'task_id': 'a1b2c3d4', 'arm': 'code_handoff', 'training_ok': False,
             'error': 'MISMATCH visible training pair', 'seconds': 4.0,
             'started_unix': 100, 'finished_unix': 104,
             'source': 'def transform(grid): return grid',
             'prior_arm': 'repair_think4k', 'prior_training_ok': False,
             'stages': [{'name': 'code_handoff', 'content': 'def transform(grid): return grid',
                         'seconds': 3.5, 'model_result': {'finish_reason': 'stop', 'usage': {
                             'prompt_tokens': 10, 'completion_tokens': 4, 'total_tokens': 14}}}]},
            {'task_id': 'e5f6a7b8', 'arm': 'code_handoff', 'training_ok': True,
             'error': '', 'seconds': 6.0,
             'started_unix': 100, 'finished_unix': 106,
             'stages': [{'name': 'code_handoff', 'content': 'good output',
                         'seconds': 5.5, 'model_result': {'usage': {
                             'prompt_tokens': 20, 'completion_tokens': 8}}}]},
        ],
    }))
    monkeypatch.setattr(module, 'GH200_HANDOFF14_ARCHIVE', archive)

    snapshot = module.gh200_handoff14_snapshot()

    assert snapshot['state']['name'] == 'complete'
    assert snapshot['scheduled_jobs'] == snapshot['completed_jobs'] == 2
    assert snapshot['training_passes'] == 1
    assert snapshot['concurrency'] == 14
    assert snapshot['wall_seconds_startup_inclusive'] == 6
    assert snapshot['server_startup_seconds'] == 12.5
    assert snapshot['total_tokens'] == 42
    assert snapshot['tokens_per_completed_item'] == 21
    assert snapshot['source']['official_score_status'] == 'not_applicable'
    assert snapshot['source']['query_labels_deployed'] is False
    assert snapshot['rows'][0]['outcome'] == 'training mismatch'
    assert snapshot['rows'][0]['finished_elapsed_seconds'] == 4
    assert snapshot['rows'][1]['tokens']['total'] == 28
    assert snapshot['rows'][0]['output'] == 'def transform(grid): return grid'


@pytest.mark.parametrize('panel', ['development', 'confirmation', 'eval15', 'wave2dev', 'wave2eval', 'pseudodev', 'pseudoeval'])
def test_task_detail_does_not_read_labels_before_assessment(monkeypatch, panel):
    monkeypatch.setattr(module.subprocess, 'run', lambda *a, **kw: SimpleNamespace(stdout='{"records": []}'))
    monkeypatch.setattr(module, 'score_view', lambda *a: None)
    def forbidden_read(path):
        raise AssertionError('A pending stage must never open solutions')
    monkeypatch.setattr(module, 'read', forbidden_read)
    assert module.task_detail(panel, 'digits-r0', '6e82a1ae')['gold'] is None


def test_task_detail_rejects_untrusted_paths():
    with pytest.raises(ValueError):
        module.task_detail('development', '../digits-r0', '6e82a1ae')


def test_research_hold_does_not_hide_running_or_completed_work(monkeypatch):
    monkeypatch.setattr(module, 'read', lambda p: {'status': 'held_for_matched_control', 'reason': 'matched control pending'})
    snapshot = {'panels': {
        'evalsupportstagealignedbalancedtrain': {'service': {'ActiveState': 'inactive'}, 'arms': [
            {'status': 'queued', 'tasks': [{'phase': 'queued'}]}, {'status': 'frozen', 'started_unix': 3}]},
        'evalsupporthard15stagealignedbalancedgrpo27': {'service': {'ActiveState': 'activating'}, 'arms': [
            {'status': 'queued', 'tasks': []}]},
    }}
    module.annotate_research_holds(snapshot)
    arms = snapshot['panels']['evalsupportstagealignedbalancedtrain']['arms']
    assert arms[0]['status'] == 'held'
    assert arms[0]['tasks'][0]['phase'] == 'held'
    assert arms[1]['status'] == 'frozen'
    assert snapshot['panels']['evalsupporthard15stagealignedbalancedgrpo27']['arms'][0]['status'] == 'queued'


@pytest.mark.parametrize('panel,unit', [
    ('evalsupporthard15matchedbase27', 'arc2-eval-support-fold-hard15-stagealigned-matched-base27-v1-20260907.service'),
    ('evalsupporthard15stageonly27', 'arc2-eval-support-fold-hard15-stagealigned-stageonly-adapter27-v1-20260907.service'),
])
def test_matched_base_collector_reads_its_actual_unit(monkeypatch, panel, unit):
    spec = importlib.util.spec_from_file_location('matched_collector', Path(__file__).parents[1] / 'scripts/collect_opencode_encoding_progress.py')
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)
    def show(args, **kwargs):
        assert args[2] == unit
        return SimpleNamespace(stdout='ActiveState=activating\nMainPID=123\nResult=success\n')
    monkeypatch.setattr(collector.subprocess, 'run', show)
    assert collector.service(panel)['MainPID'] == '123'


@pytest.mark.parametrize('panel,bundle_name', [
    ('evalsupporthard15grpo27', 'arc2_eval_support_fold_hard15_evalsupport_grpo27_v1_20260907'),
    ('evalsupporthard15stagealignedgrpo27', 'arc2_eval_support_fold_hard15_stagealigned_grpo27_v1_20260907'),
])
def test_dashboard_finds_actual_frozen_control_directory(monkeypatch, tmp_path, panel, bundle_name):
    repo = Path(__file__).parents[1]
    spec = importlib.util.spec_from_file_location('directory_collector', repo / 'scripts/collect_opencode_encoding_progress.py')
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)
    monkeypatch.setattr(collector, 'BASE', tmp_path / 'runs')
    monkeypatch.setattr(collector, 'STAGED', tmp_path / 'staged')
    monkeypatch.setattr(collector.subprocess, 'run', lambda *a, **kw: SimpleNamespace(stdout='', stderr='', returncode=0))
    root, data = collector.locations(panel)
    actual_name = json.loads((repo / 'eval_out' / bundle_name / 'PLAN.json').read_text())['arms'][0]
    arm = root / actual_name
    (arm / 'pilot').mkdir(parents=True)
    data.mkdir(parents=True)
    tid = '12345678'
    (data / 'challenges.json').write_text(json.dumps({tid: {'train': [], 'test': [{'input': [[0]]}]}}))
    (arm / 'GLOBAL_STARTED_UNIX').write_text('100')
    (arm / 'GENERATION_FROZEN').write_text('1970-01-01T00:03:20+00:00')
    (arm / 'pilot/records.json').write_text(json.dumps({'records': [
        {'task_id': tid, 'test_index': 0, 'attempt_1': [[0]], 'attempt_2': None, 'seconds': 100}]}))
    state = collector.collect()['panels'][panel]['arms'][0]
    assert state['name'] == actual_name
    assert state['status'] == 'frozen'
    assert state['tasks'][0]['phase'] == 'complete'
    assert collector.detail(panel, actual_name, tid)['records'][0]['attempt_1'] == [[0]]


def test_official_equivalents_weight_tasks_equally():
    solutions = {'a': [[[1]], [[2]]], 'b': [[[3]]]}
    submission = {'a': [{'attempt_1': [[1]], 'attempt_2': None}, {'attempt_1': None, 'attempt_2': [[2]]}],
                  'b': [{'attempt_1': None, 'attempt_2': None}]}
    result = module.official_equivalents(submission, solutions, ['a', 'b'])
    assert result['top1'] == .25  # Half of task a, zero of task b.
    assert result['top2'] == .5
    assert module.official_equivalents({}, solutions, ['a', 'b'])['top2'] == 0


def test_live_scoring_only_scores_completed_tasks(monkeypatch):
    monkeypatch.setattr(module, 'read', lambda p: {'a': [[[1]]], 'b': [[[2]]]})
    arm = {'tasks': [
        {'task_id': 'a', 'phase': 'complete', 'committed_predictions': [{'attempt_1': [[1]], 'attempt_2': None}]},
        {'task_id': 'b', 'phase': 'code', 'committed_predictions': None}]}
    module.score_completed_tasks(arm, 'training')
    assert arm['tasks'][0]['test_top1'] == 1
    assert 'test_top1' not in arm['tasks'][1]
    assert arm['live_scores']['top1'] == .5
    assert arm['tasks'][0]['committed_predictions'][0]['attempt_1'] == [[1]]


def test_consensus_ensemble_votes_without_using_labels_for_selection(monkeypatch):
    monkeypatch.setattr(module, 'read', lambda p: {'a': [[[1]]], 'b': [[[2]]]})
    def arm(name, a, b):
        return {'name': name, 'elapsed_seconds': 600, 'tasks': [
            {'task_id': 'a', 'phase': 'complete', 'committed_predictions': [{'attempt_1': a, 'attempt_2': None}]},
            {'task_id': 'b', 'phase': 'complete', 'committed_predictions': [{'attempt_1': b, 'attempt_2': None}]},
        ]}
    result = module.score_consensus_ensemble({'arms': [
        arm('x', [[1]], [[0]]), arm('y', [[1]], [[2]]), arm('z', [[0]], [[2]])]})
    assert result['top1_points'] == 2
    assert result['top2_points'] == 2
    assert result['oracle_union_points'] == 2
    assert result['completed_task_attempts'] == 6
    assert result['task_attempts_per_hour'] == 36


def test_stage_tokens_do_not_double_count_multi_query_tasks():
    spec = importlib.util.spec_from_file_location('encoding_collector', Path(__file__).parents[1] / 'scripts/collect_opencode_encoding_progress.py')
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)
    record = {'stages': [{'model_result': {'usage': {'steps': 1, 'input_tokens': 100, 'output_tokens': 20}}}]}
    assert collector.recorded_tokens([record, record])['total'] == 120
    assert collector.recorded_tokens([]) is None
    assert collector.recorded_tokens([{'stages': []}]) is None


def test_grpo_optimizer_view_reports_committed_evidence():
    spec = importlib.util.spec_from_file_location('encoding_collector_grpo', Path(__file__).parents[1] / 'scripts/collect_opencode_encoding_progress.py')
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)
    progress = {'groups_complete': 3, 'groups_planned': 32, 'updates': 2,
                'elapsed_seconds': 90, 'last_group': {'group': 3, 'task_id': '1234abcd',
                'rewards': [0.1, 0.7], 'completion_tokens': [100, 200],
                'exact_demo_samples': 1, 'exact_query_samples': 0}}
    result = collector.grpo_optimizer_view(progress, [{}, {}, {}, {}])
    assert result['samples_committed'] == 4
    assert result['last_group']['reward_min'] == 0.1
    assert result['last_group']['reward_max'] == 0.7
    assert result['last_group']['completion_tokens_total'] == 300


def test_grpo_optimizer_view_reports_final_training_receipt():
    spec = importlib.util.spec_from_file_location('encoding_collector_grpo_final', Path(__file__).parents[1] / 'scripts/collect_opencode_encoding_progress.py')
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)
    progress = {'status': 'complete', 'groups': 32, 'optimizer_updates': 32,
                'elapsed_seconds': 8758.8, 'task_summaries': [
                    {'group': 32, 'task_id': '1234abcd', 'rewards': [0.1, 0.4],
                     'exact_demo_samples': 0, 'exact_query_samples': 0}]}
    result = collector.grpo_optimizer_view(progress, [{}] * 128)
    assert result['groups_complete'] == result['groups_planned'] == result['updates'] == 32
    assert result['samples_committed'] == 128
    assert result['last_group']['group'] == 32
    assert result['last_group']['reward_max'] == 0.4


def test_outer_airv_stats_report_attempts_refill_queues_and_tokens():
    spec = importlib.util.spec_from_file_location('encoding_collector_outer', Path(__file__).parents[1] / 'scripts/collect_opencode_encoding_progress.py')
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)
    record = {'stages': [{'model_result': {'usage': {'input_tokens': 100, 'output_tokens': 20}}}]}
    payload = {'metadata': {
        'outer_airv_attempts': [
            {'training_verified': False, 'raw_records': [record, record]},
            {'training_verified': True, 'raw_records': [record]},
        ],
        'outer_airv_completion': {
            'tasks_with_verified_candidate': ['a'], 'high_priority_queued': 7,
            'diversity_queued': 3, 'active_workers': 15,
        },
    }}
    result = collector.outer_airv_stats(payload, 16, running=True)
    assert result['attempt_count'] == 2
    assert result['training_verified_attempt_count'] == 1
    assert result['active_workers_after_refill'] == 16
    assert result['high_priority_queued'] == 7
    assert result['tokens']['total'] == 240
    assert result['tokens']['per_reported_attempt'] == 120
    initial = collector.outer_airv_stats({}, 16, running=True)
    assert initial['attempt_count'] == 0
    assert initial['active_workers_after_refill'] == 16


def test_outer_airv_ensemble_uses_sample_counts(monkeypatch):
    monkeypatch.setattr(module, 'score_consensus_ensemble', lambda *a, **k: {
        'elapsed_seconds': 600, 'completed_task_attempts': 1,
    })
    result = module.score_outer_airv_ensemble({'arms': [
        {'outer_airv': {'attempt_count': 4, 'training_verified_attempt_count': 1,
                        'active_workers_after_refill': 16, 'high_priority_queued': 7,
                        'diversity_queued': 2,
                        'tokens': {'total': 400, 'reported_attempts': 4}}},
        {'outer_airv': {'attempt_count': 6, 'training_verified_attempt_count': 2,
                        'active_workers_after_refill': 15, 'high_priority_queued': 5,
                        'diversity_queued': 3,
                        'tokens': {'total': 900, 'reported_attempts': 6}}},
    ]})
    assert result['completed_task_attempts'] == 10
    assert result['training_verified_attempts'] == 3
    assert result['task_attempts_per_hour'] == 60
    assert result['active_workers'] == 31
    assert result['tokens_per_reported_attempt'] == 130


def test_viewer_scores_use_last_snapshot_within_official_cutoff(tmp_path):
    stage = tmp_path / 'development'
    arm = stage / 'digits-r0'
    observations = arm / 'publication_observations'
    observations.mkdir(parents=True)
    hashes = {}
    def artifact(path, value):
        path.write_text(json.dumps(value))
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    solutions = tmp_path / 'solutions.json'
    artifact(solutions, {'a': [[[1]], [[2]]], 'b': [[[3]]]})
    artifact(arm / 'panel.json', {'dev_task_ids': ['a', 'b']})
    for name, when, submission in [
        ('01', 3599, {'a': [{'attempt_1': [[1]], 'attempt_2': None}, {'attempt_1': None, 'attempt_2': [[2]]}], 'b': [{'attempt_1': None, 'attempt_2': None}]}),
        ('02', 3601, {'a': [{'attempt_1': [[1]], 'attempt_2': None}, {'attempt_1': [[2]], 'attempt_2': None}], 'b': [{'attempt_1': [[3]], 'attempt_2': None}]})]:
        artifact(observations / (name + '.submission.json'), submission)
        artifact(observations / (name + '.receipt.json'), {'observed_unix': when})
    scores = stage / 'scores.json'
    artifact(scores, {'labels_used_only_after_all_arms_frozen': True, 'panel': 'development',
        'results': {'digits-r0': [{'cutoff_seconds': 3600, 'task_macro': .5}]},
        'source_sha256': dict(hashes), 'solutions_path': str(solutions),
        'arm_metadata': {'digits-r0': {'global_started_unix': 0}}})
    artifact(stage / 'assessment.json', {'status': 'ENCODING_STAGE_ASSESSED', 'panel': 'development',
        'scores_sha256': hashes[str(scores)], 'selected_encoding': None, 'candidate_results': {}})
    result = module.score_view(tmp_path, 'development')['results']['digits-r0'][0]
    assert result['top1'] == .25 and result['top2'] == .5


def test_pseudocode_crossmodel_prepared_plan_is_not_claimed_queued(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'opencode_rlm_pseudocode_crossmodel_training15_20260908'
    panel_path = control / 'bundle' / 'challenges.json'
    task_id = 'abc12345'
    panel_path.parent.mkdir(parents=True)
    panel_path.write_text(json.dumps({task_id: {
        'train': [{'input': [[0]], 'output': [[1]]}],
        'test': [{'input': [[2]]}],
    }}))
    write_json(control / 'PLAN.json', {
        'experiment': 'opencode_rlm_pseudocode_code_crossmodel_training15_20260908',
        'panel': {'path': str(panel_path), 'task_ids': [task_id],
                  'source_challenges': 'data/arc-agi-2_training_challenges.json',
                  'sha256': 'panel-sha'},
        'models': {'teacher': {'family': 'Qwen3.8-27B'},
                   'coder_27b': {'family': 'Qwen3.8-27B'},
                   'coder_9b': {'family': 'Qwen3.5-9B'}},
        'policy': {'concurrency': 15},
    })
    monkeypatch.setattr(module, 'PSEUDOCODE_CROSSMODEL_CONTROL', control)
    monkeypatch.setattr(module, 'PSEUDOCODE_CROSSMODEL_PLAN', tmp_path / 'missing-plan.json')

    snapshot = module.pseudocode_crossmodel_snapshot()

    assert snapshot['status'] == 'prepared'
    assert snapshot['scope'] == 'PUBLIC TRAINING'
    assert snapshot['run'] == 'pseudocodecrossmodel'
    assert snapshot['source']['query_labels_used_only_host_side'] is True
    assert snapshot['source']['query_outputs_on_remote'] is False
    assert snapshot['current_stage'] is None
    assert [stage['status'] for stage in snapshot['stages']] == ['prepared'] * 3
    assert snapshot['official_top1_points'] is None
    assert snapshot['official_top2_points'] is None


def test_queue_retirement_marks_pseudocode_before_inference_without_score_failure(
    monkeypatch, tmp_path,
):
    control = tmp_path / 'eval_out' / 'opencode_rlm_pseudocode_crossmodel_training15_20260908'
    panel_path = control / 'bundle' / 'challenges.json'
    panel_path.parent.mkdir(parents=True)
    panel_path.write_text(json.dumps({'abc12345': {
        'train': [{'input': [[0]], 'output': [[1]]}],
        'test': [{'input': [[2]]}],
    }}))
    write_json(control / 'PLAN.json', {
        'run_id': 'opencode_rlm_pseudocode_crossmodel_training15_20260908',
        'panel': {'path': str(panel_path), 'task_ids': ['abc12345']},
        'policy': {'concurrency': 15},
    })
    write_json(control / 'QUEUE_RETIREMENT.json', {
        'status': 'retired_before_inference',
        'run_id': 'opencode_rlm_pseudocode_crossmodel_training15_20260908',
        'reason': 'queue retired before inference',
        'artifacts_preserved': True,
    })
    monkeypatch.setattr(module, 'PSEUDOCODE_CROSSMODEL_CONTROL', control)
    monkeypatch.setattr(module, 'PSEUDOCODE_CROSSMODEL_PLAN', tmp_path / 'missing-plan.json')

    snapshot = module.pseudocode_crossmodel_snapshot()

    assert snapshot['status'] == 'retired_before_inference'
    assert snapshot['state'] == {
        'name': 'retired_before_inference', 'active': False, 'final': True,
    }
    assert snapshot['retired_before_inference'] is True
    assert snapshot['historical_records_preserved'] is True
    assert snapshot['official_top2_points'] is None
    assert snapshot['retirement_reason'] == 'queue retired before inference'


def test_queue_retirement_marker_is_run_bound(monkeypatch, tmp_path):
    control = tmp_path / 'queue'
    control.mkdir()
    write_json(control / 'QUEUE_RETIREMENT.json', {
        'status': 'retired_before_inference', 'run_id': 'other-run',
    })
    original = {'status': 'queued', 'visible': True}

    result = module._apply_queue_retirement(original, control, 'expected-run')

    assert result is original
    assert result['status'] == 'queued'


def test_pseudocode_crossmodel_projects_stage_progress_and_separates_teacher_score(
    monkeypatch, tmp_path,
):
    control = tmp_path / 'eval_out' / 'opencode_rlm_pseudocode_crossmodel_training15_20260908'
    panel_path = control / 'bundle' / 'challenges.json'
    task_ids = ['abc12345', 'def67890']
    panel_path.parent.mkdir(parents=True)
    panel_path.write_text(json.dumps({task_id: {
        'train': [{'input': [[0]], 'output': [[1]]}],
        'test': [{'input': [[2]]}],
    } for task_id in task_ids}))
    write_json(control / 'PLAN.json', {
        'panel': {'path': str(panel_path), 'task_ids': task_ids, 'sha256': 'panel-sha'},
        'models': {'teacher': {'family': 'Qwen3.8-27B'},
                   'coder_27b': {'family': 'Qwen3.8-27B'},
                   'coder_9b': {'family': 'Qwen3.5-9B'}},
        'policy': {'concurrency': 15},
        'dashboard': {'stage_roots': {
            'teacher27': 'teacher', 'coder27': 'coder27', 'coder9': 'coder9',
        }},
    })
    write_json(control / 'LIVE_STATUS.json', {
        'status': 'running', 'current_stage': 'coder27',
        'stages': {
            'teacher27': {
                'status': 'complete',
                'rows': [
                    {'task_id': task_ids[0], 'status': 'complete',
                     'teacher_artifact_valid': True},
                    {'task_id': task_ids[1], 'status': 'complete',
                     'teacher_artifact_valid': True},
                ],
            },
            'coder27': {
                'status': 'running',
                'rows': [{'task_id': task_ids[0], 'status': 'complete',
                          'training_ok': True, 'training_top1_points': 1.0,
                          'training_top2_points': 1.0,
                          'tokens': {'prompt': 10, 'completion': 5, 'total': 15,
                                     'available': True}, 'seconds': 12.0}],
            },
            'coder9': {'status': 'prepared', 'rows': []},
        },
    })
    monkeypatch.setattr(module, 'PSEUDOCODE_CROSSMODEL_CONTROL', control)
    monkeypatch.setattr(module, 'PSEUDOCODE_CROSSMODEL_PLAN', tmp_path / 'missing-plan.json')

    snapshot = module.pseudocode_crossmodel_snapshot()
    stages = {stage['name']: stage for stage in snapshot['stages']}

    assert snapshot['status'] == 'running'
    assert snapshot['current_stage'] == 'coder27'
    assert stages['teacher27']['completed_tasks'] == 2
    assert stages['teacher27']['teacher_artifacts_valid'] == 2
    assert stages['teacher27']['training_top2_points'] is None
    assert stages['coder27']['completed_tasks'] == 1
    assert stages['coder27']['training_top2_points'] == 1.0
    assert stages['coder27']['tokens']['total'] == 15
    rows = {(row['stage'], row['task_id']): row for row in snapshot['rows']}
    assert rows[('teacher27', task_ids[0])]['training_top2_points'] is None
    assert rows[('coder27', task_ids[0])]['training_top2_points'] == 1.0


def test_pseudocode_crossmodel_route_is_explicit_training_projection(monkeypatch, tmp_path):
    control = tmp_path / 'eval_out' / 'opencode_rlm_pseudocode_crossmodel_training15_20260908'
    panel_path = control / 'bundle' / 'challenges.json'
    panel_path.parent.mkdir(parents=True)
    panel_path.write_text(json.dumps({'abc12345': {
        'train': [{'input': [[0]], 'output': [[1]]}],
        'test': [{'input': [[2]]}],
    }}))
    write_json(control / 'PLAN.json', {
        'panel': {'path': str(panel_path), 'task_ids': ['abc12345']},
        'policy': {'concurrency': 15},
    })
    monkeypatch.setattr(module, 'PSEUDOCODE_CROSSMODEL_CONTROL', control)
    monkeypatch.setattr(module, 'PSEUDOCODE_CROSSMODEL_PLAN', tmp_path / 'missing-plan.json')
    server = module.ThreadingHTTPServer(('127.0.0.1', 0), module.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(f'http://127.0.0.1:{server.server_port}/api/gh200-rlm-pseudocode-crossmodel', timeout=5) as response:
            payload = json.loads(response.read())
        assert payload['status'] == 'prepared'
        assert payload['scope'] == 'PUBLIC TRAINING'
        assert payload['query_labels_deployed'] is False
        assert payload['official_top2_points'] is None
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_running_now_dashboard_is_first_and_separates_active_queue_and_teacher():
    html = (Path(__file__).parents[1] / 'dashboard/opencode-encodings.html').read_text()
    running = html.index('<section id="running-now-section"')
    matched = html.index('<section id="matched-public-pairs-section"')
    assert running < matched
    assert '<a href="#running-now-heading"' in html
    assert 'id="running-now-tasks"' in html
    assert 'function renderRunningNow(sources)' in html
    assert '/api/gh200-rlm-all9b-autonomous-public-eval15' in html
    assert '/api/gh200-rlm-pseudocode-crossmodel-public' in html
    assert '/api/gh200-rlm-27b-autonomous-public-eval15' in html
    assert 'Owned-server transport canary' in html
    assert 'teacher has no solve score' in html
    assert 'The older random15 detail panel below has a stale observation.' in html
    # The current strip is intentionally visible while the API populates it;
    # a failed poll reports unavailable instead of hiding the current-work view.
    assert '<section id="running-now-section" aria-labelledby="running-now-heading">' in html
