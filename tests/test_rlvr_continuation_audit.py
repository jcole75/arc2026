import importlib
from pathlib import Path

from scripts.poll_rlvr_harness_adaptation_20260919 import sibling_counts
from scripts.rlvr_training_diagnostics import group_diagnostics, summarize_groups


def test_continuation_admits_all_sizes_and_preserves_rescue_reasoning(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    module = importlib.import_module('run_rlvr_harness_continuation_20260920')
    tasks = {
        'tiny': {'train': [{'input': [[0]], 'output': [[0]]}], 'test': [{'input': [[0]]}]},
        'large': {'train': [{'input': [[0]*30]*30, 'output': [[0]*30]*30}]*4,
                  'test': [{'input': [[0]*30]*30}]},
    }
    assert set(module.curriculum(tasks, 1)) == set(tasks)
    command = module.episode_command(Path('/episode'), 'large', Path('/source'), 18400, 600)
    assert '--no-write-rescue-disable-thinking' not in command
    assert '--prompt-only-test-inputs' in command
    assert '--sandbox-network-mode' in command


def test_missing_historical_sibling_evidence_remains_unknown():
    assert sibling_counts({}) == {'training_perfect_siblings': None, 'query_exact_siblings': None}
    assert sibling_counts({'training_perfect': [False, True], 'query_exact_fraction': [0, 0.5]}) == {
        'training_perfect_siblings': 1, 'query_exact_siblings': 0}


def test_diagnostics_include_unproductive_hard_groups():
    hard = {"identity": {"task_id": "hard"}, "episodes": [
        {"valid": True, "reward": 0, "generated_tokens": 12, "query_exact_fraction": 0,
         "training_metrics": {"source_written": False, "training_perfect": False}},
        {"valid": False, "error": "capture failed"}]}
    row = group_diagnostics(hard, {"source": "evaluation", "size_quartile": 3},
                            "group_invalid")
    summary = summarize_groups([row])["strata"][0]
    assert summary["groups"] == 1 and summary["updates"] == 0
    assert summary["attempted_siblings"] == 2 and summary["invalid_siblings"] == 1
    assert summary["rollout_tokens"] == 12 and summary["selected_tokens"] == 0


def test_extended_retry_uses_no_query_labels_and_is_not_triggered_by_infra_failure(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    module = importlib.import_module('run_rlvr_harness_continuation_20260920')
    failed = {"valid": True, "training_metrics": {"source_written": False}}
    assert module.needs_extended_rollout([failed, failed])
    assert not module.needs_extended_rollout([failed, {"valid": False}])
    assert not module.needs_extended_rollout([failed, {
        "valid": True, "training_metrics": {"source_written": True}, "query_exact_fraction": 0}])


def test_no_solver_group_is_recorded_without_an_optimizer_update(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    module = importlib.import_module('run_rlvr_harness_continuation_20260920')
    episodes = [
        {"valid": True, "reward": -0.07, "generated_tokens": 22000,
         "training_metrics": {"source_written": False}},
        {"valid": True, "reward": -0.14, "generated_tokens": 46000,
         "training_metrics": {"source_written": False}},
    ]
    assert module.no_solver_written(episodes)
    row = group_diagnostics({"identity": {"task_id": "hard"}, "episodes": episodes},
                            {"source": "evaluation", "size_quartile": 3},
                            "skip_no_solver_written")
    summary = summarize_groups([row])["strata"][0]
    assert summary["groups"] == summary["no_solver_groups"] == 1
    assert summary["updates"] == summary["selected_tokens"] == 0
    assert summary["rollout_tokens"] == 68000
    episodes[1]["training_metrics"]["source_written"] = True
    assert not module.no_solver_written(episodes)


def test_failed_updates_are_included_in_admission_denominator():
    group = {"identity": {"task_id": "failed"}, "episodes": [
        {"valid": True, "reward": 0.5, "generated_tokens": 10},
        {"valid": True, "reward": 0.0, "generated_tokens": 20}]}
    row = group_diagnostics(group, {"source": "evaluation", "size_quartile": 3}, "update_failed")
    summary = summarize_groups([row])["strata"][0]
    assert summary["groups"] == 1 and summary["updates"] == 0
    assert summary["failed_updates"] == 1 and summary["rollout_tokens"] == 30
