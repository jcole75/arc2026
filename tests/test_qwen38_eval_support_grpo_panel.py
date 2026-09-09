import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "eval_out/qwen38_27b_eval_support_grpo_v1_20260907"


def test_eval_support_grpo_is_disjoint_and_omits_real_eval_queries() -> None:
    source = json.loads((ROOT / "data/arc-agi-2_evaluation_challenges.json").read_text())
    challenges = json.loads((BUNDLE / "data/evaluation_support_challenges.json").read_text())
    solutions = json.loads((BUNDLE / "data/host_only_support_solutions.json").read_text())
    split = json.loads((BUNDLE / "data/split_manifest.json").read_text())
    excluded = set(split["excluded_holdout30_ids"]) | set(split["excluded_real_eval15_ids"]) | set(split["excluded_prior_mixed_support_ids"]) | set(split["excluded_hard15_validation_ids"])
    assert len(challenges) == 32
    assert set(challenges) == set(solutions) == set(split["task_ids"])
    assert not set(challenges) & excluded
    assert split["evaluation_query_answers_read"] is False
    for task_id, task in challenges.items():
        fold = split["provenance"][task_id]["held_out_support_index"]
        assert task["test"] == [{"input": source[task_id]["train"][fold]["input"]}]
        assert solutions[task_id] == [source[task_id]["train"][fold]["output"]]
        assert len(task["train"]) == len(source[task_id]["train"]) - 1
        assert all(set(row) == {"input"} for row in task["test"])
        assert all(row not in task["test"] for row in source[task_id]["test"])


def test_runner_keeps_support_labels_host_only() -> None:
    run = (BUNDLE / "run_rollouts.sh").read_text()
    assert "host_only_support_solutions.json" in run
    assert "evaluation_support_challenges.json" in run
    assert "forbidden_evaluation_tasks.json" in run
    assert "--groups 32 --group-size 4 --concurrency 30" in run
    assert "query labels stay outside every model prompt" in run


def test_dashboard_exposes_live_rollout_samples() -> None:
    collector = (ROOT / "scripts/collect_opencode_encoding_progress.py").read_text()
    server = (ROOT / "scripts/serve_opencode_encoding_dashboard.py").read_text()
    html = (ROOT / "dashboard/opencode-encodings.html").read_text()
    assert "evalsupportgrpo" in collector
    assert "qwen38_27b_eval_support_grpo_v1_20260907" in collector
    assert "evalsupportgrpo" in server
    assert 'id="evalsupportgrpo"' in html
    assert "panelNames.evalsupportgrpo" in html


def test_training_waits_for_frozen_variable_reward_rollouts() -> None:
    run = (BUNDLE / "run_train.sh").read_text()
    service = (BUNDLE / "arc-qwen38-27b-eval-support-grpo-train-v1-20260907.service").read_text()
    plan = json.loads((BUNDLE / "TRAIN_PLAN.json").read_text())
    assert '[[ -f "$rollout_root/ROLLOUTS_FROZEN"' in run
    assert "len(rows)==128 and len(g)==32" in run
    assert "any(len(set(round(x,8) for x in v))>1" in run
    assert "--forbidden-challenges" in run
    assert "--max-total-training-tokens 12500" in run
    assert "Requires=arc-qwen38-27b-eval-support-grpo-rollouts" in service
    assert plan["admission_gate"].startswith("128 frozen samples")
    assert plan["label_safety"]["hard15_validation_task_overlap"] is False
