import hashlib
import json
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "eval_out/arc2_eval_support_fold_hard15_v1_20260907"


def test_panel_uses_only_new_label_safe_public_eval_support_folds() -> None:
    source = json.loads((ROOT / "data/arc-agi-2_evaluation_challenges.json").read_text())
    challenges = json.loads((BUNDLE / "data/challenges.json").read_text())
    solutions = json.loads((BUNDLE / "local_scoring/solutions.json").read_text())
    split = json.loads((BUNDLE / "data/split_manifest.json").read_text())

    assert len(challenges) == 15
    assert set(challenges) == set(solutions) == set(split["task_ids"])
    assert not set(challenges) & set(split["excluded_holdout30_ids"])
    assert not set(challenges) & set(split["excluded_official_eval15_ids"])
    assert not set(challenges) & set(split["excluded_prior_support_fold_ids"])
    assert split["selection_uses_evaluation_query_answers"] is False
    assert split["original_evaluation_queries_present"] is False

    for task_id, challenge in challenges.items():
        provenance = split["provenance"][task_id]
        fold = provenance["held_out_support_index"]
        original = source[task_id]
        assert provenance["source_split"] == "public_evaluation"
        assert challenge["test"] == [{"input": original["train"][fold]["input"]}]
        assert solutions[task_id] == [original["train"][fold]["output"]]
        assert len(challenge["train"]) == len(original["train"]) - 1
        assert all(set(query) == {"input"} for query in challenge["test"])
        assert all(query not in challenge["test"] for query in original["test"])


def test_remote_manifest_excludes_host_scoring_file() -> None:
    checksum = (BUNDLE / "SHA256SUMS").read_text()
    assert "solutions" not in checksum
    assert "local_scoring" not in checksum
    for line in checksum.splitlines():
        expected, name = line.split("  ", 1)
        assert hashlib.sha256((BUNDLE / name).read_bytes()).hexdigest() == expected

    expected, name = (BUNDLE / "LOCAL_SCORING_SHA256SUMS").read_text().strip().split("  ", 1)
    assert hashlib.sha256((BUNDLE / name).read_bytes()).hexdigest() == expected


def test_plan_defines_panel_as_next_development_gate() -> None:
    plan = json.loads((BUNDLE / "PLAN.json").read_text())
    assert plan["status"] == "queued_after_concise_validation_before_real_eval15"
    assert plan["composition"] == {"public_evaluation_support_folds": 15}
    assert plan["label_safety"]["evaluation_query_answers_used"] is False
    assert "not an official" in plan["interpretation"]


def test_remote_runner_preserves_label_boundary_and_runtime_contract() -> None:
    run = (BUNDLE / "run_one.sh").read_text()
    service = (BUNDLE / "arc2-eval-support-fold-hard15-v1-20260907.service").read_text()
    assert "local_scoring" not in run
    assert "solutions.json" not in run
    assert "len(tasks)==15" in run
    assert "excluded_holdout30_ids" in run
    assert "excluded_official_eval15_ids" in run
    assert "excluded_prior_support_fold_ids" in run
    assert "--prompt-only-test-inputs" in run
    assert "--opencode-sandbox" in run
    assert "--concurrency 32" in run
    assert "runtime-v50-disconnect-cancel" in service


def test_local_finalizer_scores_only_after_freeze(tmp_path: Path) -> None:
    plan = json.loads((BUNDLE / "PLAN.json").read_text())
    solutions = json.loads((BUNDLE / "local_scoring/solutions.json").read_text())
    (tmp_path / "ALL_ARMS_FROZEN").write_text("frozen\n")
    arm = tmp_path / plan["arms"][0]
    (arm / "pilot").mkdir(parents=True)
    (arm / "GENERATION_FROZEN").write_text("frozen\n")
    (arm / "ALL_ARMS_FROZEN").write_text("frozen\n")
    (arm / "GLOBAL_STARTED_UNIX").write_text(str(time.time() - 10))
    (arm / "EXECUTION_SETTINGS.json").write_text(
        json.dumps({"query_outputs_available_to_model": False})
    )
    (arm / "ADAPTER_SHA256SUMS").write_text("fixture\n")
    submission = {
        task_id: [{"attempt_1": target, "attempt_2": []} for target in targets]
        for task_id, targets in solutions.items()
    }
    (arm / "pilot/submission.json").write_text(json.dumps(submission))
    (arm / "pilot/records.json").write_text(
        json.dumps({"records": list(solutions), "metadata": {"outer_airv_attempts": []}})
    )
    output = tmp_path / "RESULT.json"
    subprocess.run(
        ["python3", str(BUNDLE / "finalize_local.py"), "--root", str(tmp_path), "--output", str(output)],
        check=True,
    )
    result = json.loads(output.read_text())
    assert result["scored_host_side_after_all_arms_frozen"] is True
    assert result["evaluation_query_answers_used"] is False
    assert result["arms"][0]["official_equivalent_top2_points"] == 15


def test_dashboard_exposes_hard_eval_support_gate() -> None:
    collector = (ROOT / "scripts/collect_opencode_encoding_progress.py").read_text()
    server = (ROOT / "scripts/serve_opencode_encoding_dashboard.py").read_text()
    html = (ROOT / "dashboard/opencode-encodings.html").read_text()
    assert "evalsupporthard15" in collector
    assert "arc2_eval_support_fold_hard15_v1_20260907" in collector
    assert "eval_support_fold" in server
    assert 'id="evalsupporthard15"' in html
    assert "panelNames.evalsupporthard15" in html
    assert "evalsupporthard15base27" in collector
    assert "eval_support_fold" in server
    assert 'id="evalsupporthard15base27"' in html
    assert "evalsupporthard15grpo27" in collector
    assert "evalsupporthard15grpo27" in server
    assert 'id="evalsupporthard15grpo27"' in html


def test_unadapted_27b_control_uses_same_panel_without_remote_labels() -> None:
    bundle = ROOT / "eval_out/arc2_eval_support_fold_hard15_base27_v1_20260907"
    source = json.loads((BUNDLE / "data/challenges.json").read_text())
    challenges = json.loads((bundle / "data/challenges.json").read_text())
    run = (bundle / "run_one.sh").read_text()
    plan = json.loads((bundle / "PLAN.json").read_text())
    assert challenges == source
    assert "local_scoring" not in run
    assert "solutions.json" not in run
    assert "--prompt-only-test-inputs" in run
    assert "--opencode-sandbox" in run
    assert "--concurrency 30" in run
    assert "--precommit-reasoning-budget 8192" in run
    assert "--stop-on-training-pass" in run
    assert "--max-unmodified-solver-steps 0" in run
    assert "--enable-lora" not in run
    assert plan["comparison"] == "paired panel against rejected concise9b-r0"
    assert plan["label_safety"]["held_out_support_outputs_available_to_model"] is False


def test_27b_rewrite_arm_uses_training_feedback_with_lower_concurrency() -> None:
    bundle = ROOT / "eval_out/arc2_eval_support_fold_hard15_base27_rewrite_v1_20260907"
    run = (bundle / "run_one.sh").read_text()
    plan = json.loads((bundle / "PLAN.json").read_text())
    assert json.loads((bundle / "data/challenges.json").read_text()) == json.loads(
        (BUNDLE / "data/challenges.json").read_text()
    )
    assert "--pseudocode-reasoning-code-rewrite" in run
    assert "--pseudocode-reasoning-code-budget 8192" in run
    assert "--detailed-training-feedback" in run
    assert "--concurrency 15" in run
    assert "local_scoring" not in run and "solutions.json" not in run
    assert plan["runtime"]["startup_inclusive_budget_seconds"] == 600
    assert plan["label_safety"]["evaluation_query_answers_used"] is False


def test_eval_support_grpo_validation_is_frozen_on_the_disjoint_hard_panel() -> None:
    bundle = ROOT / "eval_out/arc2_eval_support_fold_hard15_evalsupport_grpo27_v1_20260907"
    run = (bundle / "run_one.sh").read_text()
    service = (
        bundle
        / "arc2-eval-support-fold-hard15-evalsupport-grpo27-v1-20260907.service"
    ).read_text()
    plan = json.loads((bundle / "PLAN.json").read_text())
    assert json.loads((bundle / "data/challenges.json").read_text()) == json.loads(
        (BUNDLE / "data/challenges.json").read_text()
    )
    assert "local_scoring" not in run and "solutions.json" not in run
    assert "qwen38_27b_eval_support_grpo_train_v1_20260907/training" in run
    assert "--enable-lora" in run and "--lora-modules" in run
    assert "--prompt-only-test-inputs" in run and "--opencode-sandbox" in run
    assert "--concurrency 30" in run
    assert ':/root/.cache/vllm' not in run
    assert "--max-model-len 262144" in run
    assert "--max-num-batched-tokens 32768" in run
    assert plan["selection_frozen_before_checkpoint_scoring"] is True
    assert plan["promotion_gate"]["required_top2_points"] == 3
    assert plan["label_safety"]["training_and_validation_task_overlap"] is False
    assert "Requires=arc-qwen38-27b-eval-support-grpo-train" not in service
    assert "wait_and_run.sh" in service
    wait = (bundle / "wait_and_run.sh").read_text()
    assert "TRAINING_COMPLETE.json" in wait
    assert "adapter_model.safetensors" in wait
    assert 'exec "$bundle/run_all.sh"' in wait
