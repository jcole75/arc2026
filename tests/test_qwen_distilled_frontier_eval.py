import json
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "eval_out/qwen_distilled_frontier_eval_stratified15_v1_20260907"


def test_frontier_eval_uses_public_eval_outside_holdout30_without_solutions() -> None:
    plan = json.loads((BUNDLE / "PLAN.json").read_text())
    split = json.loads((BUNDLE / "data/split_manifest.json").read_text())
    challenges = json.loads((BUNDLE / "data/challenges.json").read_text())
    task_ids = plan["panel"]["task_ids"]

    assert len(task_ids) == 15
    assert task_ids == split["development_ids"]
    assert set(task_ids) == set(challenges)
    assert not set(task_ids) & set(split["excluded_holdout30_ids"])
    assert all(set(query) == {"input"} for task in challenges.values() for query in task["test"])
    assert not list(BUNDLE.rglob("*solutions*"))
    assert plan["label_safety"]["evaluation_solutions_present_on_gh200"] is False
    assert plan["label_safety"]["policies_frozen_before_scoring"] is True


def test_frontier_eval_runs_only_training_promoted_finalist_with_fixed_budget() -> None:
    run_all = (BUNDLE / "run_all.sh").read_text()
    direct = (BUNDLE / "run_direct27.sh").read_text()
    reasoning = (BUNDLE / "run_reasoning9b.sh").read_text()
    concise = (BUNDLE / "run_concise9b.sh").read_text()
    service = (BUNDLE / "arc-qwen-distilled-frontier-eval-stratified15-v1-20260907.service").read_text()
    plan = json.loads((BUNDLE / "PLAN.json").read_text())

    assert '"$base/direct27u16-r0"' not in run_all
    assert '"$base/direct27u32-r0"' not in run_all
    assert '"$base/reasoning9bu64-r0"' not in run_all
    assert '"$base/concise9b-r0"' in run_all
    assert "budget=600" in direct and '"concurrency":30' in direct
    assert "reasoning_budget=1024" in concise and '"concurrency":32' in concise
    assert "reasoning_budget=8192" in reasoning and "completion_limit=16384" in reasoning
    assert "qwen35_9b_grpo_teacher_reasoning_distill_train_v1_20260907" in reasoning
    for runner in (direct, reasoning, concise):
        assert "--joint-pseudocode-code" in runner
        assert "--prompt-only-test-inputs" in runner
        assert "'task_count':15" in runner
        assert "'task_count':16" not in runner
    assert "arc2-eval-support-fold-hard15-v1-20260907.service" in service
    assert plan["queue_dependency"] == "arc2-eval-support-fold-hard15-v1-20260907.service"
    for script in ("run_all.sh", "run_direct27.sh", "run_reasoning9b.sh", "run_concise9b.sh"):
        subprocess.run(["bash", "-n", str(BUNDLE / script)], check=True)

    receipt = json.loads((BUNDLE / "ELIMINATION_RECEIPT.json").read_text())
    assert receipt["kept_arm"] == "concise9b-r0"
    assert set(receipt["eliminated_arms"]) == {
        "direct27u16-r0", "direct27u32-r0", "reasoning9bu64-r0"
    }
    assert receipt["public_evaluation_query_scores_used"] is False


def test_frontier_eval_and_live_training_progress_are_exposed_on_dashboard() -> None:
    collector = (ROOT / "scripts/collect_opencode_encoding_progress.py").read_text()
    server = (ROOT / "scripts/serve_opencode_encoding_dashboard.py").read_text()
    html = (ROOT / "dashboard/opencode-encodings.html").read_text()

    assert "distillfrontiereval15" in collector
    assert "distillfrontiereval15" in server
    assert 'id="distillfrontiereval15"' in html
    assert "training_reasoning_distill_progress" in collector
    assert "last_training_progress(reasoning_distill_root)" in collector
    assert "reasonDistillp.update" in html
    assert "reasonDistillp.tokens_seen" in html
    assert "reasoning_distill_selection" in collector
    assert 'id="reasoning-selection"' in html
    assert "selected_checkpoint_update" in html


def test_update64_throughput_arm_was_frozen_without_public_eval_labels() -> None:
    plan = json.loads((BUNDLE / "PLAN.json").read_text())
    receipt = json.loads((BUNDLE / "THROUGHPUT_ARM_PREREGISTRATION.json").read_text())
    assert "reasoning9bu64-r0" not in plan["arms"]
    elimination = json.loads((BUNDLE / "ELIMINATION_RECEIPT.json").read_text())
    assert "reasoning9bu64-r0" in elimination["eliminated_arms"]
    assert receipt["status"] == "frozen_before_public_eval_scoring"
    assert receipt["active_public_eval_completed_records_at_decision"] == 0
    assert receipt["decision_inputs"] == "public-training validation only"
    assert receipt["public_training_validation"]["update10"]["official_top2_points"] == 4.0
    assert receipt["public_training_validation"]["update64"]["official_top2_points"] == 4.0
    assert receipt["public_training_validation"]["update64"]["airv_attempts"] > receipt["public_training_validation"]["update10"]["airv_attempts"]


def test_full_reasoning_student_uses_teacher_compatible_ceiling() -> None:
    bundles = (
        ROOT / "eval_out/qwen35_9b_grpo_teacher_reasoning_distill_eval_v1_20260907",
        ROOT / "eval_out/qwen35_9b_reasoning_distill_eval_stratified15_v1_20260907",
    )
    for bundle in bundles:
        plan = json.loads((bundle / "PLAN.json").read_text())
        runner = (bundle / "run_one.sh").read_text()
        assert plan["reasoning_token_ceiling"] == 8192
        assert plan["total_completion_token_ceiling"] == 16384
        assert "54 of 181" in plan["reasoning_token_ceiling_basis"]
        assert "reasoning_budget=8192" in runner
        assert "completion_limit=16384" in runner
        assert '"reasoning_token_ceiling":$reasoning_budget' in runner
        assert '"total_completion_token_ceiling":$completion_limit' in runner
        assert "startup_inclusive_budget_seconds" in runner


def test_queued_multiarm_evaluations_preserve_frozen_arms_on_retry() -> None:
    bundles = (
        ROOT / "eval_out/qwen35_9b_grpo_teacher_reasoning_distill_eval_v1_20260907",
        ROOT / "eval_out/qwen35_9b_reasoning_distill_eval_stratified15_v1_20260907",
        ROOT / "eval_out/qwen38_27b_pseudocode_direct_self_distill_eval_v1_20260907",
        ROOT / "eval_out/qwen35_9b_concise_reasoning_distill_eval_v1_20260907",
        ROOT / "eval_out/qwen_distilled_frontier_eval_stratified15_v1_20260907",
    )
    for bundle in bundles:
        runner = (bundle / "run_all.sh").read_text()
        assert 'if [[ -f "$base/ALL_ARMS_FROZEN" ]]; then exit 0; fi' in runner
        assert "mkdir -p \"$base\"" in runner
        assert runner.count("/ALL_ARMS_FROZEN") >= 2


def test_queued_9b_evaluations_reuse_vllm_compile_cache() -> None:
    runners = (
        ROOT / "eval_out/qwen35_9b_grpo_teacher_reasoning_distill_eval_v1_20260907/run_one.sh",
        ROOT / "eval_out/qwen35_9b_reasoning_distill_eval_stratified15_v1_20260907/run_one.sh",
        ROOT / "eval_out/qwen35_9b_concise_reasoning_distill_eval_v1_20260907/run_one.sh",
        ROOT / "eval_out/qwen_distilled_frontier_eval_stratified15_v1_20260907/run_reasoning9b.sh",
        ROOT / "eval_out/qwen_distilled_frontier_eval_stratified15_v1_20260907/run_concise9b.sh",
    )
    for path in runners:
        source = path.read_text()
        assert "cache=/home/ubuntu/.cache/arc-vllm-qwen35-9b-v0271" in source
        assert '"$cache:/root/.cache/vllm"' in source
        assert '"persistent_vllm_compile_cache":true' in source


def test_queued_direct27_frontier_reuses_vllm_compile_cache() -> None:
    source = (BUNDLE / "run_direct27.sh").read_text()
    assert "cache=/home/ubuntu/.cache/arc-vllm-qwen38-27b-lora-v0271" in source
    assert '"$cache:/root/.cache/vllm"' in source
    assert '"persistent_vllm_compile_cache":true' in source


def test_reasoning_checkpoint_selection_is_training_only_and_precedes_eval(tmp_path: Path) -> None:
    validation = ROOT / "eval_out/qwen35_9b_grpo_teacher_reasoning_distill_eval_v1_20260907"
    plan = json.loads((validation / "PLAN.json").read_text())
    challenges = json.loads((validation / "data/challenges.json").read_text())
    solutions_path = validation / "data/validation_solutions.json"
    solutions = json.loads(solutions_path.read_text())
    baseline = json.loads((validation / "data/empty_baseline.json").read_text())
    assert plan["checkpoints"] == [10, 64]
    assert plan["label_safety"]["public_evaluation_solutions_present_on_gh200"] is False
    assert set(challenges) == set(solutions)
    assert set(challenges) == set(baseline)
    assert all(len(baseline[task_id]) == len(task["test"]) for task_id, task in challenges.items())

    for name, update, exact in (("distill10-r0", 10, True), ("reasondistill-r0", 64, False)):
        arm = tmp_path / name
        (arm / "pilot").mkdir(parents=True)
        for marker in ("ALL_ARMS_FROZEN", "GENERATION_FROZEN", "ADAPTER_SHA256SUMS"):
            (arm / marker).write_text("frozen\n")
        (arm / "GLOBAL_STARTED_UNIX").write_text(str(time.time() - 10))
        (arm / "EXECUTION_SETTINGS.json").write_text(json.dumps({
            "checkpoint_update": update, "query_outputs_available_to_model": False
        }))
        submission = {}
        for task_id, targets in solutions.items():
            submission[task_id] = [
                {"attempt_1": target if exact else [], "attempt_2": []} for target in targets
            ]
        (arm / "pilot/submission.json").write_text(json.dumps(submission))
        (arm / "pilot/records.json").write_text(json.dumps({"records": list(challenges)}))
    output = tmp_path / "SELECTION.json"
    subprocess.run([
        "python3", str(validation / "score_and_select.py"), "--root", str(tmp_path),
        "--solutions", str(solutions_path), "--output", str(output),
    ], check=True)
    selected = json.loads(output.read_text())
    assert selected["selected_checkpoint_update"] == 10
    assert selected["selection_uses_public_training_only"] is True
    eval_runner = (ROOT / "eval_out/qwen35_9b_reasoning_distill_eval_stratified15_v1_20260907/run_one.sh").read_text()
    assert "SELECTION.json" in eval_runner
    assert "selected_checkpoint_update" in eval_runner
    collector = (ROOT / "scripts/collect_opencode_encoding_progress.py").read_text()
    assert "encodings = ['distill10', 'reasondistill']" in collector
    assert "'reasondistilleval', 'reasondistilleval15'" in collector


def test_concise_validation_bundle_contains_the_baseline_its_runner_requires() -> None:
    bundle = ROOT / "eval_out/qwen35_9b_concise_reasoning_distill_eval_v1_20260907"
    runner = (bundle / "run_one.sh").read_text()
    baseline = bundle / "data/empty_baseline.json"
    checksum = (bundle / "SHA256SUMS").read_text()
    challenges = json.loads((bundle / "data/challenges.json").read_text())
    payload = json.loads(baseline.read_text())
    assert 'cp "$bundle/data/empty_baseline.json"' in runner
    assert "data/empty_baseline.json" in checksum
    assert set(payload) == set(challenges)
    assert all(len(payload[task_id]) == len(task["test"]) for task_id, task in challenges.items())
