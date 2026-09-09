import hashlib
import json
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "eval_out/qwen35_9b_reasoning_distill_hard_mixed16_v1_20260907"


def test_mixed_panel_is_disjoint_and_label_safe() -> None:
    source = json.loads((ROOT / "data/arc-agi-2_evaluation_challenges.json").read_text())
    challenges = json.loads((BUNDLE / "data/challenges.json").read_text())
    solutions = json.loads((BUNDLE / "local_scoring/solutions.json").read_text())
    split = json.loads((BUNDLE / "data/split_manifest.json").read_text())
    eval_ids = set(split["public_evaluation_support_fold_ids"])

    assert len(challenges) == 16
    assert set(challenges) == set(solutions) == set(split["task_ids"])
    assert len(eval_ids) == len(split["public_training_ids"]) == 8
    assert not eval_ids & set(split["excluded_holdout30_ids"])
    assert not eval_ids & set(split["excluded_official_eval15_ids"])
    assert split["selection_uses_evaluation_query_answers"] is False
    assert split["original_evaluation_queries_present"] is False
    assert all(set(query) == {"input"} for task in challenges.values() for query in task["test"])

    for task_id in eval_ids:
        provenance = split["provenance"][task_id]
        fold = provenance["held_out_support_index"]
        original = source[task_id]
        assert challenges[task_id]["test"] == [{"input": original["train"][fold]["input"]}]
        assert solutions[task_id] == [original["train"][fold]["output"]]
        assert len(challenges[task_id]["train"]) == len(original["train"]) - 1
        assert all(query not in challenges[task_id]["test"] for query in original["test"])


def test_remote_checksum_manifest_excludes_host_solutions() -> None:
    checksum = (BUNDLE / "SHA256SUMS").read_text()
    assert "solutions" not in checksum
    assert "local_scoring" not in checksum
    for line in checksum.splitlines():
        expected, name = line.split("  ", 1)
        assert hashlib.sha256((BUNDLE / name).read_bytes()).hexdigest() == expected
    local_checksum = (BUNDLE / "LOCAL_SCORING_SHA256SUMS").read_text().strip()
    expected, name = local_checksum.split("  ", 1)
    assert hashlib.sha256((BUNDLE / name).read_bytes()).hexdigest() == expected


def test_plan_labels_result_as_development_stress_test() -> None:
    plan = json.loads((BUNDLE / "PLAN.json").read_text())
    assert plan["status"] == "queued_after_distilled_frontier"
    assert plan["composition"] == {"public_training": 8, "public_evaluation_support_folds": 8}
    assert plan["label_safety"]["evaluation_query_answers_used"] is False
    assert plan["label_safety"]["original_evaluation_queries_present"] is False
    assert "not official" in plan["interpretation"]


def test_remote_run_cannot_read_local_scoring_labels() -> None:
    run = (BUNDLE / "run_one.sh").read_text()
    run_all = (BUNDLE / "run_all.sh").read_text()
    unit = (BUNDLE / "arc-qwen35-9b-reasoning-distill-hard-mixed16-v1-20260907.service").read_text()
    assert "local_scoring" not in run
    assert "solutions.json" not in run
    assert "--prompt-only-test-inputs" in run
    assert "--opencode-sandbox" in run
    assert "--concurrency 32" in run
    assert '"$base/reasoning64_8k-r0"' in run_all
    assert '"$base/reasoning64_4k-r0"' in run_all
    assert '"$unit" 8192 16384 0' in run_all
    assert '"$unit" 4096 8192 0' in run_all
    assert "selected-public-training-winner" not in run
    assert 'selected_update=64' in run
    assert "qwen35-9b-reasoning-distill-eval-stratified15" in unit
    direct_train_unit = (ROOT / "eval_out/qwen38_27b_pseudocode_direct_self_distill_train_v1_20260907/arc-qwen38-27b-pseudocode-direct-self-distill-train-v1-20260907.service").read_text()
    assert "qwen35-9b-reasoning-distill-hard-mixed16" in direct_train_unit


def test_local_finalizer_requires_both_frozen_arms_and_scores_solves_per_hour(tmp_path: Path) -> None:
    plan = json.loads((BUNDLE / "PLAN.json").read_text())
    solutions = json.loads((BUNDLE / "local_scoring/solutions.json").read_text())
    (tmp_path / "ALL_ARMS_FROZEN").write_text("frozen\n")
    for arm_name in plan["arms"]:
        arm = tmp_path / arm_name
        (arm / "pilot").mkdir(parents=True)
        (arm / "GENERATION_FROZEN").write_text("frozen\n")
        (arm / "ALL_ARMS_FROZEN").write_text("frozen\n")
        (arm / "GLOBAL_STARTED_UNIX").write_text(str(time.time() - 10))
        (arm / "EXECUTION_SETTINGS.json").write_text(json.dumps({"query_outputs_available_to_model": False}))
        (arm / "ADAPTER_SHA256SUMS").write_text("fixture\n")
        submission = {task_id: [{"attempt_1": target, "attempt_2": []} for target in targets] for task_id, targets in solutions.items()}
        (arm / "pilot/submission.json").write_text(json.dumps(submission))
        (arm / "pilot/records.json").write_text(json.dumps({"records": list(solutions), "metadata": {"outer_airv_attempts": []}}))
    output = tmp_path / "RESULT.json"
    subprocess.run(["python3", str(BUNDLE / "finalize_local.py"), "--root", str(tmp_path), "--output", str(output)], check=True)
    result = json.loads(output.read_text())
    assert result["scored_host_side_after_all_arms_frozen"] is True
    assert result["evaluation_query_answers_used"] is False
    assert all(arm["official_equivalent_top2_points"] == 16 for arm in result["arms"])
    assert all(arm["solves_per_elapsed_hour"] > 0 for arm in result["arms"])
