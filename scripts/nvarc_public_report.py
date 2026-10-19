"""Post-run public scoring and recovery checks; never read labels in hidden reruns."""
from __future__ import annotations

import json
from pathlib import Path


def score_public_submission(submission, challenges, solutions, task_ids, row_sources=None):
    rows = []
    unavailable = []
    for task_id in task_ids:
        expected_count = len(challenges[task_id]["test"])
        answers = solutions.get(task_id, [])
        predictions = submission.get(task_id, [])
        for index in range(expected_count):
            key = f"{task_id}_{index}"
            if index >= len(answers):
                unavailable.append(key)
                continue
            target = answers[index]
            row = predictions[index] if index < len(predictions) else {}
            rows.append({
                "task_id": task_id, "test_index": index,
                "source": (row_sources or {}).get(key, "unknown"),
                "top1_correct": row.get("attempt_1") == target,
                "top2_correct": target in [row.get("attempt_1"), row.get("attempt_2")],
            })
    total = len(rows)
    first = sum(row["top1_correct"] for row in rows)
    second = sum(row["top2_correct"] for row in rows)
    return {
        "scope": "public validation panel; not a competition leaderboard score",
        "task_count": len(task_ids), "panel_test_outputs": total + len(unavailable),
        "labeled_test_outputs": total, "unlabeled_rows": unavailable,
        "top1_correct": first, "top2_correct": second,
        "top1_rate": first / total if total else None,
        "top2_rate": second / total if total else None,
        "rows": rows,
    }


def check_public_recovery(submission, phase_receipt, merge_receipt, snapshot):
    plan = phase_receipt.get("public_validation", {})
    if not plan.get("enabled"):
        return {"status": "not_exercised", "passed": None}
    forced = set(plan["deferred_rows"])
    missing = {row for values in phase_receipt.get("after_primary", {}).get(
        "missing_rows_by_task", {}).values() for row in values}
    fill = next((p for p in phase_receipt.get("phases", []) if p["arm"] == "lr2e5"), {})
    sources = merge_receipt.get("row_sources", {})
    before = snapshot.get("rows", {})
    preserved = bool(before)
    for key, original in before.items():
        task_id, index = key.rsplit("_", 1)
        rows = submission.get(task_id, [])
        preserved &= int(index) < len(rows) and rows[int(index)] == original
    checks = {
        "deferred_rows_admitted": bool(forced) and forced <= missing,
        "lower_lr_ran": fill.get("status") == "workers_returned",
        "deferred_rows_targeted": forced <= set(fill.get("target_test_rows") or []),
        "deferred_rows_filled_by_lower_lr": all(sources.get(key) == "lr2e5" for key in forced),
        "primary_answers_preserved": preserved,
    }
    return {"status": "passed" if all(checks.values()) else "failed",
            "passed": all(checks.values()), "checks": checks,
            "deferred_rows": sorted(forced), "protected_primary_rows": len(before)}


def main(cfg=None):
    if cfg is None:
        import settings as cfg
    # This guard precedes even checking whether solution files exist.
    if cfg.is_rerun():
        print("Hidden competition rerun: public scoring and forced-recovery checks disabled.")
        return {"status": "hidden_skipped"}

    def read_optional(path):
        path = Path(path)
        return json.loads(path.read_text()) if path.is_file() else {}

    submission = read_optional(cfg.SUBMISSION_PATH)
    phases = read_optional("dual_lr_phase_receipt.json")
    merge = read_optional("dual_lr_merge_receipt.json")
    snapshot = read_optional("public_primary_answers_before_fill.json")
    check = check_public_recovery(submission, phases, merge, snapshot)
    Path("public_recovery_check.json").write_text(json.dumps(check, indent=2) + "\n")
    print("Public lower-LR recovery check:", json.dumps(check, sort_keys=True))

    solutions_path = Path(cfg.solutions_path())
    score = None
    if solutions_path.is_file() and submission:
        challenges = json.loads(Path(cfg.challenges_path()).read_text())
        solutions = json.loads(solutions_path.read_text())
        allowed = getattr(cfg, "EVAL_ONLY_KEYS", None)
        task_ids = sorted(challenges if allowed is None else set(allowed) & set(challenges))
        score = score_public_submission(submission, challenges, solutions, task_ids,
                                        merge.get("row_sources", {}))
        score["recovery_test"] = check
        runtime = read_optional("dual_lr_runtime_receipt.json")
        if runtime.get("finished_at") is not None and runtime.get("started_at") is not None:
            score["runner_seconds"] = runtime["finished_at"] - runtime["started_at"]
        Path("public_score_report.json").write_text(json.dumps(score, indent=2) + "\n")
        denominator = score["labeled_test_outputs"]
        print(f"PUBLIC VALIDATION: {len(task_ids)} tasks / {score['panel_test_outputs']} test outputs")
        if denominator:
            print(f"Top 1: {score['top1_correct']}/{denominator} ({100 * score['top1_rate']:.1f}%)")
            print(f"Top 2: {score['top2_correct']}/{denominator} ({100 * score['top2_rate']:.1f}%)")
        for row in score["rows"]:
            first = "PASS" if row["top1_correct"] else "FAIL"
            second = "PASS" if row["top2_correct"] else "FAIL"
            print(f"  {row['task_id']}[{row['test_index']}] {row['source']}: top1={first}, top2={second}")
        if score["unlabeled_rows"]:
            print("Rows without available answers:", score["unlabeled_rows"])
        print("Scores use exact test-output matches on the selected public panel, not the leaderboard.")
    else:
        print("Public score unavailable: solutions or submission file is absent.")
    if check["passed"] is False:
        raise RuntimeError("Public recovery probe failed; see public_recovery_check.json")
    return {"recovery": check, "score": score}


if __name__ == "__main__":
    main()
