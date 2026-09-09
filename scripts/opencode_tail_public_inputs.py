"""Prompt-only input validation for new tail bundles.

Extracted from the existing validator so old frozen controllers stay unchanged.
"""

import hashlib
import json


def validate_public_inputs(plan, bundle):  # noqa: PLR0912
    """Reject mismatched panels or seeded answers before any queue/GPU action."""
    if not (plan.get("public_eval_comparison") or plan.get("public_eval_single_arm")):
        return
    raw = (bundle / "challenges.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != plan.get("challenge_sha256"):
        raise ValueError("Public challenge hash differs from frozen plan")
    tasks = json.loads(raw)
    baseline = json.loads((bundle / "empty_baseline.json").read_text())
    if not isinstance(tasks, dict) or not tasks or not isinstance(baseline, dict):
        raise ValueError("Public challenges and baseline must be nonempty task mappings")
    if set(tasks) != set(baseline):
        raise ValueError("Public baseline task IDs differ from challenges")
    if plan.get("task_ids") is not None and set(plan["task_ids"]) != set(tasks):
        raise ValueError("Public task IDs differ from frozen plan")
    queries = 0
    for task_id, task in tasks.items():
        tests = task.get("test")
        if not isinstance(tests, list) or not tests:
            raise ValueError(f"Public task {task_id} has no test inputs")
        if any(not isinstance(test, dict) or set(test) != {"input"} for test in tests):
            raise ValueError(f"Public task {task_id} test must contain input only")
        guesses = baseline[task_id]
        if not isinstance(guesses, list) or len(guesses) != len(tests):
            raise ValueError(f"Public baseline query count differs for {task_id}")
        # Match empty_submission() in the generation harness: [[0]] is its
        # explicit undecoded placeholder, not a seeded candidate.
        if any(guess != {"attempt_1": [[0]], "attempt_2": [[0]]} for guess in guesses):
            raise ValueError(f"Public baseline contains nonempty or invalid attempts for {task_id}")
        queries += len(tests)
    if plan.get("task_count", len(tasks)) != len(tasks):
        raise ValueError("Public task count differs from frozen plan")
    if plan.get("query_count", queries) != queries:
        raise ValueError("Public query count differs from frozen plan")
    if any(arm.get("vision") is True for arm in plan.get("arms", [])):
        from validate_arc_image_admission import validate_image_admission

        validate_image_admission(tasks, cell_size=plan["vision_cell_size"], max_images=plan["max_images"])
