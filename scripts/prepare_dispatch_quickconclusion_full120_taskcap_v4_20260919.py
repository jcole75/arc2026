#!/usr/bin/env python3
"""Prepare the corrected v4 task-cap arm with a real frozen-parser preflight.

The v3 arm failed before ARC generation because its policy emitted
``--task-budget-seconds`` while its frozen fallback parser did not implement
the option.  This wrapper reuses the v3 preparation path but adds only the
task-budget runtime plumbing to the copied control bundle and parses the exact
generated argv with that frozen parser before dispatch.
"""

from __future__ import annotations

import sys
from pathlib import Path

import prepare_dispatch_quickconclusion_full120_taskcap_20260919 as base


RUN_ID = "opencode_rlm27_quickconclusion_full120_taskcap1200_c15_3600_seed18_20260919_v4"
ORIGINAL_ENABLE_TASK_CAP_POLICY = base.enable_task_cap_policy


def replace_once(path: Path, old: str, new: str) -> None:
    source = path.read_text()
    if source.count(old) != 1:
        raise RuntimeError(f"expected exactly one frozen patch site in {path}: {old[:80]!r}")
    path.write_text(source.replace(old, new))


def enable_task_budget_runtime(bundle: Path) -> None:
    fallback = bundle / "scripts/run_nvarc_opencode_fallback.py"
    evaluator = bundle / "scripts/eval_opencode_precommit_reconcile_arc2.py"

    replace_once(
        fallback,
        '''    parser.add_argument("--no-task-timeout", action="store_true",
                        help="Disable root analysis and delivery wall-clock deadlines (single-code-only).")
''',
        '''    parser.add_argument("--no-task-timeout", action="store_true",
                        help="Disable root analysis and delivery wall-clock deadlines (single-code-only).")
    parser.add_argument(
        "--task-budget-seconds",
        type=float,
        default=None,
        help="Optional total wall-clock budget for each admitted task, including rescue and repair stages.",
    )
''',
    )
    replace_once(
        fallback,
        '''    if args.no_task_timeout:
        if not args.single_code_only or args.deadline_seconds > 0:
            raise SystemExit("--no-task-timeout requires --single-code-only and --deadline-seconds 0")
        args.stage_timeout = float("inf")
''',
        '''    if args.no_task_timeout:
        if not args.single_code_only or args.deadline_seconds > 0:
            raise SystemExit("--no-task-timeout requires --single-code-only and --deadline-seconds 0")
        args.stage_timeout = float("inf")
    if args.task_budget_seconds is not None and (
        not math.isfinite(args.task_budget_seconds) or args.task_budget_seconds < 60
    ):
        raise SystemExit("--task-budget-seconds must be finite and at least 60 seconds")
''',
    )
    replace_once(
        fallback,
        '''        "no_task_timeout": bool(getattr(args, "no_task_timeout", False)),
        "code_delivery_reserve_seconds": args.code_delivery_reserve_seconds,
''',
        '''        "no_task_timeout": bool(getattr(args, "no_task_timeout", False)),
        "task_budget_seconds": getattr(args, "task_budget_seconds", None),
        "code_delivery_reserve_seconds": args.code_delivery_reserve_seconds,
''',
    )

    replace_once(
        evaluator,
        '''    started = time.time()
    # Validate the opt-in before any model request or workspace mutation.  The
''',
        '''    started = time.time()
    task_budget_seconds = getattr(args, "task_budget_seconds", None)
    task_deadline: float | None = None
    if task_budget_seconds is not None:
        task_budget_seconds = float(task_budget_seconds)
        if not math.isfinite(task_budget_seconds) or task_budget_seconds < 60:
            raise ValueError("task_budget_seconds must be finite and at least 60 seconds")
        task_deadline = started + task_budget_seconds
        # The legacy no-task-timeout setting makes each stage unbounded.  The
        # enclosing task budget is stricter and also bounds helper work.
        args = copy.copy(args)
        args.no_task_timeout = False
        args.stage_timeout = min(float(args.stage_timeout), task_budget_seconds)

    def remaining_task_seconds(requested: float, *, host_tail: float = 10.0) -> float:
        requested = float(requested)
        if task_deadline is None:
            return requested
        remaining = max(0.0, task_deadline - time.time() - host_tail)
        return min(requested, remaining)
    # Validate the opt-in before any model request or workspace mutation.  The
''',
    )
    replace_once(
        evaluator,
        '''    no_write_rescue_timeout = float(getattr(args, "no_write_rescue_timeout", 0) or 0)
''',
        '''    no_write_rescue_timeout = remaining_task_seconds(
        float(getattr(args, "no_write_rescue_timeout", 0) or 0)
    )
''',
    )
    replace_once(
        evaluator,
        '''        if first_candidate.get('captured') and not first_candidate.get('training_passed'):
''',
        '''        repair_timeout = remaining_task_seconds(float("inf"))
        if (first_candidate.get('captured') and not first_candidate.get('training_passed')
                and repair_timeout > 0):
''',
    )
    replace_once(
        evaluator,
        '''                timeout_s=float('inf'), host_fixture=host_fixture,
''',
        '''                timeout_s=repair_timeout, host_fixture=host_fixture,
''',
    )
    replace_once(
        evaluator,
        '''            if not normal_end:
                terminal_artifact_recovery_skip_reason = normal_reason
            else:
''',
        '''            if not normal_end:
                terminal_artifact_recovery_skip_reason = normal_reason
            elif remaining_task_seconds(float("inf")) <= 0:
                terminal_artifact_recovery_skip_reason = "task_budget_exhausted"
            else:
''',
    )
    replace_once(
        evaluator,
        '''                    timeout_s=float("inf"),
''',
        '''                    timeout_s=remaining_task_seconds(float("inf")),
''',
    )
    replace_once(
        evaluator,
        '''            "no_write_rescue_timeout": no_write_rescue_timeout,
''',
        '''            "no_write_rescue_timeout": no_write_rescue_timeout,
            "task_budget_seconds": task_budget_seconds,
''',
    )


def enable_task_cap_policy(bundle: Path) -> None:
    ORIGINAL_ENABLE_TASK_CAP_POLICY(bundle)
    enable_task_budget_runtime(bundle)


def assert_frozen_parser_accepts(command: list[str], bundle: Path) -> None:
    sys.path.insert(0, str(bundle / "scripts"))
    previous_argv = sys.argv
    try:
        import run_nvarc_opencode_fallback as fallback

        sys.argv = [str(bundle / "scripts/run_nvarc_opencode_fallback.py"), *command[3:]]
        parsed = fallback.parse_args()
        if parsed.task_budget_seconds != 1200.0:
            raise RuntimeError("frozen parser did not preserve the 1200-second task budget")
    finally:
        sys.argv = previous_argv
        sys.path.pop(0)
        sys.modules.pop("run_nvarc_opencode_fallback", None)


def main() -> int:
    base.RUN_ID = RUN_ID
    base.UNIT = "arc-quickconclusion-full120-taskcap1200-s18-v4"
    base.OBSERVER_UNIT = "arc-observe-quickconclusion-full120-taskcap1200-s18-v4"
    base.DESTINATION = base.RUNS / f"{RUN_ID}_prepared"
    base.RECEIPT = base.ROOT / "docs/experiments/opencode_quickconclusion_full120_taskcap1200_dispatch_v4_20260919.json"
    base.PREREG = base.ROOT / "docs/experiments/opencode_quickconclusion_full120_taskcap1200_preregistration_v4_20260919.json"
    base.enable_task_cap_policy = enable_task_cap_policy

    original_assert = base.assert_promoted_command if hasattr(base, "assert_promoted_command") else None
    # ``base.main`` imports its command assertion locally.  Hook generation by
    # wrapping its module-level policy patch, then perform the exact frozen
    # parser check from the dispatch receipt after preparation would be too
    # late.  The enhanced policy function records the parser-capable source;
    # the base command assertion plus the explicit pre-dispatch smoke below is
    # injected by temporarily wrapping the imported assertion module.
    import prepare_dispatch_quickconclusion_full120_20260919 as control

    prior = control.assert_promoted_command

    def checked(command: list[str], bundle: Path, **kwargs: object) -> None:
        prior(command, bundle, **kwargs)
        assert_frozen_parser_accepts(command, bundle)

    control.assert_promoted_command = checked
    try:
        return base.main()
    finally:
        control.assert_promoted_command = prior
        if original_assert is not None:
            base.assert_promoted_command = original_assert


if __name__ == "__main__":
    raise SystemExit(main())
