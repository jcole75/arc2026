"""Build the frozen generation commands for the public-evaluation comparison.

The comparison has two deliberately different policies:

* ``original`` is the established structured executable OpenCode policy.  Its
  per-stage and no-write-rescue limits are retained so a speed comparison does
  not silently turn into a different repair policy.
* ``rlm`` is the current RLM reference command used by the paired runner.

This module only builds argv.  It does not start a model, read a task answer,
score a prediction, or create a deadline.  The caller owns the server and
capture-proxy lifecycle.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path


_PUBLIC_SEED = 20260910
_ROOT_CONTEXT = 65536
_ROOT_OUTPUT = 32768
_CONCURRENCY = 15
_POLICIES = frozenset(("original", "rlm"))


def _require_int(plan: Mapping[str, object], key: str, expected: int) -> int:
    value = plan.get(key)
    # bool is an int subclass, but accepting it here would make a malformed
    # frozen plan look valid.
    if type(value) is not int or value != expected:
        raise ValueError(f"public comparison requires {key}={expected}")
    return value


def _require_nonempty_text(plan: Mapping[str, object], key: str) -> str:
    value = plan.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"public comparison requires a non-empty plan.{key}")
    return value


def _validate_plan(plan: Mapping[str, object]) -> None:
    if not isinstance(plan, Mapping):
        raise TypeError("plan must be a mapping")
    if plan.get("public_eval_comparison") is not True:
        raise ValueError("generation policy builder requires public_eval_comparison=true")
    _require_int(plan, "root_context_size", _ROOT_CONTEXT)
    _require_int(plan, "root_output_limit", _ROOT_OUTPUT)
    _require_int(plan, "concurrency", _CONCURRENCY)
    expected_seed = plan.get("frozen_public_seed", _PUBLIC_SEED)
    if type(expected_seed) is not int:
        raise ValueError("public comparison requires an integer frozen_public_seed")
    _require_int(plan, "seed", expected_seed)
    capture_port = plan.get("capture_port")
    if type(capture_port) is not int or not 1024 <= capture_port <= 65535:
        raise ValueError("public comparison requires a valid integer capture_port")
    for key in ("python", "opencode", "model_id"):
        _require_nonempty_text(plan, key)
    # The comparison is deliberately uncapped at the outer run level.  The
    # original arm still has its established per-stage/rescue limits below.
    for key in ("run_deadline", "root_task_deadline"):
        if plan.get(key) is not None:
            raise ValueError(f"public comparison requires plan.{key}=null")
    task_budget = plan.get("per_task_budget_seconds")
    if task_budget is not None and (
        type(task_budget) not in (int, float) or not 60 <= float(task_budget) <= 3600
    ):
        raise ValueError("public comparison per_task_budget_seconds must be between 60 and 3600")
    if plan.get("query_outputs_on_remote") not in (None, False):
        raise ValueError("public comparison must keep query outputs off the remote solver")
    if plan.get("shared_task_slots") is not None or plan.get("shared_capture_ports") is not None:
        raise ValueError("public comparison requires the isolated sequential pair, not shared slots")


def _policy(arm: Mapping[str, object]) -> str:
    if not isinstance(arm, Mapping):
        raise TypeError("arm must be a mapping")
    policy = arm.get("policy")
    if policy not in _POLICIES:
        raise ValueError("arm.policy must be 'original' or 'rlm'")
    if arm.get("vision") is not False:
        raise ValueError("public comparison arms must both be text-only (vision=false)")
    name = arm.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("public comparison arms require a non-empty name")
    return policy


def _common_argv(plan: Mapping[str, object], folder: Path, bundle: Path) -> list[str]:
    """Return settings shared by the two policy arms."""
    python = _require_nonempty_text(plan, "python")
    model_id = _require_nonempty_text(plan, "model_id")
    opencode = _require_nonempty_text(plan, "opencode")
    bwrap = plan.get("bwrap_bin", "/usr/bin/bwrap")
    if not isinstance(bwrap, str) or not bwrap.strip():
        raise ValueError("plan.bwrap_bin must be non-empty when supplied")
    board_encoding = plan.get("board_encoding", "digits")
    if board_encoding != "digits":
        raise ValueError("matched public comparison currently freezes the digits board encoding")
    context = str(_require_int(plan, "root_context_size", _ROOT_CONTEXT))
    output = str(_require_int(plan, "root_output_limit", _ROOT_OUTPUT))
    concurrency = str(_require_int(plan, "concurrency", _CONCURRENCY))
    capture_port = str(plan["capture_port"])
    return [
        python,
        "-u",
        str(bundle / "scripts/run_nvarc_opencode_fallback.py"),
        "--single-code-only",
        "--airv-mode",
        "single",
        "--prompt-only-test-inputs",
        "--board-encoding",
        "digits",
        "--context-size",
        context,
        "--output-limit",
        output,
        "--opencode-variant",
        "xhigh",
        "--detailed-training-feedback",
        "--concurrency",
        concurrency,
        "--deadline-seconds",
        "0",
        "--final-buffer-seconds",
        "0",
        "--challenges",
        str(bundle / "challenges.json"),
        "--nvarc-submission",
        str(bundle / "empty_baseline.json"),
        "--output",
        str(folder / "pilot/submission.json"),
        "--records-output",
        str(folder / "pilot/records.json"),
        "--scratch-root",
        str(folder / "pilot/scratch"),
        "--base-url",
        f"http://127.0.0.1:{capture_port}",
        "--model-id",
        model_id,
        "--opencode-bin",
        opencode,
        "--bwrap-bin",
        bwrap,
        "--opencode-sandbox",
        "--sandbox-network-mode",
        "isolated",
    ]


def _original_argv() -> list[str]:
    """The established structured code-only policy and its explicit caps."""
    return [
        "--progressive-repair-opencode-variant",
        "xhigh",
        "--stage-timeout",
        "1200",
        "--max-unmodified-solver-steps",
        "6",
        "--no-write-rescue-timeout",
        "600",
        "--no-write-rescue-variant",
        "xhigh",
        "--no-write-rescue-max-steps",
        "8",
        "--precommit-timeout",
        "1",
        "--recovery-timeout",
        "1",
        "--final-candidate-timeout",
        "1",
        "--reconcile-output-limit",
        "12288",
        "--reconcile-timeout",
        "900",
        "--precommit-reasoning-budget",
        "8192",
        "--precommit-output-limit",
        "1",
        "--direct-output-limit",
        "8192",
        "--direct-candidate-output-limit",
        "12288",
        "--final-candidate-reasoning-budget",
        "2048",
        "--structured-synthesis-prompt",
        "--code-only-phase2-prompt",
        "--job-order",
        "visible-sjf",
    ]


def _rlm_argv(plan: Mapping[str, object]) -> list[str]:
    """The current uncapped RLM reference policy used by the paired runner."""
    result = [
        "--disable-runtime-recovery",
        "--disable-direct-candidates",
        "--rlm-training-context",
        "--no-task-timeout",
        "--stop-on-training-pass",
    ]
    task_budget = plan.get("per_task_budget_seconds")
    if task_budget is not None:
        result.extend(["--task-budget-seconds", str(float(task_budget))])
    return result


def build_generation_command(
    plan: Mapping[str, object],
    arm: Mapping[str, object],
    folder: str | Path,
    bundle: str | Path,
) -> list[str]:
    """Build one frozen public-comparison solver argv.

    ``folder`` and ``bundle`` are intentionally treated as remote filesystem
    locations.  They are not required to exist while a local preparation
    script validates the command; the lifecycle owner creates them after its
    immutable bundle has been transferred and revalidated.
    """
    _validate_plan(plan)
    policy = _policy(arm)
    folder_path = Path(folder)
    bundle_path = Path(bundle)
    run = _common_argv(plan, folder_path, bundle_path)
    run.extend(_original_argv() if policy == "original" else _rlm_argv(plan))
    return run


__all__ = ["build_generation_command"]
