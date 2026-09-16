#!/usr/bin/env python3
"""Read-only host observer for one direct public text-RLM run.

This adapter reuses the audited public RLM checkpoint scorer while accepting
the single-arm runner layout (``<archive>/text/pilot``).  It never starts a
service, changes a remote file, or sends host labels to the runner.  A frozen
preparation is reported as ``prepared`` until a matching dispatch receipt or
queue marker exists; a queued run remains queued when remote polling is
temporarily unavailable.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

RUN_ID = "opencode_rlm27_earlycode_recovery_halfbudget_random15_20260910"
RUN_KEY = "rlm27earlycoderecovery"
STAGE = "text"
DEFAULT_PREPARATION = Path(
    "/media/jcole75/8T/arc2026-runs/"
    f"{RUN_ID}_prepared/bundle"
)
DEFAULT_ARCHIVE = Path("/media/jcole75/8T/arc2026-runs") / RUN_ID
DEFAULT_CONTROL = ROOT / "eval_out" / RUN_ID
DEFAULT_REMOTE_HOST = "ubuntu@192.222.56.189"
DEFAULT_REMOTE_PORT = 22
DEFAULT_SSH_KEY = Path.home() / ".ssh" / "tpu_key"
DEFAULT_REMOTE_ROOT = f"/lambda/nfs/east-3/arc2026-drm/runs/{RUN_ID}"
DEFAULT_SOLUTIONS = ROOT / "data" / "arc-agi-2_evaluation_solutions.json"
EXPECTED_TASKS = 15
EXPECTED_QUERIES = 23
EXPECTED_SOLVER_CUTOFF_SECONDS = 990.0
EXPECTED_ACCEPTANCE_SECONDS = 1049.0468481779099
EXPECTED_RESERVE_SECONDS = 59.04684817790985
SCHEMA = "opencode-rlm-public-run-observer-v1"


def _load_public_observer():
    """Load the shared public checkpoint implementation in a private module."""
    path = SCRIPTS / "observe_opencode_rlm_pseudocode_crossmodel_public_random15.py"
    spec = importlib.util.spec_from_file_location("_direct_rlm_public_observer", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load public RLM observer: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_BASE = _load_public_observer()


def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, TypeError):
        return None


def _regular(path: Path, label: str) -> Path:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{label} must be a regular file: {path}")
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(_regular(path, "artifact").read_bytes()).hexdigest()


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(dict(value), indent=2, sort_keys=True, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent,
        prefix=f".{path.name}.", suffix=".tmp", delete=False,
    ) as handle:
        temporary = Path(handle.name)
        handle.write(payload)
        handle.flush()
    temporary.replace(path)


def _task_ids(plan: Mapping[str, Any], challenges: Mapping[str, Any]) -> list[str]:
    values = plan.get("task_ids") or list(challenges)
    result = [str(value) for value in values if str(value) in challenges]
    if len(result) != len(set(result)):
        raise ValueError("public plan contains duplicate task IDs")
    return result


def _unbounded_setting(value: Any) -> bool:
    """Recognize the plan's explicit unlimited rescue spelling."""
    if isinstance(value, str):
        return value.strip().lower() in {"inf", "infinity", "unlimited", "unbounded"}
    try:
        return float(value) == float("inf")
    except (TypeError, ValueError, OverflowError):
        return False


def _integer_setting(plan: Mapping[str, Any], key: str) -> int | None:
    value = plan.get(key)
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _plan_variant(plan: Mapping[str, Any]) -> dict[str, Any]:
    """Return display/provenance fields derived from the frozen plan.

    The dashboard serves more than one direct-RLM treatment through the same
    observer route.  Keep the legacy terminal-recovery wording byte-for-byte
    for that run, while making the six-step no-write treatment explicit from
    its own PLAN.json rather than assuming every direct run is recovery.
    """
    terminal_recovery = plan.get("terminal_artifact_recovery")
    max_unmodified_steps = _integer_setting(plan, "max_unmodified_solver_steps")
    rescue_max_steps = _integer_setting(plan, "no_write_rescue_max_steps")
    rescue_timeout = plan.get("no_write_rescue_timeout")
    # This is a treatment-level switch.  It applies only to the same-session
    # no-write rescue/code-delivery phase; it must not be inferred from the
    # inherited single-factor prompt flag (which is unrelated metadata).
    rescue_disable_thinking = plan.get("no_write_rescue_disable_thinking") is True
    is_no_write_resume = (
        terminal_recovery is False
        and (max_unmodified_steps == 6 or (
            plan.get("first_candidate_thinking_repair") is True
            and max_unmodified_steps is not None and max_unmodified_steps > 0))
        and rescue_max_steps == 0
        and _unbounded_setting(rescue_timeout)
    )
    if is_no_write_resume:
        declared_treatment = plan.get("no_write_rescue_treatment")
        treatment = dict(declared_treatment) if isinstance(declared_treatment, Mapping) else {}
        treatment.update({
            "terminal_artifact_recovery": False,
            "max_unmodified_solver_steps": max_unmodified_steps,
            "no_write_rescue_timeout": rescue_timeout,
            "no_write_rescue_max_steps": rescue_max_steps,
            "no_write_rescue_variant": plan.get("no_write_rescue_variant"),
        })
        initial_training_repair = plan.get("initial_candidate_training_repair")
        if isinstance(initial_training_repair, Mapping) and initial_training_repair.get("enabled") is True:
            treatment.update({
                "initial_candidate_training_repair": dict(initial_training_repair),
                "initial_root_thinking_retained": True,
                "helpers_unchanged": True,
            })
            label = "direct27B RLM · executable hypothesis first · initial training repair"
            prompt_delta = plan.get("solver_prompt_delta")
            if (isinstance(prompt_delta, Mapping)
                    and prompt_delta.get("factor") == "initial executable-first instruction"):
                treatment["solver_prompt_delta_factor"] = "initial executable-first instruction"
            return {
                "key": "initial_candidate_training_repair",
                "title": "PUBLIC EVALUATION · " + label + " · random15",
                "variant": label,
                "stage_label": label,
                "treatment": treatment,
                "provenance": (
                    "PUBLIC EVALUATION fixed random15 (15 tasks / 23 queries). "
                    "The initial executable-first solver stage retains ordinary "
                    "reasoning. A naturally returned nonstub candidate that fails "
                    "training-only verification resumes in the same native session "
                    "with ordinary xhigh repair; no per-task timeout or rescue step "
                    "cap is added. Query labels are unavailable to generation and "
                    "selection."
                ),
            }
        if plan.get("first_candidate_thinking_repair") is True:
            treatment.update({"first_candidate_thinking_repair": True,
                              "no_write_rescue_disable_thinking": True,
                              "initial_root_thinking_retained": True,
                              "helpers_unchanged": True})
            label = "direct27B RLM · first candidate delivery, then thinking repair"
            commit_only_note = ""
            if plan.get("no_write_rescue_commit_only") is True:
                label += " · commit-only rescue"
                treatment.update({
                    "no_write_rescue_commit_only": True,
                    "no_write_rescue_commit_only_scope": plan.get(
                        "no_write_rescue_commit_only_scope"
                    ),
                    "no_write_rescue_commit_only_prompt": plan.get(
                        "no_write_rescue_commit_only_prompt"
                    ),
                })
                commit_only_note = (
                    " Rescue delivery is commit-only: native read/write/edit are "
                    "allowed while bash and the custom REPL route remain denied; "
                    "the same session resumes ordinary xhigh repair afterward."
                )
            prompt_delta = plan.get("solver_prompt_delta")
            if (isinstance(prompt_delta, Mapping)
                    and prompt_delta.get("factor") == "initial executable-first instruction"):
                label += " · executable hypothesis first"
                treatment["solver_prompt_delta_factor"] = "initial executable-first instruction"
            if plan.get("language_model_only") is True:
                label += " · dedicated text-only server"
                treatment["language_model_only"] = True
            if plan.get("airv_mode") == "outer_airv":
                sample_cap = _integer_setting(plan, "outer_airv_max_samples_per_task")
                label += " · continuous AIRV, unverified tasks first"
                treatment["airv_mode"] = "outer_airv"
                treatment["outer_airv_max_samples_per_task"] = sample_cap
                if sample_cap:
                    label += f" · up to {sample_cap} samples/task"
            reasoning_effort = str(plan.get("reasoning_effort") or plan.get("opencode_variant") or "")
            if reasoning_effort == "medium":
                label += " · medium reasoning, full output allowance"
                treatment["reasoning_effort"] = reasoning_effort
            if max_unmodified_steps != 6:
                label += f" · provisional code after {max_unmodified_steps} unchanged steps"
            watchdog = _integer_setting(plan, "no_write_rescue_mutation_watchdog_steps") or 0
            watchdog_note = ""
            if watchdog > 0:
                label += f" · {watchdog}-step rescue watchdog"
                treatment["no_write_rescue_mutation_watchdog_steps"] = watchdog
                watchdog_note = f" Rescue has a {watchdog}-step phase limit; without a candidate it resumes ordinary reasoning in the same session without a new reasoning cap."
            preload = plan.get("visible_context_preload") or {}
            if isinstance(preload, Mapping) and preload.get("enabled") is True:
                label += " · visible training preload"
                treatment["visible_context_preload"] = dict(preload)
            if plan.get("candidate_salvage_shadow") is True:
                label += " · training-ranked candidate salvage"
                treatment["candidate_salvage_shadow"] = True
                treatment["strict_main_score_separate"] = True
            return {"key": "first_candidate_thinking_repair",
                    "title": "PUBLIC EVALUATION · " + label + " · random15",
                    "variant": label, "stage_label": label,
                    "treatment": treatment,
                    "provenance": f"PUBLIC EVALUATION fixed random15 (15 tasks / 23 queries). Initial reasoning retained; after {max_unmodified_steps} unchanged steps, nonthinking rescue stops at its first nonstub candidate. Training failure resumes the same session with ordinary reasoning. Global 990-second budget includes startup; no query labels guide the solver.{watchdog_note}{commit_only_note}"}
        if rescue_disable_thinking:
            # Keep the root-stage reasoning contract visible while making the
            # rescue-only transport setting explicit.  The plan declares that
            # the helper route is unchanged; this observer only reports it.
            treatment.update({
                "no_write_rescue_disable_thinking": True,
                "initial_root_thinking_retained": plan.get("root_thinking_preserved") is True,
                "helpers_unchanged": (
                    "helper route and initial solver stage unchanged"
                    in str(plan.get("no_write_rescue_disable_thinking_scope") or "")
                ),
            })
            return {
                "key": "six_step_no_write_resume_nonthinking_rescue",
                "title": (
                    "PUBLIC EVALUATION · direct27B RLM · reasoning first, "
                    "nonthinking rescue code delivery · random15"
                ),
                "variant": (
                    "direct27B RLM · reasoning first, nonthinking rescue "
                    "code delivery"
                ),
                "stage_label": (
                    "Qwen3.8-27B direct text RLM · reasoning first, "
                    "nonthinking rescue code delivery"
                ),
                "treatment": treatment,
                "provenance": (
                    "PUBLIC EVALUATION fixed random15 (15 tasks / 23 queries). "
                    "Direct Qwen3.8-27B text RLM with the existing six-step "
                    "no-write rescue. The initial six-step solver stage retains "
                    "ordinary root reasoning; after six OpenCode step_finish "
                    "turns with a byte-identical solver stub, the same native "
                    "session enters nonthinking rescue code delivery with "
                    "native enable_thinking=false, an unlimited per-task rescue "
                    "wall, and no rescue step cap. Helpers are unchanged: the "
                    "helper route and initial solver stage are unchanged. "
                    "Terminal-artifact recovery is "
                    "disabled. Scores are host-only and no query labels are sent "
                    "to the runner."
                ),
            }
        return {
            "key": "six_step_no_write_resume",
            "title": "PUBLIC EVALUATION · direct27B RLM · six-step no-write resume · random15",
            "variant": "direct27B RLM · six-step no-write resume",
            "stage_label": "Qwen3.8-27B direct text RLM · six-step no-write resume",
            "treatment": treatment,
            "provenance": (
                "PUBLIC EVALUATION fixed random15 (15 tasks / 23 queries). Direct "
                "Qwen3.8-27B text RLM using the existing six-completed-step "
                "no-write rescue: after six OpenCode step_finish turns with a "
                "byte-identical solver stub, the same native session resumes with "
                "an unlimited per-task rescue wall and no rescue step cap. "
                "Terminal-artifact recovery is disabled for this treatment. "
                "Scores are host-only and no query labels are sent to the runner."
            ),
        }
    if terminal_recovery is True:
        # Preserve the established wording for the existing seed run.
        return {
            "key": "terminal_artifact_recovery",
            "title": "PUBLIC EVALUATION · direct 27B text RLM · tool-first + recovery · random15",
            "variant": "direct text RLM · solver-tool-first + terminal-artifact-recovery",
            "stage_label": "Qwen3.8-27B direct text RLM",
            "treatment": {
                "terminal_artifact_recovery": True,
                "max_unmodified_solver_steps": max_unmodified_steps,
                "no_write_rescue_timeout": rescue_timeout,
                "no_write_rescue_max_steps": rescue_max_steps,
            },
            "provenance": (
                "PUBLIC EVALUATION fixed random15 (15 tasks / 23 queries). Direct "
                "Qwen3.8-27B text RLM with solver-tool-first and "
                "terminal-artifact-recovery. Host-only official-equivalent scores "
                "use immutable full-panel checkpoints; no query labels are sent to "
                "the runner."
            ),
        }
    return {
        "key": "direct_rlm",
        "title": "PUBLIC EVALUATION · direct 27B text RLM · random15",
        "variant": "direct text RLM",
        "stage_label": "Qwen3.8-27B direct text RLM",
        "treatment": {
            "terminal_artifact_recovery": terminal_recovery,
            "max_unmodified_solver_steps": max_unmodified_steps,
            "no_write_rescue_timeout": rescue_timeout,
            "no_write_rescue_max_steps": rescue_max_steps,
        },
        "provenance": (
            "PUBLIC EVALUATION fixed random15 (15 tasks / 23 queries). Direct "
            "Qwen3.8-27B text RLM. Host-only official-equivalent scores use "
            "immutable full-panel checkpoints; no query labels are sent to the "
            "runner."
        ),
    }


def validate_public_binding(
    plan_path: Path = DEFAULT_PREPARATION / "PLAN.json",
    challenges_path: Path = DEFAULT_PREPARATION / "challenges.json",
    *,
    run_id: str = RUN_ID,
) -> tuple[dict[str, Any], dict[str, Any], list[str], dict[str, Any]]:
    """Validate the frozen single text-RLM panel and label-safety contract."""
    plan = _read(_regular(Path(plan_path), "direct RLM plan"))
    if not isinstance(plan, dict) or plan.get("run_id") != run_id:
        raise ValueError("direct RLM plan run_id does not match the requested run")
    challenges = _read(_regular(Path(challenges_path), "frozen public challenge panel"))
    if not isinstance(challenges, dict) or not challenges:
        raise ValueError("frozen public challenge panel is empty or invalid")
    actual_sha = _sha256(Path(challenges_path))
    if str(plan.get("challenge_sha256") or "") != actual_sha:
        raise ValueError("direct RLM challenge hash differs from the plan")
    task_ids = _task_ids(plan, challenges)
    task_count = int(plan.get("task_count") or len(task_ids))
    if task_count != len(task_ids) or task_count != EXPECTED_TASKS:
        raise ValueError("direct RLM task denominator is not the frozen random15 panel")
    query_count = sum(len((challenges[task].get("test") or [])) for task in task_ids)
    if int(plan.get("query_count") or query_count) != query_count or query_count != EXPECTED_QUERIES:
        raise ValueError("direct RLM query denominator does not match the frozen panel")
    arms = plan.get("arms")
    if not isinstance(arms, list) or len(arms) != 1 or not isinstance(arms[0], Mapping):
        raise ValueError("direct RLM plan must contain one arm")
    arm = arms[0]
    if arm.get("name") != STAGE or arm.get("policy") != "rlm" or arm.get("vision") is not False:
        raise ValueError("direct RLM plan is not the frozen text arm")
    if plan.get("teacher_stage") is not False:
        raise ValueError("direct RLM plan unexpectedly enables a teacher stage")
    for key in ("query_labels_deployed", "query_outputs_available", "query_solution_file_read"):
        if plan.get(key) is True:
            raise ValueError(f"label-safety contract is violated by {key}")
    for key, expected in (
        ("external_budget_seconds", EXPECTED_SOLVER_CUTOFF_SECONDS),
        ("solver_startup_inclusive_cutoff_seconds", EXPECTED_SOLVER_CUTOFF_SECONDS),
        ("startup_inclusive_budget_seconds", EXPECTED_ACCEPTANCE_SECONDS),
        ("shutdown_records_reserve_seconds", EXPECTED_RESERVE_SECONDS),
    ):
        actual = float(plan.get(key))
        if abs(actual - expected) > 1e-6:
            raise ValueError(f"direct RLM budget differs for {key}: {actual!r}")
    binding = {
        "challenge_sha256": actual_sha,
        "task_count": task_count,
        "query_count": query_count,
        "task_ids": task_ids,
    }
    return plan, challenges, task_ids, binding


def _stage_output(stage_root: Path) -> Path:
    pilot = stage_root / "pilot"
    if pilot.is_dir() and any((pilot / name).is_file() for name in ("records.json", "submission.json")):
        return pilot
    nested = stage_root / "output"
    if nested.is_dir() and any((nested / name).is_file() for name in ("records.json", "submission.json")):
        return nested
    return stage_root


def _marker_timestamp(path: Path) -> float | None:
    """Read an explicit lifecycle marker without using filesystem mtime."""
    try:
        raw = path.read_text(encoding="utf-8").strip()
        value: Any = raw
        if raw.startswith("{"):
            value = json.loads(raw)
        if isinstance(value, Mapping):
            value = (
                value.get("ready_unix") or value.get("started_unix")
                or value.get("generation_started_unix") or value.get("observed_unix")
            )
        parsed = float(value)
        return parsed if parsed > 0 else None
    except (OSError, UnicodeDecodeError, ValueError, TypeError, json.JSONDecodeError):
        return None


def _command_argv(stage_root: Path) -> list[str]:
    for name in ("command.json", "COMMAND.json", "STAGE_COMMAND.json"):
        value = _read(stage_root / name)
        if isinstance(value, list):
            return [str(item) for item in value]
        if isinstance(value, Mapping):
            argv = value.get("argv") or value.get("command")
            if isinstance(argv, list):
                return [str(item) for item in argv]
    return []


def _admission_evidence(
    *, archive_root: Path, stage_root: Path, expected_tasks: int, expected_queries: int,
    observed_unix: float,
) -> dict[str, Any]:
    """Return lifecycle/admission facts from explicit runner artifacts.

    READY, the frozen source command, and the pilot records metadata establish
    that the task queue was admitted.  They do not use scores or missing rows
    to invent progress; absent per-task records remain unobserved.
    """
    records_path = _stage_output(stage_root) / "records.json"
    if not records_path.is_file():
        records_path = stage_root / "records.json"
    payload = _read(records_path)
    payload = payload if isinstance(payload, Mapping) else {}
    metadata = payload.get("metadata") if isinstance(payload.get("metadata"), Mapping) else {}
    argv = _command_argv(stage_root)
    planned_tasks = metadata.get("planned_task_count") or metadata.get("task_count")
    planned_queries = metadata.get("planned_query_count") or metadata.get("query_count")
    concurrency = metadata.get("concurrency")
    try:
        planned_tasks = int(planned_tasks) if planned_tasks is not None else None
    except (TypeError, ValueError):
        planned_tasks = None
    try:
        planned_queries = int(planned_queries) if planned_queries is not None else None
    except (TypeError, ValueError):
        planned_queries = None
    try:
        concurrency = int(concurrency) if concurrency is not None else None
    except (TypeError, ValueError):
        concurrency = None
    if "--concurrency" in argv:
        try:
            command_concurrency = int(argv[argv.index("--concurrency") + 1])
            concurrency = concurrency or command_concurrency
        except (ValueError, IndexError):
            pass
    started_unix = next(
        (value for value in (
            _marker_timestamp(archive_root / "STARTED"),
            _marker_timestamp(stage_root / "STARTED"),
            _marker_timestamp(stage_root / "GLOBAL_STARTED_UNIX"),
            metadata.get("started_unix"),
        ) if value is not None),
        None,
    )
    ready_path = next(
        (path for path in (
            stage_root / "READY", stage_root / "SERVER_READY",
            stage_root / "READY.json", stage_root / "SERVER_READY.json",
        ) if path.is_file()),
        None,
    )
    startup = _read(stage_root / "STARTUP_STATUS.json")
    startup_ready = isinstance(startup, Mapping) and str(startup.get("status") or "").lower() in {
        "ready", "running", "admitted",
    }
    ready_unix = _marker_timestamp(ready_path) if ready_path is not None else None
    if ready_unix is None and startup_ready:
        ready_unix = metadata.get("last_checkpoint_unix") or metadata.get("started_unix")
    generation_path = next(
        (path for path in (
            stage_root / "GENERATION_TERMINAL", stage_root / "GENERATION_COMPLETE",
            stage_root / "GENERATION_FROZEN", stage_root / "GENERATION_EXIT_CODE",
            stage_root / "GENERATION_STARTED",
        ) if path.is_file()),
        None,
    )
    generation_state = None
    if generation_path is not None:
        generation_state = (
            "terminal" if generation_path.name in {
                "GENERATION_TERMINAL", "GENERATION_COMPLETE", "GENERATION_FROZEN",
                "GENERATION_EXIT_CODE",
            } else "started"
        )
    metadata_bound = bool(
        planned_tasks == expected_tasks and planned_queries == expected_queries
        and (concurrency or 0) > 0
    )
    command_bound = bool(argv and "--records-output" in argv and "--output" in argv)
    started = started_unix is not None or (archive_root / "STARTED").is_file()
    admitted = bool(started and (ready_path is not None or startup_ready) and metadata_bound and command_bound)
    elapsed = None
    end_unix = next(
        (value for value in (
            _marker_timestamp(archive_root / "TERMINAL"),
            _marker_timestamp(archive_root / "COMPLETED"),
        ) if value is not None),
        observed_unix,
    )
    if started_unix is not None and float(end_unix) >= float(started_unix):
        elapsed = float(end_unix) - float(started_unix)
    evidence = []
    if started:
        evidence.append("STARTED")
    if ready_path is not None or startup_ready:
        evidence.append("READY")
    if command_bound:
        evidence.append("text/command.json")
    if metadata_bound:
        evidence.append("text/pilot/records.json metadata")
    if generation_path is not None:
        evidence.append(generation_path.name)
    return {
        "state": "admitted" if admitted else "starting" if started else "queued",
        "admitted": admitted,
        "admitted_task_count": planned_tasks if admitted else 0,
        "evidence": evidence,
        "started_unix": started_unix,
        "ready_unix": ready_unix,
        "generation_marker": generation_path.name if generation_path is not None else None,
        "generation_state": generation_state,
        "elapsed_seconds": elapsed,
        "planned_task_count": planned_tasks,
        "planned_query_count": planned_queries,
        "concurrency": concurrency,
        "command_present": bool(argv),
        "records_metadata_present": bool(metadata),
        "status_basis": "explicit STARTED/READY plus frozen command and pilot records metadata; no score inference",
    }


def _apply_admission_projection(
    result: dict[str, Any], *, archive_root: Path, observed_unix: float,
    expected_tasks: int, expected_queries: int,
) -> dict[str, Any]:
    """Project explicit admitted lifecycle state onto an otherwise empty arm."""
    stage = next(
        (item for item in result.get("stages") or []
         if isinstance(item, dict) and item.get("name") == STAGE),
        None,
    )
    if not isinstance(stage, dict):
        return result
    admission = _admission_evidence(
        archive_root=archive_root, stage_root=archive_root / STAGE,
        expected_tasks=expected_tasks, expected_queries=expected_queries,
        observed_unix=observed_unix,
    )
    result["admission"] = admission
    result["admitted_tasks"] = admission["admitted_task_count"]
    stage["admission"] = admission
    stage["admitted_tasks"] = admission["admitted_task_count"]
    if admission["admitted"] and result.get("status") in {"queued", "running"}:
        result["status"] = "running"
        result["state"] = {"name": "running", "active": True, "final": False}
        if stage.get("status") in {"queued", "unknown"}:
            stage["status"] = "running"
        for row in stage.get("rows") or []:
            if not isinstance(row, dict) or row.get("status") != "queued":
                continue
            row["status"] = "running"
            row["status_basis"] = "admitted task queue; no per-task result observed"
            row["admission_state"] = "admitted"
        for row in result.get("rows") or []:
            if not isinstance(row, dict) or row.get("status") != "queued":
                continue
            row["status"] = "running"
            row["status_basis"] = "admitted task queue; no per-task result observed"
            row["admission_state"] = "admitted"
    elif (
        admission["admitted"]
        and result.get("status") == "terminal_incomplete"
        and admission.get("generation_state") == "terminal"
    ):
        stage["status"] = "unfinished"
        for row in stage.get("rows") or []:
            if not isinstance(row, dict) or row.get("status") != "queued":
                continue
            row["status"] = "unfinished"
            row["status_basis"] = "terminal generation marker; no per-task result observed"
        for row in result.get("rows") or []:
            if not isinstance(row, dict) or row.get("status") != "queued":
                continue
            row["status"] = "unfinished"
            row["status_basis"] = "terminal generation marker; no per-task result observed"
    result["status_basis"] = admission["status_basis"]
    return result


def _dispatch_receipt(control: Path, plan_path: Path, run_id: str) -> tuple[dict[str, Any], bool, bool, str]:
    try:
        plan_sha = _sha256(plan_path)
    except ValueError:
        plan_sha = ""
    first: tuple[dict[str, Any], bool, bool, str] = ({}, False, False, "No matching dispatch receipt exists.")
    for name in ("DISPATCH_RECEIPT.json", "QUEUE_RECEIPT.json", "REMOTE_DISPATCH.json"):
        value = _read(control / name)
        if not isinstance(value, dict):
            continue
        if not first[2]:
            first = (value, False, True, "Dispatch receipt is present but does not bind the frozen run.")
        receipt_run = value.get("run_id") or value.get("run")
        receipt_plan = value.get("plan_sha256") or value.get("plan_hash")
        status = str(value.get("status") or value.get("state") or "").lower()
        valid = bool(
            receipt_run == run_id
            and (not receipt_plan or receipt_plan == plan_sha)
            and status in {"queued", "running", "starting", "admitting", "complete", "completed"}
        )
        if valid:
            return value, True, True, "Matching dispatch receipt verified."
    return first


def _queue_state(archive: Path, control: Path, receipt: Mapping[str, Any] | None) -> str:
    if (archive / "STARTED").is_file() or (archive / STAGE / "STARTED").is_file():
        return "running"
    if (archive / "QUEUED").is_file():
        return "queued"
    status = str((receipt or {}).get("status") or (receipt or {}).get("state") or "").lower()
    if status in {"running", "starting", "admitting"}:
        return "running"
    if status in {"queued", "paused", "waiting", "waiting_for_predecessor"}:
        return "queued"
    return "prepared"


def _budget_receipt(archive: Path) -> dict[str, Any]:
    for name in ("BUDGET_RESULT.json", "EXTERNAL_BUDGET_STATUS.json"):
        value = _read(archive / name)
        if isinstance(value, dict):
            return value
    return {}


def _budget_class(archive: Path) -> tuple[str, str | None]:
    budget = _budget_receipt(archive)
    status = str(budget.get("status") or budget.get("outcome") or "").lower()
    if status.startswith("attention_"):
        return "attention", str(budget.get("reason") or status)
    if status == "budget_censored":
        return "budget_censored", str(budget.get("reason") or "external budget cutoff")
    if status in {"infrastructure_failure", "attention_owned_generation_identity_changed", "attention_pre_stop_snapshot_failed"}:
        return "failed", str(budget.get("reason") or status)
    if (archive / "FAILED").is_file() or status in {"failed", "failure", "error"}:
        return "failed", str(budget.get("reason") or "remote controller failure")
    if status in {"natural_complete", "complete", "completed", "success", "succeeded"}:
        return "natural_complete", None
    return "unknown", None


_INFRASTRUCTURE_RECORD_MARKERS = (
    "rlm_state_prompt",
    "fallback worker failed:",
    "importerror:",
)


def _invalid_record_failure(result: Mapping[str, Any]) -> str | None:
    """Detect a panel-wide runner/import failure hidden by normal completion.

    The frozen controller can exit successfully after every fallback worker
    writes an error record.  Those records still produce a syntactically
    scoreable submission, so the shared checkpoint scorer may report a final
    zero.  Treat the run as infrastructure-invalid only when every observed
    per-task record carries one of the known runner/import failure markers.
    Partial task failures remain visible as ordinary row errors.
    """
    raw_rows = result.get("rows")
    rows: list[Mapping[str, Any]] = [
        row for row in raw_rows if isinstance(row, Mapping)
    ] if isinstance(raw_rows, list) else []
    if not rows:
        for stage in result.get("stages") or []:
            if not isinstance(stage, Mapping):
                continue
            stage_rows = stage.get("rows")
            if isinstance(stage_rows, list):
                rows.extend(row for row in stage_rows if isinstance(row, Mapping))
    if not rows:
        return None

    errors: list[str] = []
    for row in rows:
        value = row.get("error") or row.get("failure") or row.get("exception")
        if value:
            errors.append(str(value))
    if len(errors) != len(rows) or not errors:
        return None
    marked = [
        error for error in errors
        if any(marker in error.lower() for marker in _INFRASTRUCTURE_RECORD_MARKERS)
    ]
    if len(marked) != len(errors) or len(marked) < EXPECTED_TASKS:
        return None
    first = " ".join(marked[0].split())
    if len(first) > 320:
        first = first[:317] + "..."
    return (
        f"Invalid experiment: all {len(marked)} observed task records report "
        f"runner infrastructure failure ({first}); no model score is valid."
    )


def _direct_base_context(run_id: str, plan_path: Path, challenges_path: Path, solutions_path: Path):
    """Patch only the shared observer's run/layout globals for one call."""
    plan, challenges, task_ids, binding = validate_public_binding(plan_path, challenges_path, run_id=run_id)
    original = {
        "STAGES": _BASE.STAGES,
        "CODER_STAGES": _BASE.CODER_STAGES,
        "RUN_ID": _BASE.RUN_ID,
        "DEFAULT_SOLUTIONS": _BASE.DEFAULT_SOLUTIONS,
        "_stage_output": _BASE._stage_output,
        "validate_public_binding": _BASE.validate_public_binding,
        "_root_result_status": _BASE._root_result_status,
        "_stage_terminal_success": _BASE._stage_terminal_success,
    }
    _BASE.STAGES = (STAGE,)
    _BASE.CODER_STAGES = (STAGE,)
    _BASE.RUN_ID = run_id
    _BASE.DEFAULT_SOLUTIONS = Path(solutions_path)
    _BASE._stage_output = _stage_output
    _BASE.validate_public_binding = lambda *args, **kwargs: (plan, challenges, task_ids, binding)

    original_root_result = original["_root_result_status"]
    def root_result(archive: Path) -> str:
        budget_status = str(_budget_receipt(Path(archive)).get("status") or "").lower()
        if budget_status in {"natural_complete", "complete", "completed", "success", "succeeded"}:
            return "complete"
        if budget_status in {"infrastructure_failure", "failed", "failure", "error"}:
            return "failed"
        return original_root_result(archive)
    _BASE._root_result_status = root_result

    original_stage_success = original["_stage_terminal_success"]
    def stage_success(stage_root: Path, *, terminal: bool) -> bool:
        if original_stage_success(stage_root, terminal=terminal):
            return True
        stage_root = Path(stage_root)
        return bool(
            terminal
            and (stage_root / "COMPLETED").is_file()
            and not (stage_root / "FAILED").is_file()
            and (stage_root / "CLOCK.json").is_file()
        )
    _BASE._stage_terminal_success = stage_success
    return original, plan, challenges, task_ids, binding


def _restore_base_context(original: Mapping[str, Any]) -> None:
    for key, value in original.items():
        setattr(_BASE, key, value)


def _base_snapshot(
    *, run_id: str, plan_path: Path, challenges_path: Path,
    archive_root: Path, solutions_path: Path, observed_unix: float,
) -> dict[str, Any]:
    original, plan, challenges, task_ids, binding = _direct_base_context(
        run_id, plan_path, challenges_path, solutions_path,
    )
    try:
        archive_root.mkdir(parents=True, exist_ok=True)
        stage_root = archive_root / STAGE
        if stage_root.exists():
            _BASE._score_stage(
                STAGE, stage_root, archive=archive_root, task_ids=task_ids,
                challenges=challenges,
                solutions=_read(_regular(solutions_path, "host public solutions")) or {},
                run_started_unix=_BASE._started_unix(archive_root),
                observed_unix=observed_unix, run_id=run_id,
            )
        result = _BASE.project_snapshot(
            plan_path=plan_path, archive_root=archive_root,
            challenges_path=challenges_path, solutions_path=solutions_path,
            run_id=run_id, observed_unix=observed_unix,
        )
        result = _apply_admission_projection(
            result, archive_root=archive_root, observed_unix=observed_unix,
            expected_tasks=binding["task_count"], expected_queries=binding["query_count"],
        )
    finally:
        _restore_base_context(original)
    return result


def _prepared_snapshot(
    *, plan: Mapping[str, Any], challenges: Mapping[str, Any], task_ids: list[str],
    binding: Mapping[str, Any], run_id: str, status: str,
    plan_path: Path, archive_root: Path, receipt: Mapping[str, Any] | None,
    receipt_present: bool, receipt_valid: bool, receipt_reason: str,
) -> dict[str, Any]:
    variant = _plan_variant(plan)
    rows = [{
        "task_id": task_id, "status": status,
        "query_count": len((challenges.get(task_id) or {}).get("test") or []),
        "completed_queries": 0, "score_status": "unavailable",
        "official_equivalent_top1_points": None,
        "official_equivalent_top2_points": None,
        "tokens": {"prompt": 0, "completion": 0, "total": 0},
        "tokens_available": False, "token_usage_incomplete": True,
    } for task_id in task_ids]
    stage = {
        "name": STAGE, "label": variant["stage_label"],
        "status": status, "complete": 0, "completed_tasks": 0,
        "observed_records_tasks": 0, "task_count": len(task_ids),
        "scoreable_tasks": 0, "official_equivalent_top1_points": None,
        "official_equivalent_top2_points": None, "official_top1_points": None,
        "official_top2_points": None, "score_status": "unavailable",
        "tokens": {"prompt": 0, "completion": 0, "total": 0,
                   "available": False, "incomplete": True},
        "tokens_per_observed_task": None, "rows": rows,
        "checkpoint": {"curve": [], "latest": None},
    }
    return {
        "schema_version": SCHEMA, "generated_utc": datetime.now(timezone.utc).isoformat(),
        "run": RUN_KEY, "run_id": run_id,
        "title": variant["title"], "variant": variant["variant"],
        "variant_key": variant["key"], "treatment": variant["treatment"],
        "scope": "PUBLIC EVALUATION", "training_only": False,
        "status": status,
        "state": {"name": status, "active": status in {"queued", "running"},
                  "final": status in {"complete", "budget_censored", "failed"}},
        "current_stage": STAGE if status in {"queued", "running"} else None,
        "current_stage_progress": stage, "expected_tasks": len(task_ids),
        "expected_queries": binding["query_count"], "completed_tasks": 0,
        "completed_queries": 0, "observed_records_tasks": 0,
        "stages": [stage], "arms": [stage],
        "rows": [{**row, "stage": STAGE, "stage_label": stage["label"],
                  "score_source": "host_public_solutions"} for row in rows],
        "official_top1_points": None, "official_top2_points": None,
        "completed_official_top1_points": None, "completed_official_top2_points": None,
        "score_status": "unavailable", "final_score_allowed": False,
        "model": plan.get("model", "Qwen3.8-27B NVFP4"),
        "model_id": plan.get("model_id", "qwen38-nvfp4"),
        "concurrency": int(plan.get("concurrency") or 15),
        "dispatch_receipt_present": receipt_present,
        "dispatch_receipt_valid": receipt_valid,
        "dispatch_receipt_reason": receipt_reason,
        "queue_status": dict(receipt) if receipt_valid else None,
        "prepared": status == "prepared", "plan_valid": True,
        "plan_sha256": _sha256(plan_path),
        "source": {
            "kind": "arc2_public_evaluation", "panel": plan.get("panel", "random15"),
            "variant": variant["variant"], "variant_key": variant["key"],
            "task_count": len(task_ids), "query_count": binding["query_count"],
            "task_ids": task_ids, "challenge_sha256": binding["challenge_sha256"],
            "query_labels_used_only_host_side": True, "query_outputs_on_remote": False,
            "solutions_in_generation_bundle": False, "archive_root": str(archive_root),
            "remote_run_root": plan.get("remote_output"), "plan_path": str(plan_path),
        },
        "provenance": variant["provenance"],
        "query_labels_deployed": False, "query_outputs_available": False,
        "leaderboard_eligible": False, "promotion_status": "not_promoted",
        "root_markers": {"started": (archive_root / "STARTED").is_file(),
                         "completed": (archive_root / "COMPLETED").is_file(),
                         "failed": (archive_root / "FAILED").is_file(),
                         "terminal": (archive_root / "TERMINAL").is_file()},
        "budget": {
            "solver_cutoff_seconds": EXPECTED_SOLVER_CUTOFF_SECONDS,
            "startup_inclusive_acceptance_seconds": EXPECTED_ACCEPTANCE_SECONDS,
            "shutdown_records_reserve_seconds": EXPECTED_RESERVE_SECONDS,
            "status": "waiting_for_dispatch" if status in {"prepared", "queued"} else "unknown",
        },
        "outcome_class": "prepared" if status == "prepared" else "queued",
        "checkpoint_summaries": {STAGE: stage["checkpoint"]},
    }


def _normalize(
    result: dict[str, Any], *, plan: Mapping[str, Any], run_id: str,
    plan_path: Path, archive_root: Path, receipt: Mapping[str, Any] | None,
    receipt_present: bool, receipt_valid: bool, receipt_reason: str,
) -> dict[str, Any]:
    variant = _plan_variant(plan)
    invalid_reason = _invalid_record_failure(result)
    budget_class, budget_reason = _budget_class(archive_root)
    if invalid_reason:
        # A controller-level natural completion does not make a panel-wide
        # worker/import failure a valid model run.
        budget_class = "failed"
        budget_reason = invalid_reason
    status = str(result.get("status") or "queued").lower()
    if budget_class == "budget_censored":
        status = "budget_censored"
    elif budget_class == "failed":
        status = "failed"
    elif status == "terminal_incomplete" and budget_class == "unknown":
        status = "terminal_incomplete"
    result.update({
        "schema_version": SCHEMA, "run": RUN_KEY, "run_id": run_id,
        "title": variant["title"], "variant": variant["variant"],
        "variant_key": variant["key"], "treatment": variant["treatment"],
        "scope": "PUBLIC EVALUATION", "training_only": False, "status": status,
        "state": {"name": status, "active": status in {"queued", "running"},
                  "final": status in {"complete", "budget_censored", "terminal_incomplete", "failed"}},
        "prepared": False, "plan_valid": True, "plan_sha256": _sha256(plan_path),
        "dispatch_receipt_present": receipt_present,
        "dispatch_receipt_valid": receipt_valid,
        "dispatch_receipt_reason": receipt_reason,
        "queue_status": dict(receipt) if receipt_valid else None,
        "model": plan.get("model", "Qwen3.8-27B NVFP4"),
        "model_id": plan.get("model_id", "qwen38-nvfp4"),
        "archive_root": str(archive_root),
        "budget": {
            "solver_cutoff_seconds": EXPECTED_SOLVER_CUTOFF_SECONDS,
            "startup_inclusive_acceptance_seconds": EXPECTED_ACCEPTANCE_SECONDS,
            "shutdown_records_reserve_seconds": EXPECTED_RESERVE_SECONDS,
            "status": budget_class,
            "reason": budget_reason,
        },
        "outcome_class": (
            "infrastructure_failure" if invalid_reason
            else budget_class if budget_class != "unknown" else status
        ),
        "provenance": (
            variant["provenance"]
            + " Host-only official-equivalent scores use immutable full-panel checkpoints; "
            "budget-censored tasks are not treated as solver failures."
            + (" This experiment is invalid because every observed task record reports a "
               "runner/import infrastructure failure; its arithmetic is retained for audit "
               "only and no model score is valid." if invalid_reason else "")
        ),
    })
    source = dict(result.get("source") or {})
    source.update({
        "kind": "arc2_public_evaluation", "panel": plan.get("panel", "random15"),
        "variant": variant["variant"], "variant_key": variant["key"],
        "treatment": variant["treatment"],
        "task_count": result.get("expected_tasks", EXPECTED_TASKS),
        "query_count": result.get("expected_queries", EXPECTED_QUERIES),
        "challenge_sha256": plan.get("challenge_sha256"),
        "query_labels_used_only_host_side": True, "query_outputs_on_remote": False,
        "solutions_in_generation_bundle": False, "archive_root": str(archive_root),
        "remote_run_root": plan.get("remote_output"), "plan_path": str(plan_path),
    })
    result["source"] = source
    for stage in result.get("stages") or []:
        if isinstance(stage, dict):
            stage["label"] = variant["stage_label"]
    stage_projection = next(
        (stage for stage in result.get("stages") or []
         if isinstance(stage, Mapping) and stage.get("name") == STAGE),
        None,
    )
    result["checkpoint_summaries"] = {
        STAGE: (stage_projection or result.get("current_stage_progress") or {}).get("checkpoint", {})
    }
    result["budget_censored"] = status == "budget_censored"
    result["failure_class"] = "infrastructure_failure" if status == "failed" else None
    if budget_reason:
        result["warning"] = budget_reason

    if invalid_reason:
        # Keep task/query/checkpoint arithmetic, but make its invalid status
        # explicit and remove score-like fields that could be mistaken for a
        # model result.  The original arithmetic is retained under an audit
        # namespace for the host report.
        arithmetic_stages: list[dict[str, Any]] = []
        for stage in result.get("stages") or []:
            if not isinstance(stage, dict):
                continue
            checkpoint = stage.get("checkpoint")
            latest = checkpoint.get("latest") if isinstance(checkpoint, Mapping) else None
            curve_value = checkpoint.get("curve") if isinstance(checkpoint, Mapping) else None
            if isinstance(curve_value, Mapping):
                curve_value = curve_value.get("curve")
            arithmetic_stages.append({
                "name": stage.get("name"),
                "task_count": stage.get("task_count"),
                "observed_records_tasks": stage.get("observed_records_tasks"),
                "completed_tasks": stage.get("completed_tasks"),
                "complete": stage.get("complete"),
                "scoreable_tasks": stage.get("scoreable_tasks"),
                "completed_queries": (latest or {}).get("completed_queries") if isinstance(latest, Mapping) else None,
                "expected_queries": (latest or {}).get("expected_queries") if isinstance(latest, Mapping) else None,
                "full_denominator_top1_points": (latest or {}).get("full_denominator_top1_points") if isinstance(latest, Mapping) else stage.get("official_equivalent_top1_points"),
                "full_denominator_top2_points": (latest or {}).get("full_denominator_top2_points") if isinstance(latest, Mapping) else stage.get("official_equivalent_top2_points"),
                "checkpoint_count": len(curve_value) if isinstance(curve_value, list) else 0,
            })
            stage["process_status"] = stage.get("status")
            stage["status"] = "failed"
            stage["invalid_experiment"] = True
            stage["model_score_valid"] = False
            stage["scoreable_tasks"] = 0
            stage["score_status"] = "invalid_infrastructure"
            for key in (
                "official_equivalent_top1_points", "official_equivalent_top2_points",
                "official_top1_points", "official_top2_points",
            ):
                stage[key] = None
            if isinstance(checkpoint, dict):
                checkpoint["invalid_experiment"] = True
                checkpoint["model_score_valid"] = False
                checkpoint["arithmetic_only"] = True
                for checkpoint_row in (
                    (curve_value if isinstance(curve_value, list) else [])
                    + ([latest] if isinstance(latest, dict) else [])
                ):
                    if isinstance(checkpoint_row, dict):
                        checkpoint_row["invalid_experiment"] = True
                        checkpoint_row["model_score_valid"] = False
                        checkpoint_row["arithmetic_only"] = True
            for row in stage.get("rows") or []:
                if not isinstance(row, dict):
                    continue
                row["process_status"] = row.get("status")
                row["status"] = "invalid_infrastructure"
                row["score_status"] = "invalid_infrastructure"
                row["model_score_valid"] = False
                row["official_equivalent_top1_points"] = None
                row["official_equivalent_top2_points"] = None

        result["invalid_experiment"] = True
        result["model_score_valid"] = False
        result["root_result_status"] = "failed"
        result["score_status"] = "invalid_infrastructure"
        result["final_score_allowed"] = False
        result["invalid_experiment_arithmetic"] = {
            "label": "full-panel arithmetic retained for audit; invalid experiment",
            "expected_tasks": result.get("expected_tasks"),
            "expected_queries": result.get("expected_queries"),
            "completed_tasks": result.get("completed_tasks"),
            "stages": arithmetic_stages,
        }
        for key in (
            "official_top1_points", "official_top2_points",
            "completed_official_top1_points", "completed_official_top2_points",
        ):
            result[key] = None
        for row in result.get("rows") or []:
            if not isinstance(row, dict):
                continue
            row["process_status"] = row.get("status")
            row["status"] = "invalid_infrastructure"
            row["score_status"] = "invalid_infrastructure"
            row["model_score_valid"] = False
            row["official_equivalent_top1_points"] = None
            row["official_equivalent_top2_points"] = None
        for value in result.get("coder_scores", {}).values():
            if isinstance(value, dict):
                value["score_status"] = "invalid_infrastructure"
                value["official_equivalent_top1_points"] = None
                value["official_equivalent_top2_points"] = None
                value["official_top1_points"] = None
                value["official_top2_points"] = None
    return result


def snapshot(
    *, run_id: str = RUN_ID, plan_path: Path = DEFAULT_PREPARATION / "PLAN.json",
    challenges_path: Path = DEFAULT_PREPARATION / "challenges.json",
    archive_root: Path = DEFAULT_ARCHIVE, control_root: Path = DEFAULT_CONTROL,
    solutions_path: Path = DEFAULT_SOLUTIONS, observed_unix: float | None = None,
) -> dict[str, Any]:
    """Return one local snapshot without contacting the remote host."""
    observed = time.time() if observed_unix is None else float(observed_unix)
    plan, challenges, task_ids, binding = validate_public_binding(plan_path, challenges_path, run_id=run_id)
    receipt, receipt_valid, receipt_present, receipt_reason = _dispatch_receipt(
        Path(control_root), Path(plan_path), run_id,
    )
    queue_state = _queue_state(Path(archive_root), Path(control_root), receipt if receipt_valid else None)
    if queue_state == "prepared":
        return _prepared_snapshot(
            plan=plan, challenges=challenges, task_ids=task_ids, binding=binding,
            run_id=run_id, status="prepared", plan_path=Path(plan_path),
            archive_root=Path(archive_root), receipt=receipt,
            receipt_present=receipt_present, receipt_valid=receipt_valid,
            receipt_reason=receipt_reason,
        )
    try:
        result = _base_snapshot(
            run_id=run_id, plan_path=Path(plan_path), challenges_path=Path(challenges_path),
            archive_root=Path(archive_root), solutions_path=Path(solutions_path),
            observed_unix=observed,
        )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        # A queued run may not have a remote stage yet.  Keep its explicit
        # queue state instead of presenting a transient SSH/archive problem as
        # a model failure.
        if queue_state in {"queued", "running"}:
            return _prepared_snapshot(
                plan=plan, challenges=challenges, task_ids=task_ids, binding=binding,
                run_id=run_id, status=queue_state, plan_path=Path(plan_path),
                archive_root=Path(archive_root), receipt=receipt,
                receipt_present=receipt_present, receipt_valid=receipt_valid,
                receipt_reason=f"{receipt_reason} Snapshot pending: {type(exc).__name__}: {exc}",
            )
        raise
    return _normalize(
        result, plan=plan, run_id=run_id, plan_path=Path(plan_path),
        archive_root=Path(archive_root), receipt=receipt,
        receipt_present=receipt_present, receipt_valid=receipt_valid,
        receipt_reason=receipt_reason,
    )


_SYNC_TASK_ID_RE = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,127}\Z')


def _safe_sync_task_ids(task_ids):
    """Validate task ids before placing them in rsync include patterns."""
    result = []
    for value in task_ids or ():
        task_id = str(value)
        if not _SYNC_TASK_ID_RE.fullmatch(task_id):
            raise ValueError(f"unsafe task id for scratch sync: {task_id!r}")
        if task_id in result:
            raise ValueError(f"duplicate task id for scratch sync: {task_id!r}")
        result.append(task_id)
    return result


def _rsync_command(
    *, remote_host: str, remote_port: int, ssh_key: Path,
    remote_root: str, archive_root: Path, remote_sudo: bool = False,
    task_ids=None,
) -> list[str]:
    if not remote_root.startswith("/"):
        raise ValueError("remote run root must be absolute")
    if ssh_key.is_symlink() or not ssh_key.is_file():
        raise ValueError(f"SSH key must be a regular file: {ssh_key}")
    includes = [
        "QUEUE_STATUS.json", "queue_status.json", "QUEUED", "STARTED", "COMPLETED",
        "FAILED", "TERMINAL", "RESULT.json", "GLOBAL_STARTED_UNIX", "STARTED_UNIX",
        "server_command.json", "SERVER_COMMAND.json", "server_identity.json",
        "BUDGET_RESULT.json", "EXTERNAL_BUDGET_STATUS.json",
        "EXTERNAL_BUDGET_ATTENTION.json", "EXTERNAL_BUDGET_SIGNAL_INTENT.json",
        f"{STAGE}/", f"{STAGE}/STARTED", f"{STAGE}/COMPLETED", f"{STAGE}/FAILED",
        f"{STAGE}/TERMINAL", f"{STAGE}/STATUS.json", f"{STAGE}/CLOCK.json",
        f"{STAGE}/READY", f"{STAGE}/READY.json", f"{STAGE}/SERVER_READY",
        f"{STAGE}/SERVER_READY.json", f"{STAGE}/STARTUP_STATUS.json",
        f"{STAGE}/command.json", f"{STAGE}/COMMAND.json", f"{STAGE}/STAGE_COMMAND.json",
        f"{STAGE}/GENERATION_STARTED", f"{STAGE}/GENERATION_STARTED.json",
        f"{STAGE}/GENERATION_EXIT_CODE", f"{STAGE}/GENERATION_FROZEN",
        f"{STAGE}/GENERATION_COMPLETE", f"{STAGE}/GENERATION_TERMINAL",
        f"{STAGE}/RESULT.json", f"{STAGE}/ARM_RECEIPT.json", f"{STAGE}/PROCESS.json",
        f"{STAGE}/server_start.txt", f"{STAGE}/pilot.log",
        f"{STAGE}/pilot/", f"{STAGE}/pilot/records.json",
        f"{STAGE}/pilot/records.json.pending", f"{STAGE}/pilot/submission.json",
        f"{STAGE}/pilot/RESULT.json", f"{STAGE}/pilot/STATUS.json",
        f"{STAGE}/pilot/CLOCK.json", f"{STAGE}/output/", f"{STAGE}/output/records.json",
        f"{STAGE}/output/records.json.pending", f"{STAGE}/output/submission.json",
        f"{STAGE}/early_checkpoints/***", f"{STAGE}/early_worker/***",
        f"{STAGE}/EARLY_CUTOFF_CHECKPOINT.json", f"{STAGE}/EARLY_CAPTURE_STATUS.json",
        f"{STAGE}/EARLY_CONSUMER_IDENTITY.json", f"{STAGE}/EARLY_CONSUMER_TERMINATION.json",
        f"{STAGE}/early_source_commands.json",
    ]
    # Records are written only after a worker finishes.  Mirror a narrowly
    # allowlisted task scratch subset as well, so the dashboard can show a
    # provisional source/event/output view for a live or budget-censored task.
    # Never include the native database, caches, config, or arbitrary workspace
    # files. Task ids come from the already validated prompt-only panel.
    safe_task_ids = _safe_sync_task_ids(task_ids)
    if safe_task_ids:
        includes.append(f"{STAGE}/pilot/scratch/")
    for task_id in safe_task_ids:
        prefix = f"{STAGE}/pilot/scratch/scratch_{task_id}"
        includes.extend([
            f"{prefix}/",
            f"{prefix}/solver.py",
            f"{prefix}/training_repl_journal.jsonl",
            f"{prefix}/.sandbox/",
            f"{prefix}/.sandbox/*.events.jsonl",
            f"{prefix}/.sandbox/*.stderr",
            f"{prefix}/.sandbox/*.stdout",
        ])
        # Outer AIRV samples use an additional sample-key directory:
        # scratch/airv_views/<task>/<sample_key>/scratch_<task>.  Keep the
        # same narrow artifact allowlist for each sample so task details can
        # show live source/events without mirroring the worker workspace.
        # Each parent must be included explicitly because the final exclude
        # rule otherwise prevents rsync from descending into airv_views.
        includes.extend([
            f"{STAGE}/pilot/scratch/airv_views/",
            f"{STAGE}/pilot/scratch/airv_views/{task_id}/",
        ])
        outer_prefix = f"{STAGE}/pilot/scratch/airv_views/{task_id}"
        outer_task_prefix = f"{outer_prefix}/*/scratch_{task_id}"
        includes.extend([
            f"{outer_prefix}/",
            f"{outer_prefix}/*/",
            f"{outer_task_prefix}/",
            f"{outer_task_prefix}/solver.py",
            f"{outer_task_prefix}/training_repl_journal.jsonl",
            f"{outer_task_prefix}/.sandbox/",
            f"{outer_task_prefix}/.sandbox/*.events.jsonl",
            f"{outer_task_prefix}/.sandbox/*.stderr",
            f"{outer_task_prefix}/.sandbox/*.stdout",
        ])
    command = [
        "rsync", "-a", "--partial", "--protect-args", "--prune-empty-dirs",
        "--ignore-missing-args", "--timeout=60",
        "--exclude", ".worker_tmp/",
        "-e", f"ssh -i {ssh_key} -p {int(remote_port)} -o BatchMode=yes -o ConnectTimeout=10",
    ]
    if remote_sudo:
        command.append("--rsync-path=sudo -n rsync")
    for pattern in includes:
        command.extend(["--include", pattern])
    command.extend(["--exclude", "*", f"{remote_host}:{remote_root.rstrip('/')}/", str(Path(archive_root).absolute()) + "/"])
    return command


def sync_once(
    *, remote_host: str = DEFAULT_REMOTE_HOST, remote_port: int = DEFAULT_REMOTE_PORT,
    ssh_key: str | Path = DEFAULT_SSH_KEY, remote_run_root: str = DEFAULT_REMOTE_ROOT,
    archive_root: str | Path = DEFAULT_ARCHIVE, control_root: str | Path = DEFAULT_CONTROL,
    plan_path: str | Path = DEFAULT_PREPARATION / "PLAN.json",
    challenges_path: str | Path = DEFAULT_PREPARATION / "challenges.json",
    solutions_path: str | Path = DEFAULT_SOLUTIONS, run_id: str = RUN_ID,
    remote_sudo: bool = False, observed_unix: float | None = None,
) -> dict[str, Any]:
    """Synchronize one allowlisted remote snapshot and score it host-side."""
    archive = Path(archive_root)
    control = Path(control_root)
    plan, _challenges, task_ids, _binding = validate_public_binding(
        Path(plan_path), Path(challenges_path), run_id=run_id,
    )
    receipt, receipt_valid, receipt_present, receipt_reason = _dispatch_receipt(
        control, Path(plan_path), run_id,
    )
    if _queue_state(archive, control, receipt if receipt_valid else None) == "prepared":
        result = snapshot(
            run_id=run_id, plan_path=Path(plan_path), challenges_path=Path(challenges_path),
            archive_root=archive, control_root=control, solutions_path=Path(solutions_path),
            observed_unix=observed_unix,
        )
        result["sync_status"] = "not_started_prepared"
        _atomic_json(control / "LIVE_STATUS.json", result)
        return result
    archive.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            _rsync_command(
                remote_host=remote_host, remote_port=int(remote_port), ssh_key=Path(ssh_key),
                remote_root=remote_run_root, archive_root=archive, remote_sudo=remote_sudo,
                task_ids=task_ids,
            ), check=True, timeout=120,
        )
        result = snapshot(
            run_id=run_id, plan_path=Path(plan_path), challenges_path=Path(challenges_path),
            archive_root=archive, control_root=control, solutions_path=Path(solutions_path),
            observed_unix=observed_unix,
        )
        result["sync_status"] = "synced"
        result["sync_error"] = None
        if plan.get("candidate_salvage_shadow") is True:
            from sync_rlm_l4_early_dashboard import valid_checkpoints, score_unscored_checkpoints
            checkpoints = valid_checkpoints(
                archive / STAGE / "early_checkpoints", run_id=run_id,
                challenge_sha256=plan["challenge_sha256"],
                expected_tasks=EXPECTED_TASKS, expected_queries=EXPECTED_QUERIES,
            )
            # Never promote a snapshot published after the frozen time budget.
            eligible = [c for c in checkpoints if
                        c["receipt"]["startup_inclusive_seconds"] <= EXPECTED_SOLVER_CUTOFF_SECONDS]
            scores = score_unscored_checkpoints(
                eligible, solutions_path=Path(solutions_path),
                output_root=archive / "host_salvage_scores", run_id=run_id,
                expected_tasks=EXPECTED_TASKS, expected_queries=EXPECTED_QUERIES,
            )
            scores.sort(key=lambda s: s["startup_inclusive_seconds"])
            result["candidate_salvage"] = {
                "selection": "training-ranked side candidates; strict main score remains separate",
                "query_labels_host_only": True,
                "checkpoint_count": len(scores),
                "late_checkpoints_censored": len(checkpoints) - len(eligible),
                "latest": scores[-1] if scores else None,
                "curve": scores,
            }
            _atomic_json(control / "HOST_SALVAGE_SCORE_CURVE.json", result["candidate_salvage"])
    except (OSError, subprocess.SubprocessError, ValueError, TypeError) as exc:
        # Keep queue/running visible and mark the observation stale; do not
        # turn a transport outage into a solver or budget failure.
        result = snapshot(
            run_id=run_id, plan_path=Path(plan_path), challenges_path=Path(challenges_path),
            archive_root=archive, control_root=control, solutions_path=Path(solutions_path),
            observed_unix=observed_unix,
        )
        result["sync_status"] = "error"
        result["sync_error"] = f"{type(exc).__name__}: {exc}"
    _atomic_json(control / "LIVE_STATUS.json", result)
    return result


def _parser() -> Any:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=RUN_ID)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PREPARATION / "PLAN.json")
    parser.add_argument("--challenges", type=Path, default=DEFAULT_PREPARATION / "challenges.json")
    parser.add_argument("--archive-root", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--control-root", type=Path, default=DEFAULT_CONTROL)
    parser.add_argument("--solutions", type=Path, default=DEFAULT_SOLUTIONS)
    parser.add_argument("--remote-host", default=DEFAULT_REMOTE_HOST)
    parser.add_argument("--remote-port", type=int, default=DEFAULT_REMOTE_PORT)
    parser.add_argument("--ssh-key", type=Path, default=DEFAULT_SSH_KEY)
    parser.add_argument("--remote-run-root", default=DEFAULT_REMOTE_ROOT)
    parser.add_argument("--remote-sudo", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    parser.add_argument("--once", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    while True:
        result = sync_once(
            remote_host=args.remote_host, remote_port=args.remote_port, ssh_key=args.ssh_key,
            remote_run_root=args.remote_run_root, archive_root=args.archive_root,
            control_root=args.control_root, plan_path=args.plan, challenges_path=args.challenges,
            solutions_path=args.solutions, run_id=args.run_id, remote_sudo=args.remote_sudo,
        )
        print(json.dumps({
            "run_id": result.get("run_id"), "status": result.get("status"),
            "outcome_class": result.get("outcome_class"),
            "completed_tasks": result.get("completed_tasks"),
            "completed_official_top2_points": result.get("completed_official_top2_points"),
            "sync_status": result.get("sync_status"),
        }, sort_keys=True), flush=True)
        terminal_receipts_ready = (
            (args.archive_root / "TERMINAL").is_file()
            and (args.archive_root / "BUDGET_RESULT.json").is_file()
            and result.get("sync_status") == "synced"
        )
        if args.once or (terminal_receipts_ready and result.get("status") in {"complete", "budget_censored", "failed", "terminal_incomplete"}):
            return 0
        time.sleep(max(0.1, float(args.poll_seconds)))


if __name__ == "__main__":
    raise SystemExit(main())
