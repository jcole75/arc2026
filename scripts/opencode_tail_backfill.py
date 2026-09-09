"""Prepare label-safe same-model tail backfill jobs for the shared supervisor.

This module only validates a frozen plan and returns RegisteredJob values. It
never starts a model, reads query answers, or scores predictions. The caller
passes the jobs to SharedServerSupervisor. Jobs are ordered primary-first so
all available shared slots go to the reference arm before the alternative arm
can fill released tail slots.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import importlib.util
from pathlib import Path
import sys
from typing import Any


try:
    # Prefer the repository package path so callers that mix ``scripts.*``
    # imports do not create a second RegisteredJob class object.
    from scripts.opencode_shared_server_supervisor import RegisteredJob
except ModuleNotFoundError:
    from opencode_shared_server_supervisor import RegisteredJob


SCHEMA = "opencode-tail-backfill-plan-v1"
PINNED_MODEL = "qwen38-nvfp4"
PINNED_ROOT_CONTEXT = 65536
PINNED_ROOT_OUTPUT = 32768
PINNED_SERVER_CONTEXT = 262144
PINNED_KV_CACHE_BYTES = 40 * 1024**3
PINNED_CAPACITY = 15
PINNED_POLICY = "qwen27_nonthinking_matched"


class TailBackfillConfigError(ValueError):
    """Raised before any subprocess or server lifecycle action."""


def _token(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value or any(ord(char) < 32 for char in value):
        raise TailBackfillConfigError(f"{field} must be a nonempty token")
    return value


def _path_component(value: Any, field: str) -> str:
    """Accept a task/arm label that cannot escape a designated output root."""

    value = _token(value, field)
    if value in {".", ".."} or "/" in value or "\\" in value:
        raise TailBackfillConfigError(f"{field} must be a single safe path component")
    return value


def _sha256(value: Any, field: str) -> str:
    value = _token(value, field)
    if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise TailBackfillConfigError(f"{field} must be a lowercase SHA256")
    return value


def _option(argv: Sequence[str], name: str) -> str:
    indexes = [index for index, value in enumerate(argv) if value == name]
    if len(indexes) != 1 or indexes[0] + 1 >= len(argv):
        raise TailBackfillConfigError(f"job command must contain exactly one {name} value")
    value = argv[indexes[0] + 1]
    if not isinstance(value, str) or value.startswith("--"):
        raise TailBackfillConfigError(f"job command has an invalid {name} value")
    return value


def _flag(argv: Sequence[str], name: str) -> bool:
    return name in argv


def _under(path: Path, root: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(root.resolve(strict=False))
    except ValueError:
        return False
    return True


def validate_tail_backfill_plan(plan: Mapping[str, Any]) -> bool:  # noqa: PLR0912
    """Validate the immutable same-model GH200 tail-backfill contract."""

    if not isinstance(plan, Mapping) or plan.get("schema") != SCHEMA:
        raise TailBackfillConfigError(f"plan schema must be {SCHEMA!r}")
    if plan.get("model_id") != PINNED_MODEL:
        raise TailBackfillConfigError("tail backfill must use the pinned Qwen3.8-27B served model")
    if type(plan.get("seed")) is not int:
        raise TailBackfillConfigError("tail backfill requires one explicit integer seed")
    if plan.get("shared_task_slots") != PINNED_CAPACITY or plan.get("concurrency") != PINNED_CAPACITY:
        raise TailBackfillConfigError("tail backfill requires 15 global slots and runner concurrency 15")
    for field, expected in (
        ("root_context_size", PINNED_ROOT_CONTEXT),
        ("root_output_limit", PINNED_ROOT_OUTPUT),
        ("server_context_limit", PINNED_SERVER_CONTEXT),
        ("kv_cache_bytes", PINNED_KV_CACHE_BYTES),
    ):
        if plan.get(field) != expected:
            raise TailBackfillConfigError(f"{field} must remain {expected}")
    _token(plan.get("run_id"), "run_id")
    _sha256(plan.get("server_fingerprint"), "server_fingerprint")
    panel = plan.get("panel")
    if not isinstance(panel, Mapping):
        raise TailBackfillConfigError("panel must be an object")
    task_ids = panel.get("task_ids")
    if not isinstance(task_ids, list) or not task_ids:
        raise TailBackfillConfigError("panel.task_ids must be a nonempty list")
    normalized = [_path_component(task_id, "panel task ID") for task_id in task_ids]
    if len(set(normalized)) != len(normalized):
        raise TailBackfillConfigError("panel.task_ids must be unique")
    if panel.get("task_count") != len(normalized):
        raise TailBackfillConfigError("panel.task_count must match panel.task_ids")
    _sha256(panel.get("challenge_sha256"), "panel.challenge_sha256")
    _sha256(panel.get("panel_manifest_sha256"), "panel.panel_manifest_sha256")
    if plan.get("query_outputs_on_remote") is not False:
        raise TailBackfillConfigError("tail backfill plan must prohibit remote query outputs")
    if plan.get("query_solution_file_read") is not False:
        raise TailBackfillConfigError("tail backfill plan must prohibit query-solution reads")
    scheduling = plan.get("scheduling")
    if not isinstance(scheduling, Mapping):
        raise TailBackfillConfigError("scheduling must be an object")
    if scheduling.get("admission_order") != "primary_then_backfill":
        raise TailBackfillConfigError("reference jobs must precede backfill jobs")
    if scheduling.get("lease_policy") != "whole_task_lease_until_checkpoint_v1":
        raise TailBackfillConfigError("tail backfill requires whole-task leases")
    primary = plan.get("primary")
    backfill = plan.get("backfill")
    if not isinstance(primary, Mapping) or not isinstance(backfill, Mapping):
        raise TailBackfillConfigError("primary and backfill arm descriptions are required")
    primary_arm = _path_component(primary.get("arm"), "primary.arm")
    backfill_arm = _path_component(backfill.get("arm"), "backfill.arm")
    if primary_arm == backfill_arm:
        raise TailBackfillConfigError("primary and backfill arm identities must differ")
    if primary.get("run_id") == backfill.get("run_id"):
        raise TailBackfillConfigError("primary and backfill run identities must differ")
    _token(primary.get("run_id"), "primary.run_id")
    _token(backfill.get("run_id"), "backfill.run_id")
    if primary.get("model_id", PINNED_MODEL) != PINNED_MODEL:
        raise TailBackfillConfigError("primary model identity differs from the shared server")
    if backfill.get("model_id", PINNED_MODEL) != PINNED_MODEL:
        raise TailBackfillConfigError("backfill model identity differs from the shared server")
    if primary.get("vision") is not False or primary.get("compaction_policy", "default") != "default":
        raise TailBackfillConfigError("primary must be the text/default reference policy")
    is_vision = backfill.get("vision") is True
    compaction = backfill.get("compaction_policy", "default")
    if is_vision and compaction != "default":
        raise TailBackfillConfigError("vision backfill cannot also change compaction policy")
    if not is_vision and compaction != PINNED_POLICY:
        raise TailBackfillConfigError("backfill must be vision or qwen27_nonthinking_matched")
    if primary.get("seed") != plan["seed"] or backfill.get("seed") != plan["seed"]:
        raise TailBackfillConfigError("primary and backfill seeds must match")
    return True


def _validate_job_command(  # noqa: PLR0912
    argv: Sequence[str],
    *,
    arm: Mapping[str, Any],
    task_id: str,
    job_root: Path,
) -> tuple[str, ...]:
    if isinstance(argv, (str, bytes)) or not argv:
        raise TailBackfillConfigError("job command must be a nonempty argv sequence")
    command = tuple(argv)
    if any(not isinstance(value, str) or "\x00" in value for value in command):
        raise TailBackfillConfigError("job command contains an invalid argument")
    forbidden = {
        "--shared-slot-pool",
        "--shared-slot-capacity",
        "--shared-slot-server-fingerprint",
        "--shared-slot-run-id",
        "--shared-slot-arm",
        "--query-solutions",
        "--gold",
        "--labels",
        "--score",
    }
    if forbidden.intersection(command):
        raise TailBackfillConfigError("supervisor-owned jobs may not acquire a second slot or read labels")
    for option, expected in (
        ("--model-id", PINNED_MODEL),
        ("--context-size", str(PINNED_ROOT_CONTEXT)),
        ("--output-limit", str(PINNED_ROOT_OUTPUT)),
        ("--concurrency", "1"),
        ("--deadline-seconds", "0"),
        ("--allowed-task-ids", task_id),
    ):
        if _option(command, option) != expected:
            raise TailBackfillConfigError(f"job command {option} is not bound to the frozen plan")
    if not _flag(command, "--no-task-timeout"):
        raise TailBackfillConfigError("tail jobs must not add an arbitrary task timeout")
    required_flags = (
        "--single-code-only",
        "--prompt-only-test-inputs",
        "--disable-runtime-recovery",
        "--disable-direct-candidates",
        "--rlm-training-context",
        "--no-task-timeout",
        "--opencode-sandbox",
    )
    if any(not _flag(command, flag) for flag in required_flags):
        raise TailBackfillConfigError("job command is missing a frozen prompt-only RLM flag")
    if _option(command, "--airv-mode") != "single" or _option(command, "--sandbox-network-mode") != "isolated":
        raise TailBackfillConfigError("tail jobs require the frozen single AIRV isolated sandbox")
    for option in ("--output", "--records-output", "--scratch-root"):
        value = _option(command, option)
        if not _under(Path(value), job_root):
            raise TailBackfillConfigError(f"{option} must be inside its immutable job output root")
    if arm.get("vision") is True:
        if not _flag(command, "--rlm-vision"):
            raise TailBackfillConfigError("vision backfill command is missing --rlm-vision")
        if _flag(command, "--rlm-compaction-policy"):
            raise TailBackfillConfigError("vision backfill command has an unrelated compaction policy")
    elif arm.get("compaction_policy") == PINNED_POLICY:
        if _option(command, "--rlm-compaction-policy") != PINNED_POLICY:
            raise TailBackfillConfigError("nonthinking backfill command is missing its policy flag")
        if _flag(command, "--rlm-vision"):
            raise TailBackfillConfigError("nonthinking backfill command cannot enable vision")
    else:
        if _flag(command, "--rlm-vision") or _flag(command, "--rlm-compaction-policy"):
            raise TailBackfillConfigError("text reference command contains an alternative-arm flag")
    return command


def adapt_generation_command_for_task(
    command: Sequence[str],
    *,
    task_id: str,
    job_root: Path,
    base_url: str,
) -> list[str]:
    """Adapt an existing frozen arm command to one supervisor-owned task.

    The frozen generator already supplies the model, prompt policy and root
    limits. This adapter changes only task admission, output roots, endpoint,
    and process-local concurrency. Shared-slot flags are rejected because the
    supervisor owns the lease.
    """

    task_id = _token(task_id, "task_id")
    base_url = _token(base_url, "base_url")
    argv = list(command)
    for forbidden in (
        "--shared-slot-pool",
        "--shared-slot-capacity",
        "--shared-slot-server-fingerprint",
        "--shared-slot-run-id",
        "--shared-slot-arm",
    ):
        if forbidden in argv:
            raise TailBackfillConfigError(
                "frozen generation command already contains supervisor-owned shared-slot flags"
            )
    replacements = {
        "--concurrency": "1",
        "--base-url": base_url,
        "--output": str(Path(job_root) / "pilot/submission.json"),
        "--records-output": str(Path(job_root) / "pilot/records.json"),
        "--scratch-root": str(Path(job_root) / "pilot/scratch"),
    }
    for option, value in replacements.items():
        indexes = [index for index, current in enumerate(argv) if current == option]
        if len(indexes) != 1 or indexes[0] + 1 >= len(argv):
            raise TailBackfillConfigError(f"frozen generation command lacks exactly one {option}")
        argv[indexes[0] + 1] = value
    allowed_indexes = [index for index, current in enumerate(argv) if current == "--allowed-task-ids"]
    if allowed_indexes:
        if len(allowed_indexes) != 1 or allowed_indexes[0] + 1 >= len(argv):
            raise TailBackfillConfigError("frozen generation command has malformed --allowed-task-ids")
        argv[allowed_indexes[0] + 1] = task_id
    else:
        argv.extend(["--allowed-task-ids", task_id])
    return argv


def build_frozen_task_spec(
    frozen_plan: Mapping[str, Any],
    frozen_arm: Mapping[str, Any],
    *,
    task_id: str,
    job_root: Path,
    bundle: Path,
    base_url: str,
) -> dict[str, Any]:
    """Build a task spec from the repository's frozen generation_command."""

    bundle = Path(bundle)
    if frozen_plan.get("public_eval_vision_single_arm") is True:
        base = _build_frozen_public_vision_command(
            frozen_plan, frozen_arm, Path(job_root), bundle
        )
    else:
        try:
            from run_rlm_vision_pair import generation_command
        except ModuleNotFoundError:
            from scripts.run_rlm_vision_pair import generation_command
        base = generation_command(frozen_plan, frozen_arm, Path(job_root), bundle)
    return {
        "argv": adapt_generation_command_for_task(
            base, task_id=task_id, job_root=Path(job_root), base_url=base_url
        ),
        # The frozen plan binds one sampling seed for both arms.  Keep the
        # binding explicit in the task spec because the supervisor owns the
        # process environment; the runner command itself must stay byte-for-
        # byte sourced from generation_command.
        "env": {"ARC_OPENCODE_SAMPLING_SEED": str(frozen_plan["seed"])},
    }


def _build_frozen_public_vision_command(
    frozen_plan: Mapping[str, Any],
    frozen_arm: Mapping[str, Any],
    job_root: Path,
    bundle: Path,
) -> list[str]:
    """Call the public vision bundle's actual frozen command builder.

    ``run_rlm_vision_public_single.py`` delegates this branch to
    ``opencode_public_vision_policy.py``.  Loading both bundle-local modules
    by path prevents a developer checkout's policy module from silently
    replacing the frozen vision builder during preparation.
    """

    scripts_root = bundle / "scripts"
    matched_path = scripts_root / "opencode_matched_eval_policy.py"
    vision_path = scripts_root / "opencode_public_vision_policy.py"
    if not matched_path.is_file() or not vision_path.is_file():
        raise TailBackfillConfigError("frozen public vision bundle is missing its policy builders")
    saved_path = list(sys.path)
    saved_modules = {
        name: sys.modules.get(name)
        for name in ("opencode_matched_eval_policy", "opencode_public_vision_policy")
    }
    try:
        sys.path.insert(0, str(scripts_root))
        for name in saved_modules:
            sys.modules.pop(name, None)
        matched_spec = importlib.util.spec_from_file_location(
            "opencode_matched_eval_policy", matched_path
        )
        vision_spec = importlib.util.spec_from_file_location(
            "opencode_public_vision_policy", vision_path
        )
        if matched_spec is None or matched_spec.loader is None:
            raise TailBackfillConfigError("could not load frozen matched policy builder")
        if vision_spec is None or vision_spec.loader is None:
            raise TailBackfillConfigError("could not load frozen vision policy builder")
        matched_module = importlib.util.module_from_spec(matched_spec)
        vision_module = importlib.util.module_from_spec(vision_spec)
        sys.modules["opencode_matched_eval_policy"] = matched_module
        matched_spec.loader.exec_module(matched_module)
        sys.modules["opencode_public_vision_policy"] = vision_module
        vision_spec.loader.exec_module(vision_module)
        return vision_module.build_generation_command(
            frozen_plan, frozen_arm, job_root, bundle
        )
    finally:
        sys.path[:] = saved_path
        for name, module in saved_modules.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def wrap_registered_job_with_capture(
    job: RegisteredJob,
    *,
    upstream_base_url: str,
    wrapper_script: Path,
    python_executable: str | None = None,
    drain_timeout_seconds: float | None = None,
) -> RegisteredJob:
    """Put one registered task behind the owned per-task capture wrapper.

    The wrapper replaces the solver process as the registered job while
    starting the solver and proxy inside that one process.  Thus the shared
    supervisor still holds exactly one task lease and no nested shared-slot
    acquisition is introduced.
    """

    try:
        from opencode_captured_task import build_captured_wrapper_argv
    except ModuleNotFoundError:
        from scripts.opencode_captured_task import build_captured_wrapper_argv
    capture_root = job.output_root / "http_capture"
    drain_marker = job.output_root / "capture_drain.json"
    wrapper_argv = build_captured_wrapper_argv(
        job.argv,
        upstream_base_url=upstream_base_url,
        capture_root=capture_root,
        drain_marker=drain_marker,
        wrapper_script=Path(wrapper_script),
        python_executable=python_executable or str(job.argv[0]),
        drain_timeout_seconds=drain_timeout_seconds,
    )
    return RegisteredJob(
        job_id=job.job_id,
        experiment_id=job.experiment_id,
        arm=job.arm,
        task_id=job.task_id,
        model_identity=job.model_identity,
        server_fingerprint=job.server_fingerprint,
        argv=wrapper_argv,
        output_root=job.output_root,
        proxy_argv=(),
        proxy_ready_file=None,
        capture_drain_file=drain_marker,
        capture_drain_timeout_seconds=job.capture_drain_timeout_seconds,
        cwd=job.cwd,
        env=job.env,
    )


def build_tail_backfill_jobs(
    plan: Mapping[str, Any],
    *,
    output_root: Path,
    command_factory: Callable[[Mapping[str, Any], str, Path], Mapping[str, Any]],
) -> tuple[RegisteredJob, ...]:
    """Return primary-first per-task jobs for SharedServerSupervisor.

    command_factory is the only integration point with the existing runner.
    It returns argv and may return proxy_argv, proxy_ready_file,
    capture_drain_file, cwd and env. The factory must put every mutable output
    under the supplied job root.
    """

    validate_tail_backfill_plan(plan)
    output_root = Path(output_root)
    output_root_resolved = output_root.resolve(strict=False)
    fingerprint = str(plan["server_fingerprint"])
    panel = plan["panel"]
    jobs: list[RegisteredJob] = []
    for arm_key in ("primary", "backfill"):
        arm = plan[arm_key]
        arm_name = str(arm["arm"])
        run_id = str(arm["run_id"])
        for task_id in panel["task_ids"]:
            task_id = str(task_id)
            job_root = output_root / arm_name / task_id
            try:
                job_root.resolve(strict=False).relative_to(output_root_resolved)
            except ValueError as exc:
                raise TailBackfillConfigError("job output root escapes the designated output root") from exc
            spec = command_factory(arm, task_id, job_root)
            if not isinstance(spec, Mapping) or "argv" not in spec:
                raise TailBackfillConfigError("command_factory must return an argv mapping")
            argv = _validate_job_command(spec["argv"], arm=arm, task_id=task_id, job_root=job_root)
            env = dict(spec.get("env") or {})
            if env.get("ARC_OPENCODE_SAMPLING_SEED") != str(plan["seed"]):
                raise TailBackfillConfigError("job environment must bind the explicit frozen sampling seed")
            proxy_argv = tuple(spec.get("proxy_argv") or ())
            if proxy_argv and spec.get("capture_drain_file") is None:
                raise TailBackfillConfigError("a proxy requires capture_drain_file")
            jobs.append(RegisteredJob(
                job_id=f"{run_id}:{arm_name}:{task_id}",
                experiment_id=run_id,
                arm=arm_name,
                task_id=task_id,
                model_identity=PINNED_MODEL,
                server_fingerprint=fingerprint,
                argv=argv,
                output_root=job_root,
                proxy_argv=proxy_argv,
                proxy_ready_file=spec.get("proxy_ready_file"),
                capture_drain_file=spec.get("capture_drain_file"),
                cwd=spec.get("cwd"),
                env=env,
            ))
    return tuple(jobs)


__all__ = [
    "PINNED_CAPACITY",
    "PINNED_KV_CACHE_BYTES",
    "PINNED_MODEL",
    "PINNED_POLICY",
    "SCHEMA",
    "TailBackfillConfigError",
    "adapt_generation_command_for_task",
    "build_frozen_task_spec",
    "build_tail_backfill_jobs",
    "validate_tail_backfill_plan",
    "wrap_registered_job_with_capture",
]
