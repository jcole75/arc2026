import importlib.util
import json
from pathlib import Path
import sys

import pytest

from opencode_tail_backfill import (
    PINNED_KV_CACHE_BYTES,
    TailBackfillConfigError,
    build_frozen_task_spec,
    build_tail_backfill_jobs,
    validate_tail_backfill_plan,
    wrap_registered_job_with_capture,
)


def _plan(*, vision=True):
    return {
        "schema": "opencode-tail-backfill-plan-v1",
        "run_id": "tail-parent",
        "seed": 20260910,
        "model_id": "qwen38-nvfp4",
        "server_fingerprint": "a" * 64,
        "shared_task_slots": 15,
        "concurrency": 15,
        "root_context_size": 65536,
        "root_output_limit": 32768,
        "server_context_limit": 262144,
        "kv_cache_bytes": PINNED_KV_CACHE_BYTES,
        "query_outputs_on_remote": False,
        "query_solution_file_read": False,
        "panel": {
            "task_ids": ["task-a", "task-b", "task-c"],
            "task_count": 3,
            "challenge_sha256": "b" * 64,
            "panel_manifest_sha256": "c" * 64,
        },
        "scheduling": {
            "admission_order": "primary_then_backfill",
            "lease_policy": "whole_task_lease_until_checkpoint_v1",
        },
        "primary": {
            "run_id": "reference-run",
            "arm": "text_reference",
            "model_id": "qwen38-nvfp4",
            "vision": False,
            "compaction_policy": "default",
            "seed": 20260910,
        },
        "backfill": {
            "run_id": "alternative-run",
            "arm": "vision_backfill" if vision else "summary_backfill",
            "model_id": "qwen38-nvfp4",
            "vision": vision,
            "compaction_policy": "default" if vision else "qwen27_nonthinking_matched",
            "seed": 20260910,
        },
    }


def _command_factory(arm, task_id, root):
    command = [
        "/python",
        "run_nvarc_opencode_fallback.py",
        "--single-code-only",
        "--prompt-only-test-inputs",
        "--disable-runtime-recovery",
        "--disable-direct-candidates",
        "--rlm-training-context",
        "--airv-mode",
        "single",
        "--no-task-timeout",
        "--deadline-seconds",
        "0",
        "--context-size",
        "65536",
        "--output-limit",
        "32768",
        "--concurrency",
        "1",
        "--model-id",
        "qwen38-nvfp4",
        "--opencode-sandbox",
        "--sandbox-network-mode",
        "isolated",
        "--allowed-task-ids",
        task_id,
        "--output",
        str(root / "submission.json"),
        "--records-output",
        str(root / "records.json"),
        "--scratch-root",
        str(root / "scratch"),
    ]
    if arm["vision"]:
        command.append("--rlm-vision")
    elif arm["compaction_policy"] != "default":
        command.extend(["--rlm-compaction-policy", arm["compaction_policy"]])
    return {"argv": command, "env": {"ARC_OPENCODE_SAMPLING_SEED": "20260910"}}


def test_validate_pinned_primary_then_alternative_plan():
    assert validate_tail_backfill_plan(_plan())
    assert validate_tail_backfill_plan(_plan(vision=False))


def test_jobs_are_primary_first_and_have_distinct_owners(tmp_path):
    jobs = build_tail_backfill_jobs(_plan(), output_root=tmp_path, command_factory=_command_factory)
    assert [job.arm for job in jobs] == [
        "text_reference",
        "text_reference",
        "text_reference",
        "vision_backfill",
        "vision_backfill",
        "vision_backfill",
    ]
    assert [job.task_id for job in jobs[:3]] == ["task-a", "task-b", "task-c"]
    assert len({(job.experiment_id, job.arm, job.task_id) for job in jobs}) == 6
    assert all("--shared-slot-pool" not in job.argv for job in jobs)
    assert all(job.output_root.parent.name in {"text_reference", "vision_backfill"} for job in jobs)


def test_summary_backfill_uses_only_the_compaction_policy():
    jobs = build_tail_backfill_jobs(
        _plan(vision=False), output_root=Path("/tmp/tail"), command_factory=_command_factory
    )
    assert "--rlm-vision" not in jobs[-1].argv
    index = jobs[-1].argv.index("--rlm-compaction-policy")
    assert jobs[-1].argv[index + 1] == "qwen27_nonthinking_matched"


@pytest.mark.parametrize(
    "change",
    [
        {"model_id": "qwen35-9b"},
        {"root_context_size": 131072},
        {"server_context_limit": 65536},
        {"shared_task_slots": 14},
        {"query_outputs_on_remote": True},
    ],
)
def test_frozen_server_contract_rejects_drift(change):
    plan = _plan()
    plan.update(change)
    with pytest.raises(TailBackfillConfigError):
        validate_tail_backfill_plan(plan)


def test_wrong_admission_order_rejected():
    plan = _plan()
    plan["scheduling"]["admission_order"] = "alternative_first"
    with pytest.raises(TailBackfillConfigError, match="reference"):
        validate_tail_backfill_plan(plan)


@pytest.mark.parametrize(
    ("location", "value"),
    [
        (("panel", "task_ids"), ["../escape"]),
        (("primary", "arm"), "../escape"),
        (("backfill", "arm"), "nested/escape"),
    ],
)
def test_plan_rejects_path_traversal_in_output_identity(location, value):
    plan = _plan()
    if location[0] == "panel":
        plan[location[0]][location[1]] = value
        plan[location[0]]["task_count"] = len(value)
    else:
        plan[location[0]][location[1]] = value
    with pytest.raises(TailBackfillConfigError, match="path component"):
        validate_tail_backfill_plan(plan)


def test_job_command_cannot_double_acquire_slots(tmp_path):
    def bad_factory(arm, task_id, root):
        spec = _command_factory(arm, task_id, root)
        spec["argv"] += ["--shared-slot-pool", "/slots"]
        return spec

    with pytest.raises(TailBackfillConfigError, match="second slot"):
        build_tail_backfill_jobs(_plan(), output_root=tmp_path, command_factory=bad_factory)


def test_job_command_cannot_read_labels(tmp_path):
    def bad_factory(arm, task_id, root):
        spec = _command_factory(arm, task_id, root)
        spec["argv"] += ["--gold", "/answers.json"]
        return spec

    with pytest.raises(TailBackfillConfigError, match="labels"):
        build_tail_backfill_jobs(_plan(), output_root=tmp_path, command_factory=bad_factory)


def test_job_outputs_must_be_under_their_own_root(tmp_path):
    def bad_factory(arm, task_id, root):
        spec = _command_factory(arm, task_id, root)
        spec["argv"][spec["argv"].index("--output") + 1] = str(tmp_path / "shared.json")
        return spec

    with pytest.raises(TailBackfillConfigError, match="output"):
        build_tail_backfill_jobs(_plan(), output_root=tmp_path, command_factory=bad_factory)


def test_proxy_requires_durable_capture_drain_marker(tmp_path):
    def bad_factory(arm, task_id, root):
        spec = _command_factory(arm, task_id, root)
        spec["proxy_argv"] = ["/proxy"]
        return spec

    with pytest.raises(TailBackfillConfigError, match="capture_drain"):
        build_tail_backfill_jobs(_plan(), output_root=tmp_path, command_factory=bad_factory)


def test_frozen_public_command_is_adapted_and_accepted_by_frozen_parser(tmp_path):
    """The adapter must use the real frozen runner, not a lookalike argv."""

    repository = Path(__file__).resolve().parents[1]
    bundle = repository / "eval_out/opencode_rlm_matched_public_pairs_20260908/random15/bundle_public_priority"
    plan = json.loads((bundle / "PLAN.json").read_text(encoding="utf-8"))
    arm = {"name": "rlm", "policy": "rlm", "vision": False}
    job_root = tmp_path / "rlm" / "task-a"
    spec = build_frozen_task_spec(
        plan,
        arm,
        task_id="task-a",
        job_root=job_root,
        bundle=bundle,
        base_url="http://127.0.0.1:9101",
    )
    argv = spec["argv"]
    assert spec["env"] == {"ARC_OPENCODE_SAMPLING_SEED": "20260910"}
    assert argv[argv.index("--allowed-task-ids") + 1] == "task-a"
    assert argv[argv.index("--concurrency") + 1] == "1"
    assert argv[argv.index("--base-url") + 1] == "http://127.0.0.1:9101"
    for option in ("--output", "--records-output", "--scratch-root"):
        assert Path(argv[argv.index(option) + 1]).is_relative_to(job_root)

    # Parse the actual immutable runner copied into this frozen bundle.  This
    # does not import a local runner or contact a model server.
    runner = bundle / "scripts/run_nvarc_opencode_fallback.py"
    module_spec = importlib.util.spec_from_file_location("frozen_nvarc_runner", runner)
    assert module_spec is not None and module_spec.loader is not None
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    previous = sys.argv
    try:
        script_index = argv.index(str(bundle / "scripts/run_nvarc_opencode_fallback.py"))
        sys.argv = [str(runner), *argv[script_index + 1 :]]
        parsed = module.parse_args()
    finally:
        sys.argv = previous
    assert parsed.model_id == "qwen38-nvfp4"
    assert parsed.allowed_task_ids == "task-a"
    assert parsed.concurrency == 1
    assert parsed.deadline_seconds == 0
    assert parsed.prompt_only_test_inputs is True
    assert parsed.rlm_training_context is True


def _parse_frozen_runner(bundle: Path, argv: list[str]):
    runner = bundle / "scripts/run_nvarc_opencode_fallback.py"
    module_spec = importlib.util.spec_from_file_location(
        f"frozen_nvarc_runner_{abs(hash(str(bundle)))}", runner
    )
    assert module_spec is not None and module_spec.loader is not None
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    script_index = argv.index(str(runner))
    previous = sys.argv
    try:
        sys.argv = [str(runner), *argv[script_index + 1 :]]
        return module.parse_args()
    finally:
        sys.argv = previous


def test_frozen_public_vision_builder_and_parser_accept_task_command(tmp_path):
    repository = Path(__file__).resolve().parents[1]
    bundle = repository / (
        "eval_out/opencode_rlm_matched_public_vision_random15_20260908/"
        "bundle_public_vision_admission12_priority"
    )
    plan = json.loads((bundle / "PLAN.json").read_text(encoding="utf-8"))
    spec = build_frozen_task_spec(
        plan,
        plan["arms"][0],
        task_id="task-a",
        job_root=tmp_path / "vision" / "task-a",
        bundle=bundle,
        base_url="http://127.0.0.1:9102",
    )
    parsed = _parse_frozen_runner(bundle, spec["argv"])
    assert parsed.rlm_vision is True
    assert parsed.rlm_vision_cell_size == 32
    assert parsed.allowed_task_ids == "task-a"
    assert parsed.concurrency == 1
    assert parsed.prompt_only_test_inputs is True
    assert parsed.rlm_training_context is True


def test_frozen_public_nonthinking_builder_and_parser_accept_task_command(tmp_path):
    repository = Path(__file__).resolve().parents[1]
    bundle = repository / "eval_out/opencode_rlm_nonthinking_summary_random15_20260908/bundle_text_arm"
    plan = json.loads((bundle / "PLAN.json").read_text(encoding="utf-8"))
    spec = build_frozen_task_spec(
        plan,
        plan["arms"][0],
        task_id="task-a",
        job_root=tmp_path / "summary" / "task-a",
        bundle=bundle,
        base_url="http://127.0.0.1:9103",
    )
    parsed = _parse_frozen_runner(bundle, spec["argv"])
    assert parsed.rlm_compaction_policy == "qwen27_nonthinking_matched"
    assert parsed.rlm_vision is False
    assert parsed.allowed_task_ids == "task-a"
    assert parsed.concurrency == 1
    assert parsed.prompt_only_test_inputs is True
    assert parsed.rlm_training_context is True


def test_capture_wrapper_replaces_proxy_without_acquiring_another_slot(tmp_path):
    jobs = build_tail_backfill_jobs(_plan(), output_root=tmp_path / "jobs", command_factory=_command_factory)
    original = jobs[0]
    wrapped = wrap_registered_job_with_capture(
        original,
        upstream_base_url="http://127.0.0.1:8017",
        wrapper_script=tmp_path / "opencode_captured_task.py",
    )

    assert wrapped.job_id == original.job_id
    assert wrapped.owner == original.owner
    assert wrapped.proxy_argv == ()
    assert wrapped.proxy_ready_file is None
    assert wrapped.capture_drain_file == original.output_root / "capture_drain.json"
    assert wrapped.env == original.env
    assert wrapped.argv[:2] == ("/python", str(tmp_path / "opencode_captured_task.py"))
    separator = wrapped.argv.index("--")
    assert list(wrapped.argv[separator + 1 :]) == list(original.argv)
