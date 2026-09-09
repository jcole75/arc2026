"""Assemble a captured tail trial under one explicitly owned model server.

This is a preparation API, not a queue controller. The caller must freeze its
bundle, establish GPU ownership and then invoke the returned supervisor. No
active experiment imports this module automatically.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts.opencode_shared_server_supervisor import SharedServerSupervisor
from scripts.opencode_tail_backfill import (
    build_frozen_task_spec,
    build_tail_backfill_jobs,
    validate_tail_backfill_plan,
    wrap_registered_job_with_capture,
)
from scripts.opencode_tail_public_inputs import validate_public_inputs
from scripts.run_opencode_owned_server import fingerprint


def build_owned_tail_supervisor(*, tail_plan, generation_plans, server_spec_path, bundle, output_root):  # noqa: PLR0912
    """Bind panel, policies, capture, budgets and shutdown before any launch.

    generation_plans has one frozen plan for each of ``primary`` and
    ``backfill``. Both plans refer to the same prompt-only bundle inputs.
    The returned supervisor holds one lease per solver plus its capture drain.
    """
    validate_tail_backfill_plan(tail_plan)
    bundle = Path(bundle).resolve()
    output_root = Path(output_root).resolve()
    server_spec_path = Path(server_spec_path).resolve()
    server = json.loads(server_spec_path.read_text())
    server_hash = fingerprint(server)
    if server_hash != tail_plan["server_fingerprint"]:
        raise ValueError("tail plan is not bound to this server specification")
    for key in ("model_id", "root_context_size", "root_output_limit", "server_context_limit", "kv_cache_bytes"):
        if server.get(key) != tail_plan[key]:
            raise ValueError(f"server and tail plan differ: {key}")
    if server.get("max_num_seqs") != tail_plan["shared_task_slots"]:
        raise ValueError("server admission differs from global task capacity")
    panel = tail_plan["panel"]
    raw = (bundle / "challenges.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != panel["challenge_sha256"]:
        raise ValueError("tail challenge hash differs")
    tasks = json.loads(raw)
    if set(tasks) != set(panel["task_ids"]):
        raise ValueError("tail task IDs differ from the prompt-only panel")
    arm_plans = {}
    for key in ("primary", "backfill"):
        arm = tail_plan[key]
        plan = generation_plans[key]
        if not (plan.get("public_eval_comparison") or plan.get("public_eval_single_arm")):
            raise ValueError("tail runtime requires explicit public-evaluation provenance")
        if plan.get("query_outputs_on_remote") is not False:
            raise ValueError("generation plan must explicitly prohibit query outputs")
        validate_public_inputs(plan, bundle)
        for name in ("model_id", "seed", "root_context_size", "root_output_limit", "concurrency"):
            if plan.get(name) != tail_plan[name]:
                raise ValueError(f"generation and tail plan differ: {name}")
        if plan.get("challenge_sha256") != panel["challenge_sha256"]:
            raise ValueError("generation plan refers to another panel")
        candidates = [item for item in plan.get("arms", []) if item.get("name") == arm["arm"]]
        if len(candidates) != 1:
            raise ValueError("tail arm is not uniquely registered in its generation plan")
        candidate = candidates[0]
        if candidate.get("policy") != "rlm":
            raise ValueError("tail trial requires RLM generation")
        for name, default in (("vision", False), ("compaction_policy", "default")):
            if candidate.get(name, default) != arm.get(name, default):
                raise ValueError(f"generation and tail arm differ: {name}")
        arm_plans[arm["arm"]] = (plan, candidate)
    python = generation_plans["primary"]["python"]
    if python != generation_plans["backfill"]["python"]:
        raise ValueError("tail arms require the same Python runtime")
    upstream = f"http://127.0.0.1:{server['model_port']}"

    def factory(arm, task_id, job_root):
        plan, frozen_arm = arm_plans[arm["arm"]]
        return build_frozen_task_spec(
            plan,
            frozen_arm,
            task_id=task_id,
            job_root=job_root,
            bundle=bundle,
            base_url=upstream,
        )

    jobs = build_tail_backfill_jobs(tail_plan, output_root=output_root / "jobs", command_factory=factory)
    captured = tuple(
        wrap_registered_job_with_capture(
            job,
            upstream_base_url=upstream,
            wrapper_script=bundle / "scripts/opencode_captured_task.py",
            python_executable=python,
            drain_timeout_seconds=None,
        )
        for job in jobs
    )
    server_root = output_root / "owned_server"
    return SharedServerSupervisor(
        supervisor_id=tail_plan["run_id"],
        pool_root=output_root / "slots",
        capacity=tail_plan["shared_task_slots"],
        model_identity=tail_plan["model_id"],
        server_fingerprint=server_hash,
        server_argv=[
            python,
            str(bundle / "scripts/run_opencode_owned_server.py"),
            "--spec",
            str(server_spec_path),
            "--expected-fingerprint",
            server_hash,
            "--run-id",
            tail_plan["run_id"],
            "--output",
            str(server_root),
        ],
        output_root=output_root / "supervisor",
        jobs=captured,
        server_ready_file=server_root / "READY.json",
        server_ready_timeout_seconds=None,
        # Three cleanup attempts can each spend 10s inspecting, 45s stopping,
        # and 10s verifying. This is shutdown grace, never a solver deadline.
        server_stop_timeout_seconds=240,
        server_shutdown_file=server_root / "STOPPED.json",
        poll_interval_seconds=0.1,
    )
