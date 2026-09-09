import copy
import hashlib
import json

import pytest
from scripts.opencode_owned_tail_runtime import build_owned_tail_supervisor
from scripts.run_opencode_owned_server import fingerprint


def inputs(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    challenge = {"task-a": {"train": [{"input": [[1]], "output": [[2]]}], "test": [{"input": [[3]]}]}}
    raw = json.dumps(challenge).encode()
    (bundle / "challenges.json").write_bytes(raw)
    (bundle / "empty_baseline.json").write_text(
        json.dumps(
            {
                "task-a": [{"attempt_1": [[0]], "attempt_2": [[0]]}],
            }
        )
    )
    digest = hashlib.sha256(raw).hexdigest()
    server = {
        "model_id": "qwen38-nvfp4",
        "root_context_size": 65536,
        "root_output_limit": 32768,
        "server_context_limit": 262144,
        "kv_cache_bytes": 40 * 1024**3,
        "max_num_seqs": 15,
        "model_port": 8124,
    }
    spec = tmp_path / "SERVER_SPEC.json"
    spec.write_text(json.dumps(server))
    primary = {"arm": "rlm", "run_id": "trial-primary", "vision": False, "seed": 20260910}
    alternative = {
        "arm": "text",
        "run_id": "trial-summary",
        "vision": False,
        "seed": 20260910,
        "compaction_policy": "qwen27_nonthinking_matched",
    }
    tail = {
        "schema": "opencode-tail-backfill-plan-v1",
        "run_id": "trial",
        "seed": 20260910,
        **server,
        "shared_task_slots": 15,
        "concurrency": 15,
        "server_fingerprint": fingerprint(server),
        "query_outputs_on_remote": False,
        "query_solution_file_read": False,
        "panel": {
            "task_ids": ["task-a"],
            "task_count": 1,
            "challenge_sha256": digest,
            "panel_manifest_sha256": "b" * 64,
        },
        "scheduling": {
            "admission_order": "primary_then_backfill",
            "lease_policy": "whole_task_lease_until_checkpoint_v1",
        },
        "primary": primary,
        "backfill": alternative,
    }
    base = {
        **server,
        "concurrency": 15,
        "seed": 20260910,
        "public_eval_comparison": True,
        "query_outputs_on_remote": False,
        "python": "/python",
        "opencode": "/opencode",
        "capture_port": 8125,
        "task_ids": ["task-a"],
        "task_count": 1,
        "query_count": 1,
        "challenge_sha256": digest,
        "arms": [{"name": "rlm", "policy": "rlm", "vision": False}],
    }
    alt = copy.deepcopy(base)
    alt.update(public_eval_comparison=False, public_eval_single_arm=True)
    alt["arms"] = [
        {"name": "text", "policy": "rlm", "vision": False, "compaction_policy": "qwen27_nonthinking_matched"}
    ]
    return dict(
        tail_plan=tail,
        generation_plans={"primary": base, "backfill": alt},
        server_spec_path=spec,
        bundle=bundle,
        output_root=tmp_path / "output",
    )


def test_assembly_owns_capture_and_shutdown_without_launching(tmp_path):
    args = inputs(tmp_path)
    supervisor = build_owned_tail_supervisor(**args)
    assert not args["output_root"].exists()
    assert supervisor.capacity == 15
    assert len(supervisor.jobs) == 2
    assert supervisor.server_ready_timeout_seconds is None
    assert supervisor.server_stop_timeout_seconds >= 240
    assert supervisor.server_shutdown_file.name == "STOPPED.json"
    for job in supervisor.jobs:
        assert job.capture_drain_file is not None
        assert not job.proxy_argv
        assert "opencode_captured_task.py" in job.argv[1]
        assert "--drain-timeout-seconds" not in job.argv
        assert job.argv[job.argv.index("--concurrency") + 1] == "1"
        assert job.argv[job.argv.index("--output-limit") + 1] == "32768"


def test_query_answer_cannot_enter_generation_even_with_updated_hash(tmp_path):
    args = inputs(tmp_path)
    path = args["bundle"] / "challenges.json"
    challenge = json.loads(path.read_text())
    challenge["task-a"]["test"][0]["output"] = [[4]]
    raw = json.dumps(challenge).encode()
    path.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    args["tail_plan"]["panel"]["challenge_sha256"] = digest
    for plan in args["generation_plans"].values():
        plan["challenge_sha256"] = digest
    with pytest.raises(ValueError, match="input only"):
        build_owned_tail_supervisor(**args)
    assert not args["output_root"].exists()


@pytest.mark.parametrize("change", ["server", "policy", "panel", "seed"])
def test_incompatible_bindings_rejected_before_launch(tmp_path, change):
    args = inputs(tmp_path)
    if change == "server":
        server = json.loads(args["server_spec_path"].read_text())
        server["model_port"] += 1
        args["server_spec_path"].write_text(json.dumps(server))
    elif change == "policy":
        args["generation_plans"]["backfill"]["arms"][0]["compaction_policy"] = "default"
    elif change == "panel":
        args["tail_plan"]["panel"]["task_ids"] = ["task-b"]
    else:
        args["generation_plans"]["backfill"]["seed"] += 1
    with pytest.raises(ValueError):
        build_owned_tail_supervisor(**args)
    assert not args["output_root"].exists()
