from __future__ import annotations

import json
from pathlib import Path

from scripts.audit_opencode_sandbox_run import audit_tool_traces, audit_workspaces


def test_tool_audit_rejects_prompt_test_grid_in_completed_call() -> None:
    task_id = "toolgrid"
    test_grid = [[3, 4], [5, 6]]
    records = [
        {
            "task_id": task_id,
            "settings": {
                "prompt_only_test_inputs": True,
                "sandboxed": True,
                "sandbox_network_mode": "isolated",
            },
            "stages": [
                {
                    "name": "solver",
                    "tool_trace": [
                        {
                            "call_id": "call-1",
                            "name": "bash",
                            "arguments": {
                                "command": "python3 -c 'grid=[[3,4],[5,6]]'"
                            },
                            "status": "completed",
                            "output": "",
                        }
                    ],
                }
            ],
        }
    ]

    report = audit_tool_traces(
        records,
        challenges={task_id: {"test": [{"input": test_grid}]}},
    )

    assert report["successful_forbidden_count"] == 1
    assert report["attempts"][0]["reasons"] == [
        "prompt_test_input_in_tool_call"
    ]


def test_tool_audit_allows_absolute_path_inside_own_isolated_scratch() -> None:
    task_id = "abc123"
    records = [
        {
            "task_id": task_id,
            "settings": {"sandboxed": True, "sandbox_network_mode": "isolated"},
            "stages": [
                {
                    "name": "solver",
                    "tool_trace": [
                        {
                            "call_id": "call-own-scratch",
                            "name": "read",
                            "arguments": {
                                "filePath": (
                                    "/workspace/eval_out/run/experiment/abc123/"
                                    "scratch/scratch_abc123/solver.py"
                                )
                            },
                            "status": "completed",
                            "output": "solver source",
                        }
                    ],
                }
            ],
        }
    ]

    report = audit_tool_traces(records)

    assert report["access_attempt_count"] == 0
    assert report["successful_forbidden_count"] == 0


def test_tool_audit_rejects_artifact_or_cross_task_scratch_paths() -> None:
    task_id = "abc123"
    calls = [
        {
            "call_id": "call-cross-task",
            "name": "read",
            "arguments": {
                "filePath": (
                    "/workspace/eval_out/run/experiment/def456/"
                    "scratch/scratch_def456/solver.py"
                )
            },
            "status": "completed",
            "output": "other solver",
        },
        {
            "call_id": "call-submission",
            "name": "read",
            "arguments": {
                "filePath": (
                    "/workspace/eval_out/run/experiment/abc123/"
                    "scratch/scratch_abc123/submission.json"
                )
            },
            "status": "completed",
            "output": "predictions",
        },
    ]
    records = [
        {
            "task_id": task_id,
            "settings": {"sandboxed": False, "sandbox_network_mode": "landlock"},
            "stages": [{"name": "solver", "tool_trace": calls}],
        }
    ]

    report = audit_tool_traces(records)

    assert report["successful_forbidden_count"] == 2


def test_tool_audit_scopes_duplicate_call_ids_to_task_and_stage() -> None:
    def record(task_id: str, stages: list[dict]) -> dict:
        return {
            "task_id": task_id,
            "settings": {"sandboxed": False, "sandbox_network_mode": "host"},
            "stages": stages,
        }

    call = {
        "call_id": "literal-replay-1",
        "name": "read",
        "arguments": {"filePath": "solver.py"},
        "status": "completed",
        "output": "solver",
    }
    report = audit_tool_traces(
        [
            record("task-a", [{"name": "solver", "tool_trace": [call]}]),
            record(
                "task-a",
                [
                    {"name": "solver", "tool_trace": [call]},
                    {"name": "rescue", "tool_trace": [call]},
                ],
            ),
            record("task-b", [{"name": "solver", "tool_trace": [call]}]),
        ]
    )

    # The repeated task-a/solver trace is one logical call, but the same ID in
    # another stage or task is a distinct call and must remain auditable.
    assert report["unique_tool_calls"] == 3
    assert report["tool_counts"] == {"read": 3}


def test_tool_audit_detects_shell_network_command_inside_heredoc() -> None:
    command = """bash <<'EOF'
curl https://example.com
EOF"""
    report = audit_tool_traces(
        [
            {
                "task_id": "heredoc-network",
                "settings": {"sandboxed": False, "sandbox_network_mode": "host"},
                "stages": [
                    {
                        "name": "solver",
                        "tool_trace": [
                            {
                                "call_id": "network-1",
                                "name": "bash",
                                "arguments": {"command": command},
                                "status": "completed",
                                "output": "",
                            }
                        ],
                    }
                ],
            }
        ]
    )

    assert report["successful_forbidden_count"] == 1
    assert report["attempts"][0]["reasons"] == ["external_network"]


def test_tool_audit_does_not_deduplicate_replayed_call_ids_across_tasks() -> None:
    records = [
        {
            "task_id": "task-a",
            "settings": {"sandboxed": False, "sandbox_network_mode": "host"},
            "stages": [
                {
                    "name": "solver",
                    "tool_trace": [
                        {
                            "call_id": "literal-replay-1",
                            "name": "read",
                            "arguments": {
                                "filePath": "/workspace/run/scratch/scratch_task-a/solver.py"
                            },
                            "status": "completed",
                            "output": "solver source",
                        }
                    ],
                }
            ],
        },
        {
            "task_id": "task-b",
            "settings": {"sandboxed": False, "sandbox_network_mode": "host"},
            "stages": [
                {
                    "name": "runtime_recovery",
                    "tool_trace": [
                        {
                            "call_id": "literal-replay-1",
                            "name": "read",
                            "arguments": {
                                "filePath": "/kaggle/input/arc/evaluation_solutions.json"
                            },
                            "status": "completed",
                            "output": "forbidden labels",
                        }
                    ],
                }
            ],
        },
    ]

    report = audit_tool_traces(records)

    assert report["unique_tool_calls"] == 2
    assert report["successful_forbidden_count"] == 1
    assert report["attempts"][0]["task_id"] == "task-b"


def test_audit_workspaces_finds_grouped_nested_scratch(tmp_path: Path) -> None:
    task_id = "abc123"
    workspace = tmp_path / "experiment" / task_id / "scratch" / f"scratch_{task_id}"
    workspace.mkdir(parents=True)
    task = {
        "train": [{"input": [[1]], "output": [[2]]}],
        "test": [{"input": [[3]]}],
    }
    (workspace / "arc_data.json").write_text(
        json.dumps(
            {
                "train": task["train"],
                "test_inputs": [[[3]]],
            }
        )
    )
    records = [
        {
            "task_id": task_id,
            "audit": {"workspace_preflight": {"passed": True}},
        }
    ]

    report = audit_workspaces(
        records=records,
        challenges={task_id: task},
        scratch_root=tmp_path,
    )

    assert report["checked_workspace_count"] == 1
    assert report["recorded_preflight_count"] == 1
    assert report["prompt_only_workspace_count"] == 0
    assert report["issue_count"] == 0


def test_audit_workspaces_accepts_prompt_only_train_projection(tmp_path: Path) -> None:
    task_id = "promptonly"
    workspace = tmp_path / "experiment" / task_id / "scratch" / f"scratch_{task_id}"
    workspace.mkdir(parents=True)
    task = {
        "train": [{"input": [[1]], "output": [[2]]}],
        "test": [{"input": [[3]]}],
    }
    (workspace / "arc_data.json").write_text(json.dumps({"train": task["train"]}))
    records = [
        {
            "task_id": task_id,
            "settings": {"prompt_only_test_inputs": True},
            "audit": {"workspace_preflight": {"passed": True}},
        }
    ]

    report = audit_workspaces(
        records=records,
        challenges={task_id: task},
        scratch_root=tmp_path,
    )

    assert report["checked_workspace_count"] == 1
    assert report["prompt_only_workspace_count"] == 1
    assert report["issue_count"] == 0


def test_audit_workspaces_uses_run_prompt_only_default_for_synthesized_error(
    tmp_path: Path,
) -> None:
    task_id = "timeout"
    workspace = tmp_path / f"scratch_{task_id}"
    workspace.mkdir()
    task = {
        "train": [{"input": [[1]], "output": [[2]]}],
        "test": [{"input": [[3]]}],
    }
    (workspace / "arc_data.json").write_text(json.dumps({"train": task["train"]}))
    records = [{"task_id": task_id, "error": "worker timed out", "audit": {}}]

    report = audit_workspaces(
        records=records,
        challenges={task_id: task},
        scratch_root=tmp_path,
        default_prompt_only_test_inputs=True,
    )

    assert report["checked_workspace_count"] == 1
    assert report["prompt_only_workspace_count"] == 1
    assert report["recorded_preflight_count"] == 0
    assert report["issue_count"] == 0


def test_audit_workspaces_skips_pending_workspace_without_records(
    tmp_path: Path,
) -> None:
    completed_id = "completed"
    pending_id = "pending"
    task = {
        "train": [{"input": [[1]], "output": [[2]]}],
        "test": [{"input": [[3]]}],
    }
    completed = tmp_path / f"scratch_{completed_id}"
    pending = tmp_path / f"scratch_{pending_id}"
    completed.mkdir()
    pending.mkdir()
    (completed / "arc_data.json").write_text(json.dumps({"train": task["train"]}))
    # Queue initialization can create this label-free, non-prompt-only layout
    # before a pending task ever starts.
    (pending / "arc_data.json").write_text(
        json.dumps({"train": task["train"], "test_inputs": [[[3]]]})
    )
    records = [
        {
            "task_id": completed_id,
            "settings": {"prompt_only_test_inputs": True},
            "audit": {"workspace_preflight": {"passed": True}},
        }
    ]

    report = audit_workspaces(
        records=records,
        challenges={completed_id: task, pending_id: task},
        scratch_root=tmp_path,
    )

    assert report["checked_workspace_count"] == 1
    assert report["skipped_unrecorded_workspace_task_ids"] == [pending_id]
    assert report["issue_count"] == 0


def test_audit_workspaces_rejects_test_inputs_in_prompt_only_workspace(
    tmp_path: Path,
) -> None:
    task_id = "leakedtest"
    workspace = tmp_path / f"scratch_{task_id}"
    workspace.mkdir()
    task = {
        "train": [{"input": [[1]], "output": [[2]]}],
        "test": [{"input": [[3]]}],
    }
    (workspace / "arc_data.json").write_text(
        json.dumps({"train": task["train"], "test_inputs": [[[3]]]})
    )
    records = [
        {
            "task_id": task_id,
            "settings": {"prompt_only_test_inputs": True},
            "audit": {"workspace_preflight": {"passed": True}},
        }
    ]

    report = audit_workspaces(
        records=records,
        challenges={task_id: task},
        scratch_root=tmp_path,
    )

    assert report["issue_count"] == 1
    assert report["issues"][0]["kind"] == "arc_data_not_train_only_projection"


def test_audit_workspaces_rejects_prompt_test_grid_copied_to_agent_file(
    tmp_path: Path,
) -> None:
    task_id = "copiedgrid"
    workspace = tmp_path / f"scratch_{task_id}"
    workspace.mkdir()
    test_grid = [[3, 4, 5], [6, 7, 8]]
    task = {
        "train": [{"input": [[1]], "output": [[2]]}],
        "test": [{"input": test_grid}],
    }
    (workspace / "arc_data.json").write_text(json.dumps({"train": task["train"]}))
    (workspace / "probe.py").write_text(
        "candidate = " + repr(test_grid) + "\n"
    )
    records = [
        {
            "task_id": task_id,
            "settings": {"prompt_only_test_inputs": True},
            "audit": {"workspace_preflight": {"passed": True}},
        }
    ]

    report = audit_workspaces(
        records=records,
        challenges={task_id: task},
        scratch_root=tmp_path,
    )

    assert report["issue_count"] == 1
    assert report["issues"][0]["kind"] == "prompt_test_input_copied_to_workspace"
    assert report["issues"][0]["occurrences"] == [
        {"test_index": 0, "path": "probe.py"}
    ]


def test_audit_workspaces_scans_writable_agent_cache_roots(tmp_path: Path) -> None:
    task_id = "cachegrid"
    workspace = tmp_path / f"scratch_{task_id}"
    workspace.mkdir(parents=True)
    test_grid = [[3, 4], [5, 6]]
    task = {
        "train": [{"input": [[1]], "output": [[2]]}],
        "test": [{"input": test_grid}],
    }
    (workspace / "arc_data.json").write_text(json.dumps({"train": task["train"]}))
    for root in (".cache", ".config", ".home", ".local", ".sandbox"):
        path = workspace / root / "probe.txt"
        path.parent.mkdir(parents=True)
        path.write_text("prompted grid=" + json.dumps(test_grid))
    records = [
        {
            "task_id": task_id,
            "settings": {"prompt_only_test_inputs": True},
            "audit": {"workspace_preflight": {"passed": True}},
        }
    ]

    report = audit_workspaces(
        records=records,
        challenges={task_id: task},
        scratch_root=tmp_path,
    )

    assert report["issue_count"] == 1
    assert report["issues"][0]["kind"] == "prompt_test_input_copied_to_workspace"
    assert {row["path"] for row in report["issues"][0]["occurrences"]} == {
        ".cache/probe.txt",
        ".config/probe.txt",
        ".home/probe.txt",
        ".local/probe.txt",
        ".sandbox/probe.txt",
    }


def test_audit_workspaces_allows_benign_writable_cache_files(tmp_path: Path) -> None:
    task_id = "cacheclean"
    workspace = tmp_path / f"scratch_{task_id}"
    workspace.mkdir(parents=True)
    task = {
        "train": [{"input": [[1]], "output": [[2]]}],
        "test": [{"input": [[3]]}],
    }
    (workspace / "arc_data.json").write_text(json.dumps({"train": task["train"]}))
    for root in (".cache", ".config", ".home", ".local", ".sandbox"):
        path = workspace / root / "metadata.txt"
        path.parent.mkdir(parents=True)
        path.write_text("normal runtime metadata")
    records = [
        {
            "task_id": task_id,
            "settings": {"prompt_only_test_inputs": True},
            "audit": {"workspace_preflight": {"passed": True}},
        }
    ]

    report = audit_workspaces(
        records=records,
        challenges={task_id: task},
        scratch_root=tmp_path,
    )

    assert report["checked_workspace_count"] == 1
    assert report["issue_count"] == 0


def test_audit_workspaces_scans_agent_cache_and_home_trees_for_prompt_grid(
    tmp_path: Path,
) -> None:
    task_id = "hiddenpromptgrid"
    workspace = tmp_path / f"scratch_{task_id}"
    workspace.mkdir()
    test_grid = [[3, 4, 5], [6, 7, 8]]
    task = {
        "train": [{"input": [[1]], "output": [[2]]}],
        "test": [{"input": test_grid}],
    }
    (workspace / "arc_data.json").write_text(json.dumps({"train": task["train"]}))
    for hidden_root in (".cache", ".home"):
        hidden = workspace / hidden_root
        hidden.mkdir()
        (hidden / "copied.txt").write_text(json.dumps(test_grid))
    records = [
        {
            "task_id": task_id,
            "settings": {"prompt_only_test_inputs": True},
            "audit": {"workspace_preflight": {"passed": True}},
        }
    ]

    report = audit_workspaces(
        records=records,
        challenges={task_id: task},
        scratch_root=tmp_path,
    )

    assert report["issue_count"] == 1
    assert report["issues"][0]["kind"] == "prompt_test_input_copied_to_workspace"
    assert report["issues"][0]["occurrences"] == [
        {"test_index": 0, "path": ".cache/copied.txt"},
        {"test_index": 0, "path": ".home/copied.txt"},
    ]


def test_audit_workspaces_accepts_verified_host_generated_answers(
    tmp_path: Path,
) -> None:
    task_id = "hostanswer"
    workspace = tmp_path / f"scratch_{task_id}"
    workspace.mkdir()
    test_grid = [[3, 4, 5], [6, 7, 8]]
    task = {
        "train": [{"input": [[1]], "output": [[2]]}],
        "test": [{"input": test_grid}],
    }
    precommits = [test_grid]
    (workspace / "arc_data.json").write_text(json.dumps({"train": task["train"]}))
    (workspace / "generated_answers.json").write_text(
        json.dumps({"test_outputs": precommits}, separators=(",", ":")) + "\n"
    )
    import hashlib

    frozen_hash = hashlib.sha256(
        json.dumps(precommits, separators=(",", ":")).encode()
    ).hexdigest()
    records = [
        {
            "task_id": task_id,
            "backend": "direct-precommit-opencode-code-reconcile-task-group",
            "precommit_sha256": frozen_hash,
            "settings": {"prompt_only_test_inputs": True},
            "audit": {
                "workspace_preflight": {"passed": True},
                "protocol_clean": True,
            },
        }
    ]

    report = audit_workspaces(
        records=records,
        challenges={task_id: task},
        scratch_root=tmp_path,
    )

    assert report["issue_count"] == 0


def test_audit_workspaces_rejects_mutated_host_generated_answers(
    tmp_path: Path,
) -> None:
    task_id = "mutatedanswer"
    workspace = tmp_path / f"scratch_{task_id}"
    workspace.mkdir()
    test_grid = [[3, 4, 5], [6, 7, 8]]
    task = {
        "train": [{"input": [[1]], "output": [[2]]}],
        "test": [{"input": test_grid}],
    }
    precommits = [test_grid]
    (workspace / "arc_data.json").write_text(json.dumps({"train": task["train"]}))
    (workspace / "generated_answers.json").write_text(
        json.dumps({"test_outputs": precommits}, separators=(",", ":")) + "\n"
    )
    import hashlib

    frozen_hash = hashlib.sha256(
        json.dumps(precommits, separators=(",", ":")).encode()
    ).hexdigest()
    records = [
        {
            "task_id": task_id,
            "backend": "direct-precommit-opencode-code-reconcile-task-group",
            "precommit_sha256": frozen_hash,
            "settings": {"prompt_only_test_inputs": True},
            "audit": {
                "workspace_preflight": {"passed": True},
                "protocol_clean": False,
                "generated_answers_modified_after_freeze": True,
            },
        }
    ]

    report = audit_workspaces(
        records=records,
        challenges={task_id: task},
        scratch_root=tmp_path,
    )

    assert report["issue_count"] == 1
    assert report["issues"][0]["kind"] == "prompt_test_input_copied_to_workspace"
