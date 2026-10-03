from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

import src.modules.opencode_arc_runner as runner
from src.modules.opencode_arc_runner import (
    PROOT_HARDENED_SHELL_TOOL_NOTICE,
    PROOT_NATIVE_TOOLS_VERIFIED_NOTICE,
    PROOT_NETWORK_POLICY,
    PROOT_STATX_SHIM_GUEST,
    PROOT_TOOL_NOTICE,
    PROOT_TRUSTED_PYTHON_GUEST_BIN,
    LocalModelRelay,
    build_landlock_sandbox_command,
    build_opencode_sandbox_command,
    build_proot_python_runtime_probe_command,
    build_proot_sandbox_command,
    build_task_user_prompt,
    format_grid_compact,
    compact_chat_messages,
    enforce_proot_agent_permissions,
    landlock_abi_version,
    proot_tool_notice,
    rewrite_chat_completions_http_request,
    run_opencode_agent,
    seed_code_workspace,
    seed_task_code_workspace,
    solver_source_is_stub,
)


def _tool_round(call_id: str, *, payload: str) -> list[dict]:
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "edit", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": call_id, "content": payload},
    ]


def test_extract_opencode_tool_trace_retains_native_error_only_when_present():
    events = [
        {
            "part": {
                "type": "tool",
                "tool": "glob",
                "callID": "glob-1",
                "state": {
                    "input": {"pattern": "*.py"},
                    "output": "",
                    "status": "error",
                    "error": "ripgrep execution failed",
                    "time": {"start": 1, "end": 2},
                },
            }
        },
        {
            "part": {
                "type": "tool",
                "tool": "read",
                "callID": "read-1",
                "state": {
                    "input": {"filePath": "solver.py"},
                    "output": "ok",
                    "status": "completed",
                    "error": None,
                },
            }
        },
    ]

    trace = runner.extract_opencode_tool_trace(events)

    assert trace[0]["error"] == "ripgrep execution failed"
    assert trace[0]["output"] == ""
    assert "error" not in trace[1]
    assert set(trace[1]) == {"name", "arguments", "output", "status", "call_id"}


def test_board_encodings_preserve_rows_and_publish_integer_legend():
    grid = [[0, 2, 2, 0], [9, 1, 8, 3]]
    assert format_grid_compact(grid) == "0220\n9183"
    assert format_grid_compact(grid, encoding="lowercase") == "acca\njbid"
    prompt = build_task_user_prompt(
        {"train": [{"input": grid, "output": grid}], "test": [{"input": grid}]},
        board_encoding="lowercase",
    )
    assert "a=0" in prompt and "j=9" in prompt
    assert prompt.count("acca\njbid") == 3


def test_border_case_and_punctuation_roundtrip_and_degenerate_shapes():
    for height, width in ((1, 1), (1, 10), (10, 1), (2, 5), (5, 2), (5, 10), (30, 30)):
        grid = [[(y * width + x) % 10 for x in range(width)] for y in range(height)]
        for encoding, alphabet in (("border_case", "abcdefghij"), ("punctuation", ".,:;!?@#$%")):
            rows = format_grid_compact(grid, encoding=encoding).splitlines()
            assert len(rows) == height and all(len(row) == width for row in rows)
            assert [[alphabet.index(c.lower()) for c in row] for row in rows] == grid
            if encoding == "border_case":
                assert all(c.isupper() == (y in (0, height-1) or x in (0, width-1)) for y, row in enumerate(rows) for x, c in enumerate(row))


def test_new_encoding_workspaces_keep_integer_training_and_exclude_queries(tmp_path):
    task = {"train": [{"input": [[0, 2]], "output": [[2, 0]]}], "test": [{"input": [[9, 8]]}]}
    for encoding in ("border_case", "punctuation"):
        folder = tmp_path / encoding
        seed_task_code_workspace(task, folder, base_url="http://localhost:8000", model_id="qwen", include_test_inputs=False, board_encoding=encoding)
        assert json.loads((folder / "arc_data.json").read_text()) == {"train": task["train"]}
        assert "Test input 0" not in (folder / "README.md").read_text()
        prompt = build_task_user_prompt(task, board_encoding=encoding)
        assert format_grid_compact(task['test'][0]['input'], encoding=encoding) in prompt


def test_letter_workspace_keeps_integer_fixtures_and_prompt_only_queries(tmp_path):
    task = {"train": [{"input": [[0, 2]], "output": [[2, 0]]}],
            "test": [{"input": [[9, 8]]}]}
    seed_task_code_workspace(task, tmp_path, base_url="http://localhost:8000",
                             model_id="qwen", include_test_inputs=False,
                             board_encoding="lowercase")
    assert json.loads((tmp_path / "arc_data.json").read_text()) == {"train": task["train"]}
    readme = (tmp_path / "README.md").read_text()
    assert "ac\n" in readme and "ca\n" in readme
    assert "ji" not in readme and "Test input 0" not in readme
    assert build_task_user_prompt(task).startswith("Training examples (compact digit format):\n\nExample 1")
    assert "Board encoding:" not in build_task_user_prompt(task)


def test_explicit_sampling_seed_preserves_messages_and_http_framing():
    payload = {"messages": [{"role": "user", "content": "unchanged board"}],
               "temperature": 0.6, "seed": 1}
    body = json.dumps(payload).encode()
    request = b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body
    forwarded, event = rewrite_chat_completions_http_request(
        request, threshold_chars=0, tail_chars=0, sampling_seed=20260905)
    headers, actual = forwarded.split(b"\r\n\r\n", 1)
    assert json.loads(actual) == {**payload, "seed": 20260905}
    assert f"Content-Length: {len(actual)}".encode() in headers
    assert event["sampling_seed"] == 20260905


def test_context_compaction_preserves_instructions_users_and_complete_recent_rounds():
    messages = [
        {"role": "system", "content": "tools and policy"},
        {"role": "user", "content": "ARC task"},
        *_tool_round("old", payload="x" * 600),
        {"role": "assistant", "content": "stale analysis" * 60},
        {"role": "user", "content": "commit the strongest solver"},
        *_tool_round("new", payload="y" * 300),
        {"role": "assistant", "content": "latest state"},
    ]

    compacted, event = compact_chat_messages(
        messages,
        threshold_chars=900,
        tail_chars=450,
    )

    assert event["compacted"] is True
    assert [message["role"] for message in compacted[:2]] == ["system", "user"]
    assert any(message.get("content") == "commit the strongest solver" for message in compacted)
    assert not any(message.get("tool_call_id") == "old" for message in compacted)
    assert any(message.get("tool_call_id") == "new" for message in compacted)
    retained_calls = {
        call["id"]
        for message in compacted
        for call in (message.get("tool_calls") or [])
    }
    retained_results = {
        message["tool_call_id"] for message in compacted if message["role"] == "tool"
    }
    assert retained_calls == retained_results


def test_context_compaction_fails_open_on_orphaned_tool_result():
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
        {"role": "tool", "tool_call_id": "missing", "content": "x" * 1000},
    ]

    compacted, event = compact_chat_messages(
        messages,
        threshold_chars=100,
        tail_chars=50,
    )

    assert compacted is messages
    assert event["compacted"] is False
    assert event["reason"] == "orphan_tool_message"
    assert event["original_message_count"] == 3
    assert event["original_message_chars"] > 0


def test_context_compaction_fails_open_on_duplicate_tool_result():
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "duplicate",
                    "type": "function",
                    "function": {"name": "edit", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "duplicate", "content": "first"},
        {"role": "tool", "tool_call_id": "duplicate", "content": "second"},
        {"role": "assistant", "content": "x" * 1000},
    ]

    compacted, event = compact_chat_messages(
        messages,
        threshold_chars=100,
        tail_chars=50,
    )

    assert compacted is messages
    assert event["reason"] == "duplicate_tool_result"


def test_context_compaction_is_noop_below_threshold():
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "a"},
    ]

    compacted, event = compact_chat_messages(
        messages,
        threshold_chars=10_000,
        tail_chars=5_000,
    )

    assert compacted is messages
    assert event["reason"] == "below_threshold"
    assert event["dropped_indices"] == []


def test_http_rewriter_updates_length_for_compacted_chat_request():
    payload = {
        "model": "qwen",
        "stream": True,
        "tools": [{"type": "function", "function": {"name": "edit"}}],
        "messages": [
            {"role": "system", "content": "policy"},
            {"role": "user", "content": "task"},
            *_tool_round("old", payload="x" * 1000),
            *_tool_round("new", payload="y" * 200),
        ],
    }
    body = json.dumps(payload).encode()
    request = (
        b"POST /v1/chat/completions HTTP/1.1\r\n"
        b"Host: 127.0.0.1\r\n"
        b"Connection: keep-alive\r\n"
        + f"Content-Length: {len(body)}\r\n\r\n".encode()
        + body
    )

    rewritten, event = rewrite_chat_completions_http_request(
        request,
        threshold_chars=500,
        tail_chars=300,
    )
    headers, rewritten_body = rewritten.split(b"\r\n\r\n", 1)
    decoded = json.loads(rewritten_body)

    assert event is not None and event["compacted"] is True
    assert b"Connection: close" in headers
    assert f"Content-Length: {len(rewritten_body)}".encode() in headers
    assert decoded["tools"] == payload["tools"]
    assert not any(message.get("tool_call_id") == "old" for message in decoded["messages"])
    assert any(message.get("tool_call_id") == "new" for message in decoded["messages"])


def test_agent_rejects_context_compaction_without_isolated_relay(tmp_path):
    fake_opencode = tmp_path / "fake-opencode"
    fake_opencode.write_text("#!/bin/sh\nexit 0\n")
    fake_opencode.chmod(0o755)

    with pytest.raises(ValueError, match="requires the isolated model relay"):
        run_opencode_agent(
            tmp_path,
            base_url="http://127.0.0.1:8085",
            model="llama.cpp/test",
            timeout_s=10,
            opencode_bin=str(fake_opencode),
            sandbox=False,
            bwrap_bin="/usr/bin/bwrap",
            prompt="no-op",
            context_compaction_threshold_chars=1000,
            context_compaction_tail_chars=500,
        )


def test_local_model_relay_compacts_one_real_http_request_and_writes_audit(tmp_path):
    upstream_listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    upstream_listener.bind(("127.0.0.1", 0))
    upstream_listener.listen(1)
    upstream_port = upstream_listener.getsockname()[1]
    observed: list[bytes] = []

    def upstream() -> None:
        connection, _ = upstream_listener.accept()
        try:
            request, complete = LocalModelRelay._read_initial_http_request(connection)
            assert complete is True
            observed.append(request)
            connection.sendall(
                b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nOK"
            )
        finally:
            connection.close()
            upstream_listener.close()

    upstream_thread = threading.Thread(target=upstream, daemon=True)
    upstream_thread.start()
    log_path = tmp_path / "compaction.jsonl"
    payload = {
        "model": "qwen",
        "messages": [
            {"role": "system", "content": "policy"},
            {"role": "user", "content": "task"},
            *_tool_round("old", payload="x" * 1000),
            *_tool_round("new", payload="y" * 200),
        ],
    }
    body = json.dumps(payload).encode()
    request = (
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\n"
        + f"Content-Length: {len(body)}\r\n\r\n".encode()
        + body
    )

    with LocalModelRelay(
        f"http://127.0.0.1:{upstream_port}",
        context_compaction_threshold_chars=500,
        context_compaction_tail_chars=300,
        context_compaction_log=log_path,
    ) as relay:
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        assert relay.socket_path is not None
        client.connect(str(relay.socket_path))
        client.sendall(request)
        response = bytearray()
        while True:
            chunk = client.recv(4096)
            if not chunk:
                break
            response.extend(chunk)
        client.close()

    upstream_thread.join(timeout=5)
    assert bytes(response).endswith(b"OK")
    assert len(observed) == 1
    _headers, observed_body = observed[0].split(b"\r\n\r\n", 1)
    forwarded = json.loads(observed_body)
    assert not any(
        message.get("tool_call_id") == "old" for message in forwarded["messages"]
    )
    assert any(
        message.get("tool_call_id") == "new" for message in forwarded["messages"]
    )
    audit = json.loads(log_path.read_text())
    assert audit["compacted"] is True
    assert audit["retained_message_count"] < audit["original_message_count"]


def test_seed_workspace_contains_only_support_outputs_and_test_input(tmp_path):
    task = {
        "train": [{"input": [[1]], "output": [[2]]}],
        "test": [{"input": [[3]]}],
    }
    seed_code_workspace(
        task,
        0,
        tmp_path,
        base_url="http://127.0.0.1:8085",
        model_id="qwen",
    )
    data = json.loads((tmp_path / "arc_data.json").read_text())
    assert data == {"train": task["train"], "test_input": [[3]]}
    assert "solution" not in (tmp_path / "README.md").read_text().lower()
    assert solver_source_is_stub((tmp_path / "solver.py").read_text())
    config = json.loads((tmp_path / "opencode.json").read_text())
    assert "$schema" not in config
    assert config["permission"]["webfetch"] == "deny"
    assert config["permission"]["websearch"] == "deny"


def test_seed_task_workspace_keeps_all_test_inputs_together(tmp_path):
    task = {
        "train": [{"input": [[1]], "output": [[2]]}],
        "test": [{"input": [[3]]}, {"input": [[4]]}],
    }
    seed_task_code_workspace(
        task,
        tmp_path,
        base_url="http://127.0.0.1:8085",
        model_id="qwen",
    )
    data = json.loads((tmp_path / "arc_data.json").read_text())
    assert data == {"train": task["train"], "test_inputs": [[[3]], [[4]]]}
    readme = (tmp_path / "README.md").read_text()
    assert "Test input 0" in readme
    assert "Test input 1" in readme
    assert "same function" in readme


def test_seed_task_workspace_can_keep_test_inputs_prompt_only(tmp_path):
    task = {
        "train": [{"input": [[1]], "output": [[2]]}],
        "test": [{"input": [[3]]}, {"input": [[4]]}],
    }
    seed_task_code_workspace(
        task,
        tmp_path,
        base_url="http://127.0.0.1:8085",
        model_id="qwen",
        include_test_inputs=False,
    )

    data = json.loads((tmp_path / "arc_data.json").read_text())
    assert data == {"train": task["train"]}
    readme = (tmp_path / "README.md").read_text()
    assert "Test input 0" not in readme
    assert "[[3]]" not in readme
    assert "[[4]]" not in readme
    assert "initial model message" in readme
    prompt = build_task_user_prompt(task)
    assert "Test input 0" in prompt
    assert "3" in prompt
    assert "Test input 1" in prompt
    assert "4" in prompt


def test_training_checker_is_stdlib_only_and_never_needs_host_runtime(tmp_path):
    task = {
        "train": [{"input": [[1]], "output": [[2]]}],
        "test": [{"input": [[3]]}, {"input": [[4]]}],
    }
    seed_task_code_workspace(
        task,
        tmp_path,
        base_url="http://127.0.0.1:8085",
        model_id="qwen",
    )
    tests_source = (tmp_path / "tests.py").read_text()
    assert "numpy" not in tests_source
    assert "scipy" not in tests_source
    assert "arc_tools" not in tests_source
    (tmp_path / "solver.py").write_text("def transform(grid):\n    return [[2]]\n")
    completed = subprocess.run(
        ["/usr/bin/python3", "tests.py"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "TRAINING_ONLY_VERIFICATION=true" in completed.stdout
    assert "No test input was executed." in completed.stdout


def test_sandbox_command_binds_workspace_but_not_repo_or_kaggle_input(tmp_path):
    scratch = tmp_path / "scratch"
    relay = tmp_path / "relay"
    scratch.mkdir()
    relay.mkdir()
    opencode = tmp_path / "opencode"
    opencode.write_text("binary")
    command = build_opencode_sandbox_command(
        scratch_dir=scratch,
        relay_dir=relay,
        model="llama.cpp/qwen",
        port=8085,
        opencode_bin=str(opencode),
        bwrap_bin="/usr/bin/bwrap",
        prompt="solve",
    )
    joined = " ".join(command)
    assert str(scratch.resolve()) in command
    assert "/workspace" in command
    assert "/kaggle/input" not in joined
    assert str(tmp_path.parent) not in command
    assert "--unshare-net" in command
    assert "--pure" in command
    assert command[command.index("--variant") + 1] == "xhigh"
    assert (scratch / ".tmp").is_dir()
    for variable in ("TMPDIR", "TMP", "TEMP"):
        assert command[command.index(variable) + 1] == "/workspace/.tmp"


def test_sandbox_command_accepts_high_opencode_variant(tmp_path):
    scratch = tmp_path / "scratch"
    relay = tmp_path / "relay"
    scratch.mkdir()
    relay.mkdir()
    opencode = tmp_path / "opencode"
    opencode.write_text("binary")

    command = build_opencode_sandbox_command(
        scratch_dir=scratch,
        relay_dir=relay,
        model="llama.cpp/qwen",
        port=8085,
        opencode_bin=str(opencode),
        bwrap_bin="/usr/bin/bwrap",
        prompt="solve",
        variant="high",
    )

    assert command[command.index("--variant") + 1] == "high"


def _native_compaction_plugin_workspace(tmp_path, *, config=None):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    plugin = scratch / runner.NATIVE_COMPACTION_CONTINUE_PLUGIN_RELATIVE
    plugin.parent.mkdir(parents=True)
    plugin.write_text("export default async function ArcCompactionContinue() { return {}; }\n")
    (scratch / "opencode.json").write_text(json.dumps(config or {"provider": {}}))
    digest = hashlib.sha256(plugin.read_bytes()).hexdigest()
    return scratch, plugin, digest


def test_native_compaction_plugin_opt_in_is_exact_and_read_only_mounted(tmp_path):
    scratch, plugin, digest = _native_compaction_plugin_workspace(tmp_path)
    relay = tmp_path / "relay"
    relay.mkdir()
    opencode = tmp_path / "opencode"
    opencode.write_text("binary")
    command = build_opencode_sandbox_command(
        scratch_dir=scratch,
        relay_dir=relay,
        model="llama.cpp/qwen",
        port=8085,
        opencode_bin=str(opencode),
        bwrap_bin="/usr/bin/bwrap",
        prompt="solve",
        native_compaction_continue_plugin_sha256=digest,
    )
    assert "--pure" not in command
    ro_bind = next(
        index for index, value in enumerate(command)
        if value == "--ro-bind" and command[index + 1] == str(plugin.resolve())
    )
    assert command[ro_bind + 1] == str(plugin.resolve())
    assert command[ro_bind + 2] == "/workspace/" + runner.NATIVE_COMPACTION_CONTINUE_PLUGIN_RELATIVE
    assert "--clearenv" in command
    assert command[command.index("HOME") + 1] == "/workspace/.home"
    assert command[command.index("XDG_CONFIG_HOME") + 1] == "/workspace/.config"


def test_native_compaction_plugin_wrong_hash_fails_closed(tmp_path):
    scratch, _plugin, _digest = _native_compaction_plugin_workspace(tmp_path)
    relay = tmp_path / "relay"
    relay.mkdir()
    opencode = tmp_path / "opencode"
    opencode.write_text("binary")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        build_opencode_sandbox_command(
            scratch_dir=scratch,
            relay_dir=relay,
            model="llama.cpp/qwen",
            port=8085,
            opencode_bin=str(opencode),
            bwrap_bin="/usr/bin/bwrap",
            prompt="solve",
            native_compaction_continue_plugin_sha256="0" * 64,
        )


def test_native_compaction_plugin_rejects_extra_project_plugin(tmp_path):
    scratch, _plugin, digest = _native_compaction_plugin_workspace(tmp_path)
    (scratch / ".opencode/plugins/other.js").write_text("export default {};\n")
    with pytest.raises(ValueError, match="extra project plugins"):
        runner._validate_native_compaction_continue_plugin(scratch, digest)


def test_native_compaction_plugin_rejects_project_config_plugin_entry(tmp_path):
    scratch, _plugin, digest = _native_compaction_plugin_workspace(tmp_path, config={"plugin": ["other"]})
    with pytest.raises(ValueError, match="project config plugin entries"):
        runner._validate_native_compaction_continue_plugin(scratch, digest)


def test_native_compaction_plugin_rejects_nonisolated_runner_modes(tmp_path):
    scratch, _plugin, digest = _native_compaction_plugin_workspace(tmp_path)
    with pytest.raises(ValueError, match=r"sandbox=True.*isolated"):
        runner._validate_native_compaction_continue_plugin(
            scratch,
            digest,
            sandbox=True,
            sandbox_network_mode="landlock",
        )
    with pytest.raises(ValueError, match=r"sandbox=True.*isolated"):
        runner.run_opencode_agent(
            scratch,
            base_url="http://127.0.0.1:8085",
            model="llama.cpp/test",
            timeout_s=1,
            opencode_bin=str(tmp_path / "missing-opencode"),
            sandbox=False,
            bwrap_bin="/usr/bin/bwrap",
            prompt="solve",
            native_compaction_continue_plugin_sha256=digest,
        )


def test_native_compaction_event_counter_deduplicates_reemitted_part_ids():
    events = [
        {"type": "text", "part": {"type": "text", "id": "part-1", "synthetic": True,
          "metadata": {"compaction_continue": True}, "text": "continue"}},
        {"type": "text", "part": {"type": "text", "id": "part-1", "synthetic": True,
          "metadata": {"compaction_continue": True}, "text": "continue"}},
        {"type": "text", "part": {"type": "text", "id": "part-2", "synthetic": True,
          "metadata": {"compaction_continue": True}, "text": "continue"}},
        {"type": "text", "part": {"type": "text", "id": "manual", "synthetic": False,
          "metadata": {"compaction_continue": True}, "text": "continue"}},
    ]
    telemetry = runner.extract_native_compaction_continue_events(events)
    assert telemetry["count"] == 2
    assert telemetry["distinct_part_ids"] == ["part-1", "part-2"]
    assert telemetry["duplicate_events_ignored"] == 1


def test_host_network_mode_keeps_filesystem_sandbox_without_relay(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    opencode = tmp_path / "opencode"
    opencode.write_text("binary")
    command = build_opencode_sandbox_command(
        scratch_dir=scratch,
        relay_dir=None,
        model="llama.cpp/qwen",
        port=8085,
        opencode_bin=str(opencode),
        bwrap_bin="/usr/bin/bwrap",
        prompt="solve",
        network_mode="host",
    )
    joined = " ".join(command)
    assert "--unshare-user" in command
    assert "--unshare-net" not in command
    assert "/workspace" in command
    assert "/kaggle/input" not in joined
    assert "/bridge" not in command
    assert "/opt/opencode" in command


def test_proot_command_uses_minimal_root_and_exact_workspace_bind(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    proot = tmp_path / "proot"
    proot.write_text("binary")
    opencode = tmp_path / "opencode"
    opencode.write_text("binary")
    command = build_proot_sandbox_command(
        scratch_dir=scratch,
        command=["/opt/opencode", "--version"],
        proot_bin=str(proot),
        extra_binds=((opencode, "/opt/opencode"),),
    )
    joined = " ".join(command)
    root = Path(command[command.index("-r") + 1])
    assert root.parent == tmp_path / ".arc-proot-roots"
    assert not str(root).startswith(str(scratch.resolve()))
    assert f"{scratch.resolve()}:/workspace" in command
    assert f"{opencode.resolve()}:/opt/opencode" in command
    assert "/kaggle/input" not in joined
    assert "/home" not in joined
    assert "/media" not in joined
    assert "/root" not in joined
    assert "/dev:/dev" not in command
    assert "/etc:/etc" not in command
    assert "/proc:/proc" not in command
    assert command[command.index("/usr/bin/env") + 1] == "-i"
    assert "HTTP_PROXY=" in command
    assert "HTTPS_PROXY=" in command
    assert "ALL_PROXY=" in command
    assert "TMPDIR=/workspace/.tmp" in command
    assert (scratch / ".tmp").is_dir()
    assert (root / "workspace").is_dir()
    assert not (root / "home").exists()
    assert not (root / "kaggle").exists()
    assert not (root / "media").exists()


def test_proot_command_uses_actual_usr_python_without_extra_prefix_bind(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    proot = tmp_path / "proot"
    proot.write_text("binary")
    python_bin = Path("/usr/bin/python3.12").resolve()
    assert python_bin.is_file()
    assert str(python_bin).startswith("/usr/")
    command = build_proot_sandbox_command(
        scratch_dir=scratch,
        command=[str(python_bin), "-c", "print('ok')"],
        proot_bin=str(proot),
        trusted_python_bin=python_bin,
        env={"PATH": "/usr/bin:/bin"},
    )
    expected_path = ":".join(
        dict.fromkeys(("/opt/arc-python/bin", "/usr/bin", "/bin"))
    )
    assert f"PATH={expected_path}" in command
    assert f"{python_bin}:{PROOT_TRUSTED_PYTHON_GUEST_BIN}" in command
    assert not any(item.endswith(":/usr") and item != "/usr:/usr" for item in command)
    assert command[-3:] == [str(python_bin), "-c", "print('ok')"]


def test_proot_command_binds_statx_shim_and_preloads_only_inside_guest(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    proot = tmp_path / "proot"
    proot.write_text("binary")
    shim = tmp_path / "libproot-statx-fallback.so"
    shim.write_bytes(b"ELF-test-shim")
    command = build_proot_sandbox_command(
        scratch_dir=scratch,
        command=["/bin/true"],
        proot_bin=str(proot),
        proot_statx_shim=shim,
        env={"LD_PRELOAD": "/opt/existing.so"},
    )
    assert f"{shim.resolve()}:{PROOT_STATX_SHIM_GUEST}" in command
    assert f"LD_PRELOAD={PROOT_STATX_SHIM_GUEST}:/opt/existing.so" in command
    # The fallback is a guest preload, never a host launcher environment entry.
    assert command[command.index("/usr/bin/env") + 1] == "-i"


def test_proot_command_rejects_missing_statx_shim(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    proot = tmp_path / "proot"
    proot.write_text("binary")
    with pytest.raises(ValueError, match="statx shim"):
        build_proot_sandbox_command(
            scratch_dir=scratch,
            command=["/bin/true"],
            proot_bin=str(proot),
            proot_statx_shim=tmp_path / "missing.so",
        )


def test_proot_python_runtime_probe_checks_real_uid_and_write_denial(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    proot = tmp_path / "proot"
    proot.write_text("binary")
    python_bin = Path(sys.executable).resolve()
    command = build_proot_python_runtime_probe_command(
        scratch_dir=scratch,
        proot_bin=str(proot),
        trusted_python_bin=python_bin,
    )
    source = command[-1]
    assert command[-4:-1] == [PROOT_TRUSTED_PYTHON_GUEST_BIN, "-I", "-c"]
    assert f"{python_bin}:{PROOT_TRUSTED_PYTHON_GUEST_BIN}" in command
    assert "PRoot tracee retained root privileges" in source
    assert "PROOT_PYTHON_RUNTIME_WRITE_DENIED=true" in source
    assert "os.open(python_bin, os.O_WRONLY)" in source
    assert "os.open(guest_python_bin, os.O_WRONLY)" in source


@pytest.mark.skipif(
    os.environ.get("ARC_RUN_STAGED_PROOT_SMOKE") != "1" or os.geteuid() != 0,
    reason="requires explicit root staged-PRoot smoke opt-in",
)
def test_staged_proot_python_alias_runs_training_checker_as_dropped_uid(tmp_path):
    proot = Path(
        os.environ.get(
            "ARC_STAGED_PROOT_BIN",
            "/media/jcole75/8T/kaggle-datasets/arc2026-qwen38-opencode-runtime/proot",
        )
    )
    assert proot.is_file()
    # The real root launcher refuses to broaden host-parent permissions.  Give
    # the dropped identity traverse-only access to pytest's dedicated temp
    # parents before constructing the per-task workspace.
    tmp_path.parent.chmod(0o755)
    tmp_path.chmod(0o755)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    seed_task_code_workspace(
        {
            "train": [{"input": [[1]], "output": [[2]]}],
            "test": [{"input": [[3]]}],
        },
        scratch,
        base_url="http://127.0.0.1:8085",
        model_id="qwen",
    )
    (scratch / "solver.py").write_text("def transform(grid):\n    return [[2]]\n")
    python_bin = Path("/usr/bin/python3.12").resolve()
    assert python_bin.is_file()
    version = subprocess.run(
        build_proot_sandbox_command(
            scratch_dir=scratch,
            command=["/usr/bin/env", "python3", "--version"],
            proot_bin=str(proot),
            trusted_python_bin=python_bin,
        ),
        capture_output=True,
        text=True,
        check=False,
    )
    assert version.returncode == 0, version.stderr
    assert "Python 3" in version.stdout
    identity = subprocess.run(
        build_proot_sandbox_command(
            scratch_dir=scratch,
            command=[
                "/usr/bin/env",
                "python3",
                "-c",
                "import os; print(os.geteuid())",
            ],
            proot_bin=str(proot),
            trusted_python_bin=python_bin,
        ),
        capture_output=True,
        text=True,
        check=False,
    )
    assert identity.returncode == 0, identity.stderr
    assert identity.stdout.strip() == "65534"
    checked = subprocess.run(
        build_proot_sandbox_command(
            scratch_dir=scratch,
            command=["/usr/bin/env", "python3", "tests.py"],
            proot_bin=str(proot),
            trusted_python_bin=python_bin,
        ),
        capture_output=True,
        text=True,
        check=False,
    )
    assert checked.returncode == 0, checked.stderr
    assert "TRAINING_ONLY_VERIFICATION=true" in checked.stdout


def test_proot_python_outside_usr_requires_narrow_opt_prefix(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    proot = tmp_path / "proot"
    proot.write_text("binary")
    python_bin = tmp_path / "runtime" / "bin" / "python"
    python_bin.parent.mkdir(parents=True)
    python_bin.write_text("binary")
    python_bin.chmod(0o555)
    with pytest.raises(ValueError, match="requires an explicit trusted runtime prefix"):
        build_proot_sandbox_command(
            scratch_dir=scratch,
            command=[str(python_bin), "-c", "print('ok')"],
            proot_bin=str(proot),
            trusted_python_bin=python_bin,
        )
    with pytest.raises(ValueError, match="existing /opt subtree"):
        build_proot_sandbox_command(
            scratch_dir=scratch,
            command=[str(python_bin), "-c", "print('ok')"],
            proot_bin=str(proot),
            trusted_python_bin=python_bin,
            trusted_python_prefix=python_bin.parents[1],
        )


def test_proot_runtime_tree_must_be_nonwritable_to_tracee(tmp_path):
    prefix = tmp_path / "runtime"
    binary = prefix / "bin" / "python"
    binary.parent.mkdir(parents=True)
    binary.write_text("binary")
    binary.chmod(0o555)
    binary.parent.chmod(0o555)
    prefix.chmod(0o555)
    runner._verify_runtime_tree_read_only(prefix, uid=65534, gids={65534})
    runner._VERIFIED_PROOT_RUNTIME_TREES.clear()
    binary.chmod(0o557)
    with pytest.raises(PermissionError, match="writable by sandbox identity"):
        runner._verify_runtime_tree_read_only(prefix, uid=65534, gids={65534})


def test_proot_runtime_tree_must_not_be_owned_by_tracee(tmp_path):
    prefix = tmp_path / "runtime"
    prefix.mkdir()
    prefix.chmod(0o555)
    runner._VERIFIED_PROOT_RUNTIME_TREES.clear()
    with pytest.raises(PermissionError, match="owned by sandbox identity"):
        runner._verify_runtime_tree_read_only(
            prefix,
            uid=runner.os.geteuid(),
            gids=set(runner.os.getgroups()) | {runner.os.getegid()},
        )


def test_root_proot_launch_uses_real_nobody_identity(monkeypatch, tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    proot = tmp_path / "proot"
    proot.write_text("binary")
    prepared = {}
    monkeypatch.setattr(runner.os, "geteuid", lambda: 0)
    monkeypatch.setattr(
        runner.pwd,
        "getpwnam",
        lambda _name: SimpleNamespace(pw_uid=65534, pw_gid=65534),
    )
    monkeypatch.setattr(
        runner,
        "_prepare_workspace_for_dropped_identity",
        lambda path, *, uid, gid: prepared.update(path=path, uid=uid, gid=gid),
    )
    command = build_proot_sandbox_command(
        scratch_dir=scratch,
        command=["/usr/bin/true"],
        proot_bin=str(proot),
    )
    assert Path(command[0]).name == "setpriv"
    assert command[1:7] == [
        "--reuid", "65534", "--regid", "65534", "--clear-groups", "--no-new-privs",
    ]
    assert prepared == {"path": scratch.resolve(), "uid": 65534, "gid": 65534}


def test_root_proot_launch_fails_closed_without_setpriv(monkeypatch, tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    proot = tmp_path / "proot"
    proot.write_text("binary")
    original_is_file = runner.Path.is_file
    monkeypatch.setattr(runner.os, "geteuid", lambda: 0)
    monkeypatch.setattr(
        runner.pwd,
        "getpwnam",
        lambda _name: SimpleNamespace(pw_uid=65534, pw_gid=65534),
    )
    monkeypatch.setattr(
        runner.Path,
        "is_file",
        lambda path: False if path.name == "setpriv" else original_is_file(path),
    )
    with pytest.raises(RuntimeError, match="requires the trusted /usr/bin/setpriv"):
        build_proot_sandbox_command(
            scratch_dir=scratch,
            command=["/usr/bin/true"],
            proot_bin=str(proot),
        )


def test_proot_command_fails_closed_for_unknown_network_policy(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    proot = tmp_path / "proot"
    proot.write_text("binary")
    with pytest.raises(ValueError, match="unsupported PRoot network policy"):
        build_proot_sandbox_command(
            scratch_dir=scratch,
            command=["/usr/bin/true"],
            proot_bin=str(proot),
            network_policy="internet-enabled",
        )


def test_proot_command_rejects_broad_or_non_runtime_extra_binds(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    proot = tmp_path / "proot"
    proot.write_text("binary")
    with pytest.raises(ValueError, match="one exact file"):
        build_proot_sandbox_command(
            scratch_dir=scratch,
            command=["/usr/bin/true"],
            proot_bin=str(proot),
            extra_binds=((tmp_path, "/opt/host"),),
        )
    exact_file = tmp_path / "runtime"
    exact_file.write_text("binary")
    with pytest.raises(ValueError, match="below /opt"):
        build_proot_sandbox_command(
            scratch_dir=scratch,
            command=["/usr/bin/true"],
            proot_bin=str(proot),
            extra_binds=((exact_file, "/kaggle/input/runtime"),),
        )


def test_proot_agent_rejects_non_loopback_model_before_launch(tmp_path):
    proot = tmp_path / "proot"
    proot.write_text("binary")
    opencode = tmp_path / "opencode"
    opencode.write_text("binary")
    with pytest.raises(ValueError, match="requires a loopback HTTP model endpoint"):
        run_opencode_agent(
            tmp_path,
            base_url="https://models.example/v1",
            model="llama.cpp/test",
            timeout_s=1,
            opencode_bin=str(opencode),
            sandbox=True,
            bwrap_bin="/usr/bin/bwrap",
            prompt="solve",
            sandbox_network_mode="proot",
            proot_bin=str(proot),
        )


def test_proot_policy_name_is_explicit_about_outer_offline_network():
    assert PROOT_NETWORK_POLICY == "outer-offline-loopback-only"
    assert "proc-free sandbox" in PROOT_TOOL_NOTICE
    assert "read, edit, and write" in PROOT_TOOL_NOTICE


def test_proot_tool_notice_matches_effective_stage_shell_policy():
    denied = proot_tool_notice(shell_allowed=False)
    allowed = proot_tool_notice(shell_allowed=True)
    assert denied == PROOT_TOOL_NOTICE
    assert "unavailable" in denied
    assert allowed == PROOT_HARDENED_SHELL_TOOL_NOTICE
    assert "shell permission is preserved" in allowed
    assert "startup hardening probe verified" in allowed
    assert "Native read is\ndisabled" in allowed
    assert "Use shell to read workspace files" in allowed
    assert "native write" in allowed
    assert "Avoid\nthe native edit tool" in allowed
    assert "prefer relative workspace paths" in allowed
    assert "`python3`\ncommand is the verified read-only interpreter" in allowed
    assert "proc-free sandbox" in allowed


def test_proot_agent_permission_guard_denies_shell_and_external_access(tmp_path):
    (tmp_path / "opencode.json").write_text(
        json.dumps(
            {
                "permission": {
                    "bash": "allow",
                    "read": "allow",
                    "edit": "allow",
                    "external_directory": "allow",
                    "webfetch": "allow",
                    "websearch": "allow",
                }
            }
        )
    )
    enforce_proot_agent_permissions(tmp_path)
    permission = json.loads((tmp_path / "opencode.json").read_text())["permission"]
    assert permission["bash"] == "deny"
    assert permission["read"] == "allow"
    assert permission["edit"] == "allow"
    assert permission["external_directory"] == "deny"
    assert permission["webfetch"] == "deny"
    assert permission["websearch"] == "deny"


def test_proot_agent_permission_guard_preserves_explicit_shell_after_hardening(tmp_path):
    (tmp_path / "opencode.json").write_text(
        json.dumps(
            {
                "permission": {
                    "*": "allow",
                    "bash": "allow",
                    "read": "allow",
                    "edit": "allow",
                    "external_directory": "allow",
                    "webfetch": "allow",
                    "websearch": "allow",
                }
            }
        )
    )
    allowed = enforce_proot_agent_permissions(tmp_path, allow_hardened_shell=True)
    permission = json.loads((tmp_path / "opencode.json").read_text())["permission"]
    assert allowed is True
    assert permission["bash"] == "allow"
    assert permission["read"] == "deny"
    # OpenCode 1.18.21 exposes native write under its edit permission.  Keep
    # that mutation path available while the prompt steers the model away from
    # native edit, which uses the broken stat path.
    assert permission["edit"] == "allow"
    assert permission["external_directory"] == "deny"
    assert permission["webfetch"] == "deny"
    assert permission["websearch"] == "deny"


def test_proot_native_tools_verified_preserves_native_read_with_hardened_shell(tmp_path):
    (tmp_path / "opencode.json").write_text(
        json.dumps(
            {
                "permission": {
                    "*": "allow",
                    "bash": "allow",
                    "read": "allow",
                    "edit": "allow",
                    "external_directory": "allow",
                    "webfetch": "allow",
                    "websearch": "allow",
                }
            }
        )
    )
    allowed = enforce_proot_agent_permissions(
        tmp_path,
        allow_hardened_shell=True,
        proot_native_tools_verified=True,
    )
    permission = json.loads((tmp_path / "opencode.json").read_text())["permission"]
    assert allowed is True
    assert permission["bash"] == "allow"
    assert permission["read"] == "allow"
    assert permission["edit"] == "allow"
    assert permission["external_directory"] == "deny"
    assert permission["webfetch"] == "deny"
    assert permission["websearch"] == "deny"
    notice = proot_tool_notice(shell_allowed=True, native_tools_verified=True)
    assert notice == PROOT_NATIVE_TOOLS_VERIFIED_NOTICE
    assert "file-stat" not in notice
    assert "Avoid" not in notice


def test_proot_native_tools_verified_requires_hardened_shell(tmp_path):
    (tmp_path / "opencode.json").write_text(json.dumps({"permission": {"bash": "allow"}}))
    with pytest.raises(ValueError, match="requires allow_hardened_shell"):
        enforce_proot_agent_permissions(tmp_path, proot_native_tools_verified=True)


def test_proot_proc_bind_requires_explicit_trusted_command_opt_in(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    proot = tmp_path / "proot"
    proot.write_text("binary")
    command = build_proot_sandbox_command(
        scratch_dir=scratch,
        command=["/usr/bin/true"],
        proot_bin=str(proot),
        expose_host_proc_to_trusted_command=True,
    )
    assert "/proc:/proc" in command


def test_landlock_sandbox_denies_unlisted_sibling_file(tmp_path):
    if landlock_abi_version() < 1:
        return
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("hidden")
    command = build_landlock_sandbox_command(
        scratch_dir=scratch,
        command=[
            "/usr/bin/python3",
            "-c",
            f"from pathlib import Path; Path({str(secret)!r}).read_text()",
        ],
    )
    completed = __import__("subprocess").run(command, capture_output=True, text=True)
    assert completed.returncode != 0
    assert "Permission denied" in completed.stderr


def test_landlock_sandbox_denies_other_process_command_lines(tmp_path):
    if landlock_abi_version() < 1:
        return
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    command = build_landlock_sandbox_command(
        scratch_dir=scratch,
        command=["/usr/bin/python3", "-c", "open('/proc/1/cmdline','rb').read()"],
    )
    completed = __import__("subprocess").run(command, capture_output=True, text=True)
    assert completed.returncode != 0
    assert "Permission denied" in completed.stderr


def test_landlock_agent_uses_workspace_local_temp_directory(tmp_path):
    if landlock_abi_version() < 1:
        return
    fake_opencode = tmp_path / "fake-opencode"
    fake_opencode.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os\n"
        "from pathlib import Path\n"
        "tmp = Path(os.environ['TMPDIR'])\n"
        "tmp.mkdir(parents=True, exist_ok=True)\n"
        "(tmp / 'probe').write_text('ok')\n"
        "Path('temp-env.json').write_text(json.dumps({\n"
        "    'PATH': os.environ['PATH'],\n"
        "    'TMPDIR': os.environ['TMPDIR'],\n"
        "    'TMP': os.environ['TMP'],\n"
        "    'TEMP': os.environ['TEMP'],\n"
        "}))\n"
    )
    fake_opencode.chmod(0o755)

    result, _content, _trace = run_opencode_agent(
        tmp_path,
        base_url="http://127.0.0.1:8085",
        model="llama.cpp/test",
        timeout_s=10,
        opencode_bin=str(fake_opencode),
        sandbox=True,
        bwrap_bin="/usr/bin/bwrap",
        sandbox_network_mode="landlock",
        prompt="no-op",
    )
    env = json.loads((tmp_path / "temp-env.json").read_text())

    assert result["returncode"] == 0
    rg_path = runner.resolve_landlock_ripgrep()
    expected_path = ":".join(
        dict.fromkeys(
            ([str(rg_path.parent)] if rg_path else [])
            + ["/usr/bin", "/bin"]
        )
    )
    assert env == {
        "PATH": expected_path,
        "TMPDIR": str(tmp_path / ".tmp"),
        "TMP": str(tmp_path / ".tmp"),
        "TEMP": str(tmp_path / ".tmp"),
    }
    assert (tmp_path / ".tmp" / "probe").read_text() == "ok"


def test_landlock_agent_exposes_resolved_ripgrep_to_native_children(tmp_path):
    if landlock_abi_version() < 1:
        return
    rg_path = runner.resolve_landlock_ripgrep()
    if rg_path is None:
        pytest.skip("ripgrep is not installed for the host runtime")
    fake_opencode = tmp_path / "fake-opencode"
    fake_opencode.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, shutil, subprocess\n"
        "from pathlib import Path\n"
        "probe = subprocess.run(['rg', '--version'], capture_output=True, text=True)\n"
        "Path('rg-probe.json').write_text(json.dumps({\n"
        "    'path': shutil.which('rg'),\n"
        "    'returncode': probe.returncode,\n"
        "    'stdout': probe.stdout,\n"
        "    'stderr': probe.stderr,\n"
        "    'PATH': os.environ.get('PATH'),\n"
        "}))\n"
    )
    fake_opencode.chmod(0o755)

    result, _content, _trace = run_opencode_agent(
        tmp_path,
        base_url="http://127.0.0.1:8085",
        model="llama.cpp/test",
        timeout_s=10,
        opencode_bin=str(fake_opencode),
        sandbox=True,
        bwrap_bin="/usr/bin/bwrap",
        sandbox_network_mode="landlock",
        prompt="no-op",
    )
    probe = json.loads((tmp_path / "rg-probe.json").read_text())

    assert result["returncode"] == 0
    assert result["landlock_ripgrep_path"] == str(rg_path)
    assert probe["path"] == str(rg_path)
    assert probe["returncode"] == 0
    assert probe["stderr"] == ""
    assert str(rg_path.parent) in probe["PATH"].split(":")


def test_agent_stops_as_soon_as_requested_artifact_is_stable(tmp_path):
    fake_opencode = tmp_path / "fake-opencode"
    fake_opencode.write_text(
        "#!/usr/bin/env python3\n"
        "from pathlib import Path\n"
        "import time\n"
        "Path('generated_answer.json').write_text('[[1]]')\n"
        "time.sleep(30)\n"
    )
    fake_opencode.chmod(0o755)
    started = time.monotonic()
    result, _content, _trace = run_opencode_agent(
        tmp_path,
        base_url="http://127.0.0.1:8085",
        model="llama.cpp/test",
        timeout_s=10,
        opencode_bin=str(fake_opencode),
        sandbox=False,
        bwrap_bin="/usr/bin/bwrap",
        prompt="write the answer",
        stop_path=tmp_path / "generated_answer.json",
    )
    assert time.monotonic() - started < 5
    assert result["stopped_after_artifact"] is True
    assert result["timed_out"] is False


def test_agent_tolerates_process_group_exit_race_during_artifact_stop(tmp_path, monkeypatch):
    fake_opencode = tmp_path / "fake-opencode"
    fake_opencode.write_text(
        "#!/usr/bin/env python3\n"
        "from pathlib import Path\n"
        "import time\n"
        "Path('generated_answer.json').write_text('[[1]]')\n"
        "time.sleep(2)\n"
    )
    fake_opencode.chmod(0o755)
    kill_attempts = []

    def process_group_already_gone(process_group, sig):
        kill_attempts.append((process_group, sig))
        raise ProcessLookupError

    monkeypatch.setattr(runner.os, "killpg", process_group_already_gone)
    runner._OPENCODE_SHUTDOWN.clear()
    result, _content, _trace = run_opencode_agent(
        tmp_path,
        base_url="http://127.0.0.1:8085",
        model="llama.cpp/test",
        timeout_s=10,
        opencode_bin=str(fake_opencode),
        sandbox=False,
        bwrap_bin="/usr/bin/bwrap",
        prompt="write the answer",
        stop_path=tmp_path / "generated_answer.json",
    )

    assert kill_attempts
    assert result["stopped_after_artifact"] is True
    assert result["timed_out"] is False
    assert result["error"] is None


def test_agent_stops_when_stable_watched_source_passes_validator(tmp_path):
    fake_opencode = tmp_path / "fake-opencode"
    fake_opencode.write_text(
        "#!/usr/bin/env python3\n"
        "from pathlib import Path\n"
        "import time\n"
        "Path('solver.py').write_text('def transform(grid): return grid\\n')\n"
        "time.sleep(30)\n"
    )
    fake_opencode.chmod(0o755)
    observed = []
    started = time.monotonic()
    result, _content, _trace = run_opencode_agent(
        tmp_path,
        base_url="http://127.0.0.1:8085",
        model="llama.cpp/test",
        timeout_s=10,
        opencode_bin=str(fake_opencode),
        sandbox=False,
        bwrap_bin="/usr/bin/bwrap",
        prompt="write the solver",
        stop_watch_path=tmp_path / "solver.py",
        stop_validator=lambda source: observed.append(source) is None
        and b"return grid" in source,
    )

    assert time.monotonic() - started < 5
    assert observed == [b"def transform(grid): return grid\n"]
    assert result["stopped_after_artifact"] is True
    assert result["stop_reason"] == "validated_watch"
    assert result["timed_out"] is False


def test_agent_stops_after_label_free_step_cap_and_preserves_workspace(tmp_path):
    fake_opencode = tmp_path / "fake-opencode"
    fake_opencode.write_text(
        "#!/usr/bin/env python3\n"
        "import json, time\n"
        "from pathlib import Path\n"
        "Path('solver.py').write_text('def transform(grid): return grid\\n')\n"
        "for step in range(20):\n"
        "    print(json.dumps({'type': 'step_finish', 'part': {"
        "'tokens': {'input': 1, 'output': 2}}}), flush=True)\n"
        "    time.sleep(0.12)\n"
        "time.sleep(30)\n"
    )
    fake_opencode.chmod(0o755)

    started = time.monotonic()
    result, _content, _trace = run_opencode_agent(
        tmp_path,
        base_url="http://127.0.0.1:8085",
        model="llama.cpp/test",
        timeout_s=10,
        opencode_bin=str(fake_opencode),
        sandbox=False,
        bwrap_bin="/usr/bin/bwrap",
        prompt="write the solver",
        max_steps=3,
    )

    assert time.monotonic() - started < 5
    assert result["stopped_after_step_cap"] is True
    assert result["stop_reason"] == "step_cap"
    assert result["timed_out"] is False
    assert result["error"] is None
    assert result["usage"]["steps"] >= 3
    assert result["observed_steps_at_stop"] >= 3
    assert (tmp_path / "solver.py").read_text() == "def transform(grid): return grid\n"


def test_agent_stops_when_solver_is_still_stub_at_adaptive_step_cap(tmp_path):
    fake_opencode = tmp_path / "fake-opencode"
    fake_opencode.write_text(
        "#!/usr/bin/env python3\n"
        "import json, time\n"
        "for _step in range(20):\n"
        "    print(json.dumps({'type': 'step_finish', 'part': {"
        "'tokens': {'input': 1, 'output': 2}}}), flush=True)\n"
        "    time.sleep(0.12)\n"
        "time.sleep(30)\n"
    )
    fake_opencode.chmod(0o755)
    (tmp_path / "solver.py").write_text(
        "def transform(grid):\n    raise NotImplementedError('stub')\n"
    )

    result, _content, _trace = run_opencode_agent(
        tmp_path,
        base_url="http://127.0.0.1:8085",
        model="llama.cpp/test",
        timeout_s=10,
        opencode_bin=str(fake_opencode),
        sandbox=False,
        bwrap_bin="/usr/bin/bwrap",
        prompt="write the solver",
        stop_watch_path=tmp_path / "solver.py",
        max_unmodified_steps=3,
    )

    assert result["stopped_after_unmodified_step_cap"] is True
    assert result["stop_reason"] == "unmodified_step_cap"
    assert result["timed_out"] is False
    assert result["error"] is None
    assert result["observed_steps_at_stop"] >= 3


def test_adaptive_step_cap_allows_a_solver_that_changed_from_its_seed(tmp_path):
    fake_opencode = tmp_path / "fake-opencode"
    fake_opencode.write_text(
        "#!/usr/bin/env python3\n"
        "import json, time\n"
        "from pathlib import Path\n"
        "for step in range(5):\n"
        "    if step == 1:\n"
        "        Path('solver.py').write_text('def transform(grid): return grid\\n')\n"
        "    print(json.dumps({'type': 'step_finish', 'part': {"
        "'tokens': {'input': 1, 'output': 2}}}), flush=True)\n"
        "    time.sleep(0.12)\n"
    )
    fake_opencode.chmod(0o755)
    (tmp_path / "solver.py").write_text(
        "def transform(grid):\n    raise NotImplementedError('stub')\n"
    )

    result, _content, _trace = run_opencode_agent(
        tmp_path,
        base_url="http://127.0.0.1:8085",
        model="llama.cpp/test",
        timeout_s=10,
        opencode_bin=str(fake_opencode),
        sandbox=False,
        bwrap_bin="/usr/bin/bwrap",
        prompt="write the solver",
        stop_watch_path=tmp_path / "solver.py",
        max_unmodified_steps=3,
    )

    assert result["stopped_after_unmodified_step_cap"] is False
    assert result["stop_reason"] is None
    assert result["error"] is None
    assert result["usage"]["steps"] == 5
    assert (tmp_path / "solver.py").read_text() == "def transform(grid): return grid\n"


def test_agent_api_forwards_high_opencode_variant(tmp_path):
    fake_opencode = tmp_path / "fake-opencode"
    fake_opencode.write_text(
        "#!/usr/bin/env python3\n"
        "import json\n"
        "from pathlib import Path\n"
        "import sys\n"
        "Path('opencode-argv.json').write_text(json.dumps(sys.argv))\n"
    )
    fake_opencode.chmod(0o755)

    result, _content, _trace = run_opencode_agent(
        tmp_path,
        base_url="http://127.0.0.1:8085",
        model="llama.cpp/test",
        timeout_s=10,
        opencode_bin=str(fake_opencode),
        sandbox=False,
        bwrap_bin="/usr/bin/bwrap",
        prompt="no-op",
        variant="high",
    )
    command = json.loads((tmp_path / "opencode-argv.json").read_text())

    assert command[command.index("--variant") + 1] == "high"
    assert result["opencode_variant"] == "high"


def test_harness_fallback_trace_does_not_expose_launcher_host_paths(tmp_path):
    fake_opencode = tmp_path / "fake-opencode"
    fake_opencode.write_text("#!/bin/sh\necho no-json-event\n")
    fake_opencode.chmod(0o755)
    _result, _content, trace = run_opencode_agent(
        tmp_path,
        base_url="http://127.0.0.1:8085",
        model="llama.cpp/test",
        timeout_s=10,
        opencode_bin=str(fake_opencode),
        sandbox=False,
        bwrap_bin="/usr/bin/bwrap",
        prompt="no-op",
    )
    assert trace[0]["name"] == "opencode_harness"
    assert str(tmp_path) not in json.dumps(trace[0]["arguments"])


def test_hard_stop_forwards_signal_to_every_detached_agent_group(monkeypatch):
    delivered = []
    monkeypatch.setattr(runner.os, "killpg", lambda process_group, sig: delivered.append((process_group, sig)))
    with runner._ACTIVE_OPENCODE_PROCESS_GROUPS_LOCK:
        runner._ACTIVE_OPENCODE_PROCESS_GROUPS.update({2002, 1001})
    try:
        assert runner.terminate_active_opencode_process_groups(signal.SIGKILL) == [1001, 2002]
        assert delivered == [(1001, signal.SIGKILL), (2002, signal.SIGKILL)]
        assert runner._OPENCODE_SHUTDOWN.is_set()
    finally:
        with runner._ACTIVE_OPENCODE_PROCESS_GROUPS_LOCK:
            runner._ACTIVE_OPENCODE_PROCESS_GROUPS.clear()
        runner._OPENCODE_SHUTDOWN.clear()
