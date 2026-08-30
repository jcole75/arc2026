#!/usr/bin/env python3
"""Run the isolated OpenCode file-tool gate for the Flash-Next smoke."""

from __future__ import annotations

import json
from pathlib import Path

from src.modules.opencode_arc_runner import run_opencode_agent


STAGE = Path("/home/ubuntu/arc2026/eval_out/qwen38_flash_next_q2_stage1_20260827")
WORKSPACE = STAGE / "tool_smoke_workspace"


def main() -> None:
    if WORKSPACE.exists():
        raise SystemExit("refusing to reuse tool smoke workspace")
    WORKSPACE.mkdir(parents=True)
    (WORKSPACE / "seed.txt").write_text("FLASH_TOOL_SEED\n", encoding="utf-8")
    config = {
        "model": "llama.cpp/qwen38-flash-next-q2",
        "provider": {
            "llama.cpp": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "local Flash ARC smoke",
                "options": {"baseURL": "http://127.0.0.1:8001/v1"},
                "models": {
                    "qwen38-flash-next-q2": {
                        "name": "Qwen3.8 Flash Next Q2",
                        "limit": {"context": 65536, "output": 32768},
                    }
                },
            }
        },
        "permission": {
            "*": "allow",
            "external_directory": "deny",
            "webfetch": "deny",
            "websearch": "deny",
            "bash": "allow",
            "edit": "allow",
            "read": "allow",
        },
    }
    (WORKSPACE / "opencode.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    result, content, trace = run_opencode_agent(
        WORKSPACE,
        base_url="http://127.0.0.1:8001",
        model="llama.cpp/qwen38-flash-next-q2",
        timeout_s=300,
        opencode_bin="/home/ubuntu/.opencode/bin/opencode",
        sandbox=True,
        bwrap_bin="/usr/bin/bwrap",
        prompt=(
            "Use the read tool to read seed.txt. Then use a write or edit tool to "
            "create tool_result.txt containing exactly FLASH_TOOL_OK followed by a "
            "newline. Do not access anything outside the workspace and do not use "
            "any network or web tool. When the file is correct, reply done."
        ),
        variant="xhigh",
        sandbox_network_mode="isolated",
    )
    output_path = WORKSPACE / "tool_result.txt"
    output = output_path.read_text(encoding="utf-8") if output_path.is_file() else ""
    payload = {
        "result": result,
        "content": content,
        "trace": trace,
        "output": output,
    }
    (STAGE / "tool_smoke_result.json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": output,
                "result": result,
                "trace_events": len(trace),
                "content_tail": content[-500:],
            },
            indent=2,
            default=str,
        )
    )
    if output != "FLASH_TOOL_OK\n":
        raise SystemExit("tool smoke artifact mismatch")


if __name__ == "__main__":
    main()
