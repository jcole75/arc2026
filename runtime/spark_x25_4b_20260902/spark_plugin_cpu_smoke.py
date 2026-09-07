#!/usr/bin/env python3
"""Fail-closed CPU contract smoke for the pinned Spark vLLM plugin.

This never loads model weights or starts CUDA.  It verifies the general-plugin
entry point, Spark2_5 model registration, the ``spark25`` parser registration,
and conversion of the provider's XML/KV tool-call format into the standard
OpenAI ToolCall object consumed by OpenCode.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
from typing import Any, NoReturn


EXPECTED_ARCHITECTURE = "Spark2_5ForCausalLM"
EXPECTED_TESTED_VLLM = "81efe7883f30582696b69f9b9ea93c4819a8c608"
EXPECTED_PARSER = "spark25"

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write bytes to a workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a workspace file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
]

WRITE_FIXTURE = (
    "<tool_call>write_file"
    "<arg_key>path</arg_key><arg_value>solver.py</arg_value>"
    "<arg_key>content</arg_key><arg_value>def transform(grid):\n"
    "    return grid\n</arg_value>"
    "</tool_call>"
)
READ_FIXTURE = (
    "<tool_call>read_file"
    "<arg_key>path</arg_key><arg_value>solver.py</arg_value>"
    "</tool_call>"
)
UNKNOWN_FIXTURE = (
    "<tool_call>external_network"
    "<arg_key>url</arg_key><arg_value>https://example.invalid</arg_value>"
    "</tool_call>"
)


def fail(message: str) -> NoReturn:
    print(f"SPARK_PLUGIN_CPU_SMOKE_FAIL={message}", file=sys.stderr)
    raise SystemExit(1)


def parser_for_fixture() -> Any:
    module = importlib.import_module(
        "vllm_spark2_5_plugin.spark2_5_tool_parser"
    )
    parser_class = getattr(module, "Spark2_5ToolParser", None)
    if parser_class is None:
        fail("Spark2_5ToolParser missing")

    # extract_tool_calls only reads ``self.tools``.  Avoid constructing a
    # tokenizer or CUDA object in this CPU-only fixture.
    parser = parser_class.__new__(parser_class)
    parser.tools = TOOLS
    return parser


def one_call(parser: Any, fixture: str, expected_name: str) -> dict[str, Any]:
    result = parser.extract_tool_calls(fixture, request=None)
    calls = list(result.tool_calls)
    if not result.tools_called or len(calls) != 1:
        fail(f"{expected_name} parse produced {len(calls)} calls")
    call = calls[0]
    function = getattr(call, "function", None)
    if function is None or function.name != expected_name:
        fail(f"expected {expected_name}, got {getattr(function, 'name', None)!r}")
    try:
        arguments = json.loads(function.arguments)
    except (TypeError, ValueError) as exc:
        fail(f"{expected_name} arguments are not JSON: {exc}")
    if not isinstance(arguments, dict):
        fail(f"{expected_name} arguments are not an object")
    return {"name": function.name, "arguments": arguments}


def main() -> int:
    plugin = importlib.import_module("vllm_spark2_5_plugin")
    if plugin.ARCHITECTURE != EXPECTED_ARCHITECTURE:
        fail(f"architecture={plugin.ARCHITECTURE!r}")
    if plugin.TESTED_VLLM != EXPECTED_TESTED_VLLM:
        fail(f"tested_vllm={plugin.TESTED_VLLM!r}")
    if os.environ.get("VLLM_PLUGINS") != "spark2_5":
        fail("VLLM_PLUGINS is not spark2_5 during smoke")

    plugin.register()
    from vllm import ModelRegistry
    from vllm.tool_parsers.abstract_tool_parser import ToolParserManager

    if EXPECTED_ARCHITECTURE not in ModelRegistry.get_supported_archs():
        fail("Spark2_5 architecture was not registered")
    if EXPECTED_PARSER not in ToolParserManager.tool_parsers:
        fail("spark25 parser was not registered")

    parser = parser_for_fixture()
    write_call = one_call(parser, WRITE_FIXTURE, "write_file")
    read_call = one_call(parser, READ_FIXTURE, "read_file")
    if write_call["arguments"] != {
        "path": "solver.py",
        "content": "def transform(grid):\n    return grid\n",
    }:
        fail(f"write arguments={write_call['arguments']!r}")
    if read_call["arguments"] != {"path": "solver.py"}:
        fail(f"read arguments={read_call['arguments']!r}")

    unknown = parser.extract_tool_calls(UNKNOWN_FIXTURE, request=None)
    if unknown.tools_called or list(unknown.tool_calls):
        fail("unknown tool was emitted")

    print(
        json.dumps(
            {
                "status": "PASS",
                "architecture": plugin.ARCHITECTURE,
                "tested_vllm_commit": plugin.TESTED_VLLM,
                "parser": EXPECTED_PARSER,
                "registration_allowlist": os.environ.get("VLLM_PLUGINS"),
                "fixtures": ["write_file", "read_file", "unknown_rejected"],
            },
            sort_keys=True,
        )
    )
    print("SPARK_PLUGIN_CPU_SMOKE_PASS=true")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
