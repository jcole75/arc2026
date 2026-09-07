#!/usr/bin/env python3
"""Build label-safe AWBC data for the exact OpenCode ``write`` action shape.

Only historical ``write`` calls that improved the supplied-training verifier
are retained.  Unlike the earlier compact ``commit_solver`` corpus, assistant
targets remain native Qwen/OpenCode tool calls with the observed ``filePath``
and ``content`` argument names.  Test inputs and query solutions are excluded.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from typing import Any

import build_opencode_verifier_awbc_corpus as common


SYSTEM_PROMPT = """You are an ARC executable-induction coding agent in an offline workspace.
Use only the supplied training demonstrations and training-verifier state.
Write a deterministic, input-immutable transform(grid) implementation to
/workspace/solver.py. Do not execute or predict any test input."""

# OpenAI-compatible function shape consumed by the pinned Qwen chat template.
# The argument names are taken from the exact OpenCode 1.18.21 tool events.
WRITE_TOOL = {
    "type": "function",
    "function": {
        "name": "write",
        "description": (
            "Writes a file to the local filesystem. This tool overwrites the "
            "existing file at the provided absolute path."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "content": {
                    "description": "The content to write to the file",
                    "type": "string",
                },
                "filePath": {
                    "description": (
                        "The absolute path to the file to write "
                        "(must be absolute, not relative)"
                    ),
                    "type": "string",
                },
            },
            "required": ["content", "filePath"],
            "additionalProperties": False,
        },
    },
}


def improving_write(row: dict[str, Any]) -> bool:
    return bool(
        row.get("tool") == "write"
        and row.get("mutation")
        and not row.get("mutation_error")
        and common.verifier_rank(row["state_after"]["verifier"])
        > common.verifier_rank(row["state_before"]["verifier"])
    )


def native_write_call(row: dict[str, Any]) -> dict[str, Any]:
    action = row.get("action") or {}
    file_path = action.get("file")
    content = action.get("content")
    if file_path != "/workspace/solver.py" or not isinstance(content, str):
        raise ValueError("improving write is not an exact solver.py write")
    if common.sha256_bytes(content.encode()) != row["state_after"]["solver_sha256"]:
        raise ValueError("write content does not equal the journaled after-state")
    return {
        "type": "function",
        "function": {
            "name": "write",
            "arguments": {"content": content, "filePath": file_path},
        },
    }


def qwen_tool_fragment(tool_call: dict[str, Any]) -> str:
    """Return the exact action fragment emitted by the pinned Qwen template."""
    function = tool_call["function"]
    pieces = ["<tool_call>\n", f"<function={function['name']}>\n"]
    for name, value in function["arguments"].items():
        pieces.extend((f"<parameter={name}>\n", value, "\n</parameter>\n"))
    pieces.append("</function>\n</tool_call>")
    return "".join(pieces)


def build_example(
    row: dict[str, Any], *, task: dict[str, Any], journal_root: Path
) -> dict[str, Any]:
    before = row["state_before"]
    after = row["state_after"]
    task_id = str(row["task_id"])
    before_source = (
        journal_root / "solver_states" / task_id / f"{before['solver_sha256']}.py"
    ).read_text(encoding="utf-8")
    tool_call = native_write_call(row)
    user_payload = {
        "training_demonstrations": task.get("train") or [],
        "current_solver_sha256": before["solver_sha256"],
        "current_solver_source": before_source,
        "training_verifier": common.compact_verifier(before["verifier"]),
        "request": "Write one complete solver that improves the training verifier.",
    }
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": json.dumps(
                user_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ),
        },
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "",
            "tool_calls": [tool_call],
        },
    ]
    return {
        "messages": messages,
        "tools": [WRITE_TOOL],
        "advantage_weight": common.advantage_weight(
            before["verifier"], after["verifier"]
        ),
        "metadata": {
            "task_id": task_id,
            "task_state_sha256": row["task_state_sha256"],
            "stage_file": row["stage_file"],
            "event_index": row["event_index"],
            "message_id": row.get("message_id"),
            "source_action_sha256": row["action_sha256"],
            "tool": "write",
            "before_solver_sha256": before["solver_sha256"],
            "after_solver_sha256": after["solver_sha256"],
            "before_verifier": common.compact_verifier(before["verifier"]),
            "after_verifier": common.compact_verifier(after["verifier"]),
            "selection_feedback": "supplied_training_demonstrations_only",
            "tool_schema_sha256": common.canonical_sha256(WRITE_TOOL),
            "qwen_tool_fragment_sha256": common.sha256_bytes(
                qwen_tool_fragment(tool_call).encode()
            ),
            "example_sha256": common.canonical_sha256(
                {"messages": messages, "tools": [WRITE_TOOL]}
            ),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journal-root", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    args = parser.parse_args()

    if args.output_root.exists():
        raise SystemExit(f"output root already exists: {args.output_root}")
    common.verify_manifest(args.journal_root)
    journal_summary = common.load(args.journal_root / "summary.json")
    if journal_summary.get("status") != "PASS":
        raise SystemExit("journal status is not PASS")
    challenges = common.load(args.challenges)
    source_rows = common.read_jsonl(args.journal_root / "journal.jsonl")
    selected = [row for row in source_rows if improving_write(row)]
    task_ids = sorted({str(row["task_id"]) for row in selected})
    train_tasks, validation_tasks = common.split_tasks(
        task_ids, args.validation_fraction
    )
    examples = [
        build_example(
            row,
            task=challenges[str(row["task_id"])],
            journal_root=args.journal_root,
        )
        for row in selected
    ]
    if len(examples) != len(task_ids):
        raise SystemExit("v1 gate requires exactly one improving write per task")
    if len({row["metadata"]["example_sha256"] for row in examples}) != len(examples):
        raise SystemExit("duplicate action-aligned examples detected")
    train = [row for row in examples if row["metadata"]["task_id"] in train_tasks]
    validation = [
        row for row in examples if row["metadata"]["task_id"] in validation_tasks
    ]

    args.output_root.mkdir(parents=True)
    provenance = args.output_root / "provenance"
    provenance.mkdir()
    builder = Path(__file__).resolve()
    common_builder = Path(common.__file__).resolve()
    shutil.copy2(builder, provenance / builder.name)
    shutil.copy2(common_builder, provenance / common_builder.name)
    common.write_jsonl(args.output_root / "train.jsonl", train)
    common.write_jsonl(args.output_root / "validation.jsonl", validation)
    manifest = {
        "format_version": 2,
        "status": "PASS",
        "objective": "native_write_tool_verifier_advantage_weighted_behavior_cloning",
        "not_dpo_reason": "no alternate actions were observed from an identical state",
        "action_alignment": {
            "scope": "assistant write-tool serialization and observed argument names",
            "opencode_version": "1.18.21",
            "tool": "write",
            "file_path": "/workspace/solver.py",
            "argument_names": ["content", "filePath"],
            "tool_schema_sha256": common.canonical_sha256(WRITE_TOOL),
            "full_production_context_alignment": False,
            "limitation": (
                "State prompt is reconstructed from the verifier journal; it is not "
                "the complete original OpenCode multi-turn transcript."
            ),
        },
        "label_safety": {
            "solutions_file_accepted": False,
            "test_inputs_in_messages": False,
            "selection_feedback": "supplied training demonstrations only",
            "task_ids_in_messages": False,
            "task_ids_in_metadata_for_split_provenance": True,
        },
        "inputs": {
            "journal_root": str(args.journal_root),
            "journal_manifest_sha256": common.sha256_file(
                args.journal_root / "SHA256SUMS"
            ),
            "journal_summary_sha256": common.sha256_file(
                args.journal_root / "summary.json"
            ),
            "challenges": str(args.challenges),
            "challenges_sha256": common.sha256_file(args.challenges),
            "builder_sha256": common.sha256_file(builder),
            "common_builder_sha256": common.sha256_file(common_builder),
        },
        "split": {
            "method": "sha256(task_id), first validation fraction",
            "validation_fraction": args.validation_fraction,
            "train_task_ids": sorted(train_tasks),
            "validation_task_ids": sorted(validation_tasks),
            "disjoint": train_tasks.isdisjoint(validation_tasks),
        },
        "counts": {
            "source_journal_actions": len(source_rows),
            "improving_write_actions": len(examples),
            "tasks": len(task_ids),
            "train_examples": len(train),
            "train_tasks": len(train_tasks),
            "validation_examples": len(validation),
            "validation_tasks": len(validation_tasks),
            "new_training_pass_examples": sum(
                row["metadata"]["after_verifier"]["passed"]
                and not row["metadata"]["before_verifier"]["passed"]
                for row in examples
            ),
        },
    }
    (args.output_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    files = [
        path
        for path in sorted(args.output_root.rglob("*"))
        if path.is_file() and path.name != "SHA256SUMS"
    ]
    (args.output_root / "SHA256SUMS").write_text(
        "\n".join(
            f"{common.sha256_file(path)}  {path.relative_to(args.output_root)}"
            for path in files
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest["counts"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
