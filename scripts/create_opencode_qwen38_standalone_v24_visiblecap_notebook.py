#!/usr/bin/env python3
"""Build v24 with a bounded visible clock and a fit-to-budget retry reserve.

The v23 scheduler reserved the full retry window before checking whether that
window could fit in the short visible run.  This builder keeps the v23 solver
and serving policy, but emits the corrected allocation for the standalone v24
artifact.  Competition reruns retain the configured retry reserve whenever
the first-pass stage and reserve both fit.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import create_opencode_qwen38_standalone_v23_coverage_notebook as v23


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks/arc2026-opencode-qwen38-l4x4-standalone-v24-visiblecap-kaggle.ipynb"

EMBEDDED_RUNNER_PATH = "src/modules/opencode_arc_runner.py"
EMBEDDED_RUNNER_DEFINITIONS = (
    "PROOT_HARDENED_SHELL_TOOL_NOTICE",
    "enforce_proot_agent_permissions",
)
CURRENT_RUNNER_PATH = ROOT / EMBEDDED_RUNNER_PATH
PROBE_RECEIPT_PATH = ROOT / "eval_out/opencode_proot_native_tools_probe_20260907.json"

RETRY_BUDGET_INTERNAL_BUFFER_SECONDS = 60


def source(cell: dict) -> str:
    value = cell.get("source") or []
    return "".join(value) if isinstance(value, list) else str(value)


def set_source(cell: dict, value: str) -> None:
    cell["source"] = value.splitlines(keepends=True)


def _source_span(source: str, node: ast.AST) -> tuple[int, int]:
    """Return a top-level AST node's UTF-8 byte span in ``source``."""
    if not hasattr(node, "lineno") or not hasattr(node, "end_lineno"):
        raise ValueError("source replacement node has no complete location")
    lines = source.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line.encode("utf-8")))
    start = offsets[node.lineno - 1] + int(node.col_offset)
    end = offsets[node.end_lineno - 1] + int(node.end_col_offset)
    return start, end


def _top_level_definition_spans(source: str) -> dict[str, tuple[int, int]]:
    tree = ast.parse(source)
    spans: dict[str, tuple[int, int]] = {}
    for node in tree.body:
        name: str | None = None
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            name = node.name
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    name = target.id
                    break
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
        if name is not None:
            if name in spans:
                raise ValueError(f"duplicate top-level definition: {name}")
            spans[name] = _source_span(source, node)
    return spans


def _definition_source(source: str, name: str) -> str:
    span = _top_level_definition_spans(source).get(name)
    if span is None:
        raise RuntimeError(f"missing top-level definition: {name}")
    raw = source.encode("utf-8")
    return raw[span[0]:span[1]].decode("utf-8")


def _replace_top_level_definitions(
    source: str,
    replacements: dict[str, str],
) -> str:
    """Replace named top-level definitions while preserving every other byte."""
    spans = _top_level_definition_spans(source)
    edits: list[tuple[int, int, bytes]] = []
    for name, replacement in replacements.items():
        if name not in spans:
            raise RuntimeError(f"cannot replace missing top-level definition: {name}")
        start, end = spans[name]
        edits.append((start, end, replacement.encode("utf-8")))
    raw = source.encode("utf-8")
    for start, end, replacement in sorted(edits, reverse=True):
        raw = raw[:start] + replacement + raw[end:]
    patched = raw.decode("utf-8")
    ast.parse(patched)
    return patched


def _patch_embedded_runner(source: str) -> str:
    """Apply only the two tested current PRoot definitions to the frozen runner."""
    current = CURRENT_RUNNER_PATH.read_text(encoding="utf-8")
    replacements = {
        name: _definition_source(current, name)
        for name in EMBEDDED_RUNNER_DEFINITIONS
    }
    return _replace_top_level_definitions(source, replacements)


def _replace_embedded_file(cell_source: str, relative: str, content: str) -> str:
    """Replace one embedded dict string literal without reserializing the cell."""
    tree = ast.parse(cell_source)
    for statement in tree.body:
        if not isinstance(statement, ast.Assign) or not any(
            isinstance(target, ast.Name) and target.id == "embedded"
            for target in statement.targets
        ):
            continue
        if not isinstance(statement.value, ast.Dict):
            raise RuntimeError("embedded assignment is not a dict")
        for key, value in zip(statement.value.keys, statement.value.values):
            if key is None or ast.literal_eval(key) != relative:
                continue
            start, end = _source_span(cell_source, value)
            raw = cell_source.encode("utf-8")
            replacement = repr(content).encode("utf-8")
            return (raw[:start] + replacement + raw[end:]).decode("utf-8")
        raise RuntimeError(f"embedded file not found: {relative}")
    raise RuntimeError("embedded assignment not found")


def _patch_embedded_runner_cell(cell_source: str) -> str:
    tree = ast.parse(cell_source)
    for statement in tree.body:
        if not isinstance(statement, ast.Assign) or not any(
            isinstance(target, ast.Name) and target.id == "embedded"
            for target in statement.targets
        ):
            continue
        if not isinstance(statement.value, ast.Dict):
            raise RuntimeError("embedded assignment is not a dict")
        for key, value in zip(statement.value.keys, statement.value.values):
            if key is None or ast.literal_eval(key) != EMBEDDED_RUNNER_PATH:
                continue
            historical = ast.literal_eval(value)
            if not isinstance(historical, str):
                raise RuntimeError("embedded runner value is not source text")
            patched = _patch_embedded_runner(historical)
            return _replace_embedded_file(cell_source, EMBEDDED_RUNNER_PATH, patched)
        raise RuntimeError(f"embedded file not found: {EMBEDDED_RUNNER_PATH}")
    raise RuntimeError("embedded assignment not found")


def _patch_intro(source: str) -> str:
    marker = (
        "The paired GH200 precommit gate passed and permits only the next visible "
        "actual-L4 check."
    )
    replacement = (
        marker
        + " This v24 artifact also surgically refreshes only the embedded historical "
        "opencode_arc_runner.py PRoot notice and permission-guard definitions from "
        "the current tested source. The guard disables native read while preserving "
        "edit permission because OpenCode 1.18.21 routes native write through it; "
        "the prompt steers the model away from native edit."
    )
    count = source.count(marker)
    if count != 1:
        raise RuntimeError(f"expected one v24 intro marker, got {count}")
    return source.replace(marker, replacement, 1)


def _patch_retry_budget(source: str) -> str:
    """Replace v23's fixed reserve subtraction with fit-to-budget allocation."""
    old = (
        "    fallback_timeout_seconds = max(1, remaining_seconds - final_buffer_seconds)\n"
        "    retry_reserve_seconds = max(0, int(getattr(\n"
        "        CFG, 'ENSEMBLE_OPENCODE_RETRY_RESERVE_SECONDS', 3600\n"
        "    )))\n"
        "    first_pass_process_timeout = max(1, fallback_timeout_seconds - retry_reserve_seconds)\n"
        "    first_pass_internal_buffer = 60\n"
        "    first_pass_deadline_seconds = first_pass_process_timeout + first_pass_internal_buffer\n"
    )
    new = (
        "    first_pass_internal_buffer = 60\n"
        "    configured_stage_timeout = max(1, int(getattr(\n"
        "        CFG, 'ENSEMBLE_OPENCODE_STAGE_TIMEOUT', 3600\n"
        "    )))\n"
        "    available_first_pass_seconds = max(\n"
        "        0, remaining_seconds - final_buffer_seconds - first_pass_internal_buffer\n"
        "    )\n"
        "    minimum_first_pass_seconds = min(\n"
        "        configured_stage_timeout, available_first_pass_seconds\n"
        "    )\n"
        "    configured_retry_reserve = max(0, int(getattr(\n"
        "        CFG, 'ENSEMBLE_OPENCODE_RETRY_RESERVE_SECONDS', 3600\n"
        "    )))\n"
        "    retry_reserve_seconds = min(\n"
        "        configured_retry_reserve,\n"
        "        max(0, available_first_pass_seconds - minimum_first_pass_seconds),\n"
        "    )\n"
        "    first_pass_process_timeout = max(\n"
        "        1, available_first_pass_seconds - retry_reserve_seconds\n"
        "    )\n"
        "    first_pass_deadline_seconds = first_pass_process_timeout + first_pass_internal_buffer\n"
        "    print(\n"
        "        'OpenCode retry budget:',\n"
        "        json.dumps({\n"
        "            'remaining_seconds': remaining_seconds,\n"
        "            'final_buffer_seconds': final_buffer_seconds,\n"
        "            'available_first_pass_seconds': available_first_pass_seconds,\n"
        "            'minimum_first_pass_seconds': minimum_first_pass_seconds,\n"
        "            'retry_reserve_seconds': retry_reserve_seconds,\n"
        "            'first_pass_process_timeout': first_pass_process_timeout,\n"
        "            'first_pass_deadline_seconds': first_pass_deadline_seconds,\n"
        "        }, sort_keys=True),\n"
        "        flush=True,\n"
        "    )\n"
    )
    replacements = source.count(old)
    if replacements != 1:
        raise RuntimeError(f"expected one v23 retry-budget block, got {replacements}")
    return source.replace(old, new, 1)


def build_notebook() -> dict:
    notebook = v23.build_notebook()
    notebook["cells"][0]["source"] = _patch_intro(
        source(notebook["cells"][0])
    ).splitlines(keepends=True)
    notebook["cells"][2]["source"] = _patch_embedded_runner_cell(
        source(notebook["cells"][2])
    ).splitlines(keepends=True)
    replacements = 0
    old = "NUM_GPUS = 4\nTOTAL_RUN_SECONDS = 12 * 3600\nFINAL_BUFFER_SECONDS = 10 * 60\n"
    new = (
        "NUM_GPUS = 4\n"
        "_VISIBLE_SETTINGS_RERUN = str(os.getenv('KAGGLE_IS_COMPETITION_RERUN') or '').strip().lower() in {'1', 'true', 'yes', 'on', 'y'}\n"
        "VISIBLE_RUN_SECONDS = 25 * 60\n"
        "TOTAL_RUN_SECONDS = 12 * 3600 if _VISIBLE_SETTINGS_RERUN else VISIBLE_RUN_SECONDS\n"
        "FINAL_BUFFER_SECONDS = 10 * 60 if _VISIBLE_SETTINGS_RERUN else 2 * 60\n"
    )
    for cell in notebook.get("cells") or []:
        text = source(cell)
        if old in text:
            if text.count(old) != 1:
                raise RuntimeError("ambiguous settings clock fragment")
            set_source(cell, text.replace(old, new, 1))
            replacements += 1
    if replacements != 1:
        raise RuntimeError(f"expected one settings replacement, got {replacements}")
    for cell in notebook.get("cells") or []:
        text = source(cell)
        if "first_pass_process_timeout = max(1, fallback_timeout_seconds - retry_reserve_seconds)" in text:
            set_source(cell, _patch_retry_budget(text))
            break
    else:
        raise RuntimeError("v23 retry-budget block not found")
    metadata = notebook.setdefault("metadata", {})
    metadata["arc2026_v24_visible_cap"] = {
        "base": "v23-coverage",
        "visible_run_seconds": 1500,
        "visible_final_buffer_seconds": 120,
        "competition_rerun_seconds": 43200,
        "competition_rerun_final_buffer_seconds": 600,
        "retry_budget_policy": "fit-reserve-after-stage-v1",
        "retry_budget_internal_buffer_seconds": RETRY_BUDGET_INTERNAL_BUFFER_SECONDS,
        "embedded_runner_patch": {
            "path": EMBEDDED_RUNNER_PATH,
            "definitions": list(EMBEDDED_RUNNER_DEFINITIONS),
            "policy": "surgical-ast-definition-splice-v2-proot-read-deny-edit-allow",
            "probe_receipt": str(PROBE_RECEIPT_PATH.relative_to(ROOT)),
            "validated_contract": "bash-read-existing-file-then-native-write-existing-file",
        },
        "purpose": "bound four-L4 public validation cost while preserving the 12-hour hidden clock and configured retry reserve; embed the probe-validated PRoot mutation guard",
    }
    return notebook


def main() -> int:
    notebook = build_notebook()
    OUTPUT.write_text(json.dumps(notebook, indent=1) + "\n")
    joined = "".join(source(cell) for cell in notebook.get("cells") or [])
    print("Wrote", OUTPUT)
    print("Notebook SHA256", hashlib.sha256(OUTPUT.read_bytes()).hexdigest())
    print("Cell-source SHA256", hashlib.sha256(joined.encode()).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
