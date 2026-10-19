#!/usr/bin/env python3
"""Build the scored-hole Kaggle validation from the immutable v17 upload."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "work/arcsmith_kgmon_routing_20260927/handoff_gpu_validation_20260928/uploaded_source.ipynb"
BASE_SHA256 = "cc26949ddb9ce44d967615d4de5b4c15ba1b150625b3a0247a80a5b36381bd5f"
HELPER = ROOT / "scripts/arcsmith_kgmon_admission_scored_holes_20260928.py"
OUTPUT = ROOT / "notebooks/arc2026-nvarc-arcsmith-scored-holes-validation-20260928.ipynb"
HELPER_RELATIVE = "scripts/arcsmith_kgmon_admission_20260927.py"


def source(cell: dict) -> str:
    return "".join(cell["source"])


def put(cell: dict, value: str) -> None:
    cell["source"] = value.splitlines(keepends=True)
    if cell["cell_type"] == "code":
        cell["execution_count"] = None
        cell["outputs"] = []


def replace_once(value: str, old: str, new: str) -> str:
    if value.count(old) != 1:
        raise ValueError(f"expected one occurrence of {old[:80]!r}; got {value.count(old)}")
    return value.replace(old, new, 1)


def replace_assignment(text: str, name: str, value: object) -> str:
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))
    old = ast.get_source_segment(text, node)
    return replace_once(text, old, f"{name} = {value!r}")


def build() -> dict:
    raw = BASE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASE_SHA256:
        raise ValueError("the immutable v17 source has changed")
    notebook = json.loads(raw)
    helper = HELPER.read_text()
    if not helper.endswith("\n"):
        raise ValueError("helper source needs a trailing newline")
    helper_cells = [c for c in notebook["cells"] if source(c).startswith("%%writefile ")
                    and source(c).splitlines()[0].endswith("/" + HELPER_RELATIVE)]
    if len(helper_cells) != 1:
        raise ValueError(f"expected one embedded helper, found {len(helper_cells)}")
    header = source(helper_cells[0]).splitlines()[0]
    put(helper_cells[0], header + "\n" + helper)

    acceptance_cells = [c for c in notebook["cells"] if "def finish_inline_acceptance(" in source(c)]
    if len(acceptance_cells) != 1:
        raise ValueError("expected one public acceptance cell")
    acceptance = source(acceptance_cells[0])
    acceptance = replace_once(
        acceptance,
        "    slots = read(working / 'nvarc_slot_report.json')['slots']\n",
        "    slots = read(working / 'nvarc_slot_report.json')['slots']\n"
        "    admission = read(working / 'nvarc_kgmon_admission.json')\n"
        "    scored_holes = [row['query'] for row in admission.get('selected_order', [])\n"
        "                    if row.get('admission_mode') == 'existing_hole_priority']\n",
    )
    acceptance = replace_once(
        acceptance,
        "        'live_kgmon_routing_canary': read(run_directory / 'KGMON_GPU_CANARY.json').get('passed') is True,\n",
        "        'live_kgmon_routing_canary': read(run_directory / 'KGMON_GPU_CANARY.json').get('passed') is True,\n"
        "        'real_scored_hole_selected': bool(scored_holes),\n",
    )
    acceptance = replace_once(
        acceptance,
        "              'primary_covered': primary_covered, 'arcsmith_filled_slots': filled,\n",
        "              'primary_covered': primary_covered, 'arcsmith_filled_slots': filled,\n"
        "              'real_scored_hole_queries': scored_holes,\n",
    )
    ast.parse(acceptance)
    put(acceptance_cells[0], acceptance)

    manifest_cells = [c for c in notebook["cells"] if "INLINE_SOURCE_SHA256 = " in source(c)]
    if len(manifest_cells) != 1:
        raise ValueError("expected one inline source manifest")
    manifest_cell = manifest_cells[0]
    manifest_node = next(n for n in ast.parse(source(manifest_cell)).body
                         if isinstance(n, ast.Assign) and any(
                             isinstance(t, ast.Name) and t.id == "INLINE_SOURCE_SHA256" for t in n.targets))
    manifest = ast.literal_eval(manifest_node.value)
    if HELPER_RELATIVE not in manifest:
        raise ValueError("helper missing from source manifest")
    manifest[HELPER_RELATIVE] = hashlib.sha256(helper.encode()).hexdigest()
    put(manifest_cell, replace_assignment(source(manifest_cell), "INLINE_SOURCE_SHA256", manifest))
    notebook["metadata"]["arc2026_readable_source"]["inline_source_files"] = manifest
    target = notebook["metadata"]["arcsmith_kgmon_targeting"]
    target["selection_unit"] = "test item with retained first answer and finite top-answer KGMon score"
    target["scored_holes_validation"] = True
    return notebook


if __name__ == "__main__":
    notebook = build()
    OUTPUT.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n")
    print(OUTPUT)
    print(hashlib.sha256(OUTPUT.read_bytes()).hexdigest())
