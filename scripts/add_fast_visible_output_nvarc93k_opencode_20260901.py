#!/usr/bin/env python3
"""Make the public Kaggle version finish quickly without changing the rerun path."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/arc2026-nvarc-opencode-qwen38-l4x4-kaggle.ipynb"


def source_text(cell: dict) -> str:
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else str(source)


def indent(text: str) -> str:
    return "".join("    " + line if line.strip() else line for line in text.splitlines(True))


def main() -> int:
    notebook = json.loads(NOTEBOOK.read_text())
    cells = notebook["cells"]
    if len(cells) != 13:
        raise RuntimeError(f"unexpected notebook cell count: {len(cells)}")

    cell10 = source_text(cells[10])
    if "Starting NVARC primary solver" not in cell10 or "VISIBLE_FAST_COMPLETE" in cell10:
        raise RuntimeError("cell 10 is not the expected unpatched NVARC launcher")
    cells[10]["source"] = '''import json
import subprocess
import sys
from pathlib import Path

import settings as CFG

if not CFG.is_rerun():
    challenges = json.loads(Path(CFG.challenges_path()).read_text())
    visible_submission = {
        str(task_id): [
            {"attempt_1": [[0]], "attempt_2": [[0]]}
            for _ in task.get("test", [])
        ]
        for task_id, task in challenges.items()
    }
    visible_output = Path("/kaggle/working/submission.json")
    temporary = visible_output.with_name(visible_output.name + ".tmp")
    temporary.write_text(json.dumps(visible_submission) + "\\n")
    temporary.replace(visible_output)
    print(
        "VISIBLE_FAST_COMPLETE: wrote structural public output without starting "
        "NVARC or OpenCode; the competition rerun still executes the full pipeline",
        "tasks=", len(visible_submission),
    )
else:
    clock = CFG.persist_ensemble_clock()
    expected_total_seconds = int(CFG.ENSEMBLE_EFFECTIVE_TOTAL_SECONDS)
    if (
        not isinstance(clock, dict)
        or int(clock.get("total_seconds", -1)) != expected_total_seconds
        or float(clock.get("hard_stop", 0)) <= float(clock.get("start", 0))
    ):
        raise RuntimeError(
            "ensemble clock does not match the effective visible/hidden run budget"
        )
    print("Ensemble clock:", json.dumps(clock, sort_keys=True))
    print("Starting NVARC primary solver")
    result = subprocess.run([sys.executable, "run_all.py"], check=False)
    print("NVARC return code:", result.returncode)
'''

    cell11 = source_text(cells[11])
    if "Published raw NVARC fail-safe submission" not in cell11 or cell11.startswith("if CFG.is_rerun()"):
        raise RuntimeError("cell 11 is not the expected unpatched handoff")
    cells[11]["source"] = "import settings as CFG\n\nif CFG.is_rerun():\n" + indent(cell11)

    cell12 = source_text(cells[12])
    marker = "# --- OpenCode server cleanup and submission validation ---"
    if marker not in cell12 or "VISIBLE_FAST_COMPLETE" in cell12:
        raise RuntimeError("cell 12 is not the expected unpatched OpenCode cell")
    expensive, validation = cell12.split(marker, 1)
    cells[12]["source"] = (
        "import settings as CFG\n\n"
        "if CFG.is_rerun():\n"
        + indent(expensive)
        + "\n"
        + marker
        + validation
    )

    NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
