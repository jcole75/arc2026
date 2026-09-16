#!/usr/bin/env python3
"""Local contract smoke for compact second-answer solver diffs."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time

from opencode_second_guess_diff import DiffRejected, apply_solver_diff, prompt


PRIMARY = """def transform(grid):
    return [list(row) for row in grid]
"""
PATCH = """--- a/solver.py
+++ b/solver.py
@@ -1,2 +1,2 @@
 def transform(grid):
-    return [list(row) for row in grid]
+    return [list(reversed(row)) for row in grid]
"""


def execute(source: str, grid: list[list[int]]) -> list[list[int]]:
    namespace: dict[str, object] = {}
    exec(compile(source, "solver.py", "exec"), namespace)
    return namespace["transform"](grid)  # type: ignore[index,operator]


def main() -> None:
    started = time.time()
    alternative = apply_solver_diff(PRIMARY, PATCH)
    assert alternative is not None
    training = [
        ([[1, 2], [3, 4]], [[2, 1], [4, 3]]),
        ([[5, 6, 7]], [[7, 6, 5]]),
    ]
    assert all(execute(alternative.source, grid) == target for grid, target in training)
    assert PRIMARY == "def transform(grid):\n    return [list(row) for row in grid]\n"
    assert apply_solver_diff(PRIMARY, "NO_ALTERNATIVE") is None
    rejected = []
    for name, bad in {
        "multi_file": PATCH + "--- a/other.py\n+++ b/other.py\n",
        "context_mismatch": PATCH.replace("list(row)", "tuple(row)", 1),
        "wrong_target": PATCH.replace("solver.py", "answers.py"),
        "identical": "--- a/solver.py\n+++ b/solver.py\n@@ -1,2 +1,2 @@\n def transform(grid):\n-    return [list(row) for row in grid]\n+    return [list(row) for row in grid]\n",
    }.items():
        try:
            apply_solver_diff(PRIMARY, bad)
        except DiffRejected:
            rejected.append(name)
    assert len(rejected) == 4
    receipt = {
        "schema": "opencode-second-guess-diff-local-smoke-v1",
        "status": "passed_local_mechanism_contract_not_model_evaluated",
        "completed_unix": time.time(),
        "seconds": time.time() - started,
        "prompt": prompt(),
        "primary_sha256": alternative.primary_sha256,
        "alternative_sha256": alternative.alternative_sha256,
        "diff_characters": alternative.response_characters,
        "hunks": alternative.hunks,
        "training_pairs_passed": len(training),
        "negative_cases_rejected": rejected,
        "primary_immutable": True,
        "query_labels_used": False,
        "next_gate": (
            "Same-session model mechanism check on development tasks; record request tokens, "
            "latency, tool-call violations, patch applicability, distinctness, training pass, "
            "and incremental top-2 correct outputs before a 30-task run."
        ),
    }
    out = Path("docs/experiments/opencode_second_guess_diff_local_smoke_20260915.json")
    out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(out)


if __name__ == "__main__":
    main()
