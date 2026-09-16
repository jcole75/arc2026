#!/usr/bin/env python3
"""Patch the scored NVARC+OpenCode Kaggle kernel to admit most-test-pairs first."""
from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path("/tmp/kaggle_nvarc_ensemble_pull/fork-of-nvarc93k-scored-primary-plus-residual-open.ipynb")
OUTPUT = ROOT / "notebooks/fork-of-nvarc93k-scored-primary-plus-residual-open.ipynb"

OLD_JOBS = """    jobs = build_opencode_jobs(slots, challenges, allowed_task_ids=allowed)
    fail_safe_submission, stats = merge_nvarc_with_opencode(nvarc, [], challenges, slots)"""

NEW_JOBS = """    jobs = build_opencode_jobs(slots, challenges, allowed_task_ids=allowed)
    original_job_order = {str(job["task_id"]): index for index, job in enumerate(jobs)}
    jobs = sorted(
        jobs,
        key=lambda job: (
            int(job.get("priority", 1)),
            -len(challenges.get(str(job["task_id"]), {}).get("test") or []),
            original_job_order[str(job["task_id"])],
            str(job["task_id"]),
        ),
    )
    fail_safe_submission, stats = merge_nvarc_with_opencode(nvarc, [], challenges, slots)"""

# The kernel stores fallback sources as Python string literals, so newlines
# inside those files are the two-character sequence backslash-n.
OLD_ORDER_JOBS = (
    "def order_jobs(\\n    jobs: list[dict[str, Any]],\\n    challenges: dict[str, Any],\\n"
    "    *,\\n    policy: str,\\n) -> list[dict[str, Any]]:\\n    "
    '"""Order atomic tasks using label-free information only."""\\n'
    '    if policy == "challenge":\\n        return list(jobs)\\n'
    '    if policy != "visible-sjf":\\n'
    '        raise ValueError(f"unsupported job-order policy: {policy}")\\n'
    "    return sorted(\\n        jobs,\\n        key=lambda job: (\\n"
    '            int(job.get("priority", 1)),\\n'
    '            visible_task_cost(challenges[str(job["task_id"])]),\\n'
    '            int(job.get("task_order", 0)),\\n'
    '            str(job["task_id"]),\\n        ),\\n    )'
)

NEW_ORDER_JOBS = (
    "def order_jobs(\\n    jobs: list[dict[str, Any]],\\n    challenges: dict[str, Any],\\n"
    "    *,\\n    policy: str,\\n) -> list[dict[str, Any]]:\\n    "
    '"""Order atomic tasks using label-free information only."""\\n'
    '    if policy == "challenge":\\n        return list(jobs)\\n'
    '    if policy == "multi-test-first":\\n        return sorted(\\n'
    "            jobs,\\n            key=lambda job: (\\n"
    '                int(job.get("priority", 1)),\\n'
    '                -len((challenges.get(str(job["task_id"])) or {}).get("test") or []),\\n'
    '                int(job.get("task_order", 0)),\\n'
    '                str(job["task_id"]),\\n            ),\\n        )\\n'
    '    if policy != "visible-sjf":\\n'
    '        raise ValueError(f"unsupported job-order policy: {policy}")\\n'
    "    return sorted(\\n        jobs,\\n        key=lambda job: (\\n"
    '            int(job.get("priority", 1)),\\n'
    '            visible_task_cost(challenges[str(job["task_id"])]),\\n'
    '            int(job.get("task_order", 0)),\\n'
    '            str(job["task_id"]),\\n        ),\\n    )'
)


def _text(cell: dict) -> str:
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else str(source)


def _set_text(cell: dict, source: str) -> None:
    cell["source"] = source.splitlines(keepends=True)
    if cell.get("cell_type") == "code":
        cell["execution_count"] = None
        cell["outputs"] = []


def patch(notebook: dict) -> dict:
    intro = _text(notebook["cells"][10])
    if "most-test-pairs-first" not in intro:
        intro = intro.rstrip() + (
            "\n\nOpenCode residual admission now uses most-test-pairs-first: "
            "NVARC-hole tasks with more visible test inputs run before fewer-test "
            "tasks. Both-empty-slot holes still have priority. Ordering uses only "
            "visible test-input counts, not test outputs or scores.\n"
        )
        _set_text(notebook["cells"][10], intro)

    cfg = _text(notebook["cells"][13])
    if cfg.count('ENSEMBLE_OPENCODE_JOB_ORDER = "visible-sjf"') != 1:
        raise RuntimeError("CFG job-order assignment changed")
    cfg = cfg.replace(
        'ENSEMBLE_OPENCODE_JOB_ORDER = "visible-sjf"',
        'ENSEMBLE_OPENCODE_JOB_ORDER = "multi-test-first"',
        1,
    )
    _set_text(notebook["cells"][13], cfg)

    jobs_cell = _text(notebook["cells"][15])
    if jobs_cell.count(OLD_JOBS) != 1:
        raise RuntimeError("OpenCode job-plan block changed")
    _set_text(notebook["cells"][15], jobs_cell.replace(OLD_JOBS, NEW_JOBS, 1))

    embedded = _text(notebook["cells"][14])
    if embedded.count(OLD_ORDER_JOBS) != 1:
        raise RuntimeError("embedded order_jobs block changed")
    _set_text(notebook["cells"][14], embedded.replace(OLD_ORDER_JOBS, NEW_ORDER_JOBS, 1))

    runtime = _text(notebook["cells"][17])
    if 'str(getattr(CFG, "ENSEMBLE_OPENCODE_JOB_ORDER", "challenge"))' not in runtime:
        raise RuntimeError("OpenCode --job-order flag missing")

    old_hash = "13770c362cd0fb78fb574a5bfe05dca5132d3718ec46a7af9344bdc2fe965186"
    new_hash = "8f5cfda6f1ba2b64bc32aea3a5f2431c65eff126d288a7128951543cf123a16e"
    for index in (11, 14):
        text = _text(notebook["cells"][index])
        if old_hash not in text:
            raise RuntimeError(f"expected fallback sha256 missing from cell {index}")
        _set_text(notebook["cells"][index], text.replace(old_hash, new_hash))
    return notebook


def main() -> int:
    notebook = patch(json.loads(SOURCE.read_text()))
    OUTPUT.write_text(json.dumps(notebook, indent=1) + "\n")
    print(OUTPUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
