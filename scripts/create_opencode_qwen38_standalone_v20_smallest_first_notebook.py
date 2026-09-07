#!/usr/bin/env python3
"""Build the evidence-backed throughput successor to scored OpenCode v20.

The exact 5.00% v20 recovery notebook already requested ``visible-sjf`` from
the fallback runner. This builder keeps the proven one-slot-per-L4 Q4 serving
topology while replacing the deep 14,400-second precommit policy with the
bounded full-context code-only policy measured after v20. It also refreshes
the embedded runner from the checked-in, tested sources so the newer rescue
and training-feedback controls are actually available. It never pushes or
submits the notebook.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import create_opencode_qwen38_standalone_v20_recovery_notebook as v20


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_NOTEBOOK = (
    ROOT
    / "notebooks/arc2026-opencode-qwen38-l4x4-standalone-v20-smallest-first-kaggle.ipynb"
)
V20_RECOVERY_NOTEBOOK_SHA256 = (
    "14e88c152dcc72bfaf235faf367e53847edd6162f5cff52b0ce7b10696ffe3c2"
)
SOURCE_SUBMISSION = {
    "competition_submission_ref": 55829128,
    "kernel": "jcole75/opencode-qwen3-8-l4x4-standalone-v20-recovery",
    "script_version_id": 345487787,
    "public_score": "5.00",
    "status": "COMPLETE",
}

CURRENT_RUNTIME_FILES = (
    "src/modules/nvarc_opencode_ensemble.py",
    "src/modules/opencode_arc_runner.py",
    "src/modules/arc_tools.py",
    "scripts/arc_eval_parse.py",
    "scripts/eval_opencode_precommit_reconcile_arc2.py",
    "scripts/run_nvarc_opencode_fallback.py",
)


INTRO = f"""# ARC Prize 2026 — OpenCode Qwen3.8 v20, smallest-first audited

This is a throughput successor to the exact standalone OpenCode Version 20
lineage that produced Kaggle submission `{SOURCE_SUBMISSION['competition_submission_ref']}`
and public score `{SOURCE_SUBMISSION['public_score']}`. The scored notebook
already selected `visible-sjf`; this successor makes that choice fail-closed
and records the computed queue so it cannot be mistaken for challenge order.

The order key is total visible cells across training inputs, training outputs,
and test inputs, followed by visible pair/test counts and stable challenge
order. Test outputs never participate. Because this is an OpenCode-only run,
all jobs have the same empty-slot priority, so this is a true smallest-first
ordering of the hidden challenge tasks.

The model and serving topology remain Qwen3.8-27B UD-Q4_K_XL, one 65K/Q8-KV
slot per L4, four independent servers, xhigh reasoning, and MTP draft length
two. Solver policy is updated to one 1,200-second full-context code-only pass,
six unchanged-stub steps, detailed training feedback, and a 600-second/eight-
step no-write rescue. The visible run is restricted to the two smallest
label-free development tasks; the competition rerun still admits every hidden
task. This builder does not push or submit the notebook.
"""


def _source(cell: dict) -> str:
    value = cell.get("source", [])
    return "".join(value) if isinstance(value, list) else str(value)


def _replace_once(source: str, old: str, new: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"expected exactly one source fragment, found {count}: {old!r}")
    return source.replace(old, new, 1)


def _pinned_v20_recovery() -> dict:
    notebook = v20.build_notebook()
    raw = (json.dumps(notebook, indent=1) + "\n").encode("utf-8")
    actual = hashlib.sha256(raw).hexdigest()
    if actual != V20_RECOVERY_NOTEBOOK_SHA256:
        raise RuntimeError(
            f"v20 recovery notebook hash mismatch: {actual} != "
            f"{V20_RECOVERY_NOTEBOOK_SHA256}"
        )
    return notebook


def _current_runtime_cell() -> str:
    embedded = {
        relative: (ROOT / relative).read_text(encoding="utf-8")
        for relative in CURRENT_RUNTIME_FILES
    }
    return (
        "from pathlib import Path\n\n"
        f"embedded = {embedded!r}\n"
        "for relative, content in embedded.items():\n"
        "    path = Path(relative)\n"
        "    path.parent.mkdir(parents=True, exist_ok=True)\n"
        "    path.write_text(content)\n"
        "    if path.suffix == '.py':\n"
        "        path.chmod(0o755)\n"
        "print('Embedded OpenCode fallback files:', sorted(embedded))\n"
    )


def _patch_settings(source: str) -> str:
    source = _replace_once(
        source,
        'CORRECTION_PROFILE = "v20-recovery-readiness-buffer-reasoning-checkpoint-v1"',
        'CORRECTION_PROFILE = "v20-sjf-full-context-codeonly-stage1200-rescue-v1"',
    )
    source = _replace_once(
        source,
        '''EVAL_ONLY_KEYS = [
    "16b78196", "16de56c4", "247ef758", "36a08778", "3dc255db",
    "409aa875", "4a21e3da", "4c416de3", "62593bfd", "7b3084d4",
    "9385bd28", "abc82100", "c7f57c3e", "d35bdbdc", "f560132c",
]''',
        '''EVAL_ONLY_KEYS = ["78332cb0", "d35bdbdc"]''',
    )
    source = _replace_once(
        source,
        "ENSEMBLE_OPENCODE_STAGE_TIMEOUT = 14400\n"
        "ENSEMBLE_OPENCODE_PRECOMMIT_TIMEOUT = 14400\n",
        "ENSEMBLE_OPENCODE_STAGE_TIMEOUT = 1200\n"
        "ENSEMBLE_OPENCODE_PRECOMMIT_TIMEOUT = 1\n",
    )
    source = _replace_once(
        source,
        "ENSEMBLE_OPENCODE_PRECOMMIT_UNRESTRICTED_REASONING = True\n",
        "ENSEMBLE_OPENCODE_PRECOMMIT_UNRESTRICTED_REASONING = False\n",
    )
    source = _replace_once(
        source,
        "ENSEMBLE_OPENCODE_PRECOMMIT_OUTPUT_LIMIT = 32768\n",
        "ENSEMBLE_OPENCODE_PRECOMMIT_OUTPUT_LIMIT = 1\n",
    )
    source = _replace_once(
        source,
        "ENSEMBLE_OPENCODE_AGENT_REASONING_BUDGET = 8192\n",
        "ENSEMBLE_OPENCODE_AGENT_REASONING_BUDGET = 8192\n"
        "ENSEMBLE_OPENCODE_MAX_UNMODIFIED_SOLVER_STEPS = 6\n"
        "ENSEMBLE_OPENCODE_NO_WRITE_RESCUE_TIMEOUT = 600\n"
        "ENSEMBLE_OPENCODE_NO_WRITE_RESCUE_VARIANT = \"xhigh\"\n"
        "ENSEMBLE_OPENCODE_NO_WRITE_RESCUE_MAX_STEPS = 8\n"
        "ENSEMBLE_OPENCODE_DETAILED_TRAINING_FEEDBACK = True\n"
        "ENSEMBLE_OPENCODE_STOP_ON_TRAINING_PASS = False\n"
        "ENSEMBLE_OPENCODE_SINGLE_CODE_ONLY = True\n"
        "ENSEMBLE_OPENCODE_CODE_ONLY_PHASE2_PROMPT = True\n"
        "ENSEMBLE_OPENCODE_PROMPT_ONLY_TEST_INPUTS = True\n",
    )
    return source


def _patch_bootstrap(source: str) -> str:
    source = _replace_once(
        source,
        "    summarize_slot_report,\n",
        "    summarize_slot_report,\n    visible_task_cost,\n",
    )
    source = _replace_once(
        source,
        "jobs = build_opencode_jobs(slots, challenges, allowed_task_ids=allowed)\n",
        "jobs = build_opencode_jobs(slots, challenges, allowed_task_ids=allowed)\n"
        "if str(CFG.ENSEMBLE_OPENCODE_JOB_ORDER) != \"visible-sjf\":\n"
        "    raise RuntimeError(\"smallest-first notebook requires visible-sjf\")\n"
        "jobs = sorted(\n"
        "    jobs,\n"
        "    key=lambda job: (\n"
        "        int(job.get(\"priority\", 1)),\n"
        "        visible_task_cost(challenges[str(job[\"task_id\"])]),\n"
        "        int(job.get(\"task_order\", 0)),\n"
        "        str(job[\"task_id\"]),\n"
        "    ),\n"
        ")\n"
        "smallest_first_queue = [\n"
        "    {\n"
        "        \"queue_index\": index,\n"
        "        \"task_id\": str(job[\"task_id\"]),\n"
        "        \"priority\": int(job.get(\"priority\", 1)),\n"
        "        \"visible_cost\": list(\n"
        "            visible_task_cost(challenges[str(job[\"task_id\"])])\n"
        "        ),\n"
        "    }\n"
        "    for index, job in enumerate(jobs)\n"
        "]\n",
    )
    source = _replace_once(
        source,
        '    "jobs": jobs,\n',
        '    "job_order": "visible-sjf",\n'
        '    "visible_cost_fields": ["total_cells", "pair_count", "test_count"],\n'
        '    "smallest_first_queue": smallest_first_queue,\n'
        '    "jobs": jobs,\n',
    )
    source = _replace_once(
        source,
        'print("Standalone OpenCode atomic task plan:", len(jobs), "tasks")\n',
        'print(\n'
        '    "Standalone OpenCode atomic task plan:",\n'
        '    len(jobs),\n'
        '    "tasks; order=visible-sjf",\n'
        ')\n'
        'print(\n'
        '    "Smallest-first queue head:",\n'
        '    json.dumps(smallest_first_queue[:12], sort_keys=True),\n'
        ')\n',
    )
    return source


def _patch_runtime(source: str) -> str:
    source = _replace_once(
        source,
        'input_root = Path("/kaggle/input")\n\n',
        'input_root = Path("/kaggle/input")\n\n'
        'job_order = str(getattr(CFG, "ENSEMBLE_OPENCODE_JOB_ORDER", "")).strip()\n'
        'if job_order != "visible-sjf":\n'
        '    raise RuntimeError(\n'
        '        f"smallest-first execution requires visible-sjf, got {job_order!r}"\n'
        '    )\n'
        'print("OpenCode task order locked: visible-sjf", flush=True)\n\n',
    )
    source = _replace_once(
        source,
        "    # The saved plan is authoritative.  In visible smoke runs it deliberately\n",
        "    command.extend([\n"
        "        '--max-unmodified-solver-steps',\n"
        "        str(getattr(CFG, 'ENSEMBLE_OPENCODE_MAX_UNMODIFIED_SOLVER_STEPS', 0)),\n"
        "        '--no-write-rescue-timeout',\n"
        "        str(getattr(CFG, 'ENSEMBLE_OPENCODE_NO_WRITE_RESCUE_TIMEOUT', 0)),\n"
        "        '--no-write-rescue-variant',\n"
        "        str(getattr(CFG, 'ENSEMBLE_OPENCODE_NO_WRITE_RESCUE_VARIANT', 'xhigh')),\n"
        "        '--no-write-rescue-max-steps',\n"
        "        str(getattr(CFG, 'ENSEMBLE_OPENCODE_NO_WRITE_RESCUE_MAX_STEPS', 8)),\n"
        "    ])\n"
        "    if bool(getattr(CFG, 'ENSEMBLE_OPENCODE_DETAILED_TRAINING_FEEDBACK', False)):\n"
        "        command.append('--detailed-training-feedback')\n"
        "    if bool(getattr(CFG, 'ENSEMBLE_OPENCODE_STOP_ON_TRAINING_PASS', False)):\n"
        "        command.append('--stop-on-training-pass')\n"
        "    if bool(getattr(CFG, 'ENSEMBLE_OPENCODE_SINGLE_CODE_ONLY', False)):\n"
        "        command.append('--single-code-only')\n"
        "    if bool(getattr(CFG, 'ENSEMBLE_OPENCODE_CODE_ONLY_PHASE2_PROMPT', False)):\n"
        "        command.append('--code-only-phase2-prompt')\n"
        "    if bool(getattr(CFG, 'ENSEMBLE_OPENCODE_PROMPT_ONLY_TEST_INPUTS', False)):\n"
        "        command.append('--prompt-only-test-inputs')\n"
        "    # The saved plan is authoritative.  In visible smoke runs it deliberately\n",
    )
    return source


def build_notebook() -> dict:
    notebook = _pinned_v20_recovery()
    notebook["cells"][0]["source"] = v20._lines(INTRO)
    notebook["cells"][1]["source"] = v20._lines(
        _patch_settings(_source(notebook["cells"][1]))
    )
    notebook["cells"][2]["source"] = v20._lines(_current_runtime_cell())
    notebook["cells"][3]["source"] = v20._lines(
        _patch_bootstrap(_source(notebook["cells"][3]))
    )
    notebook["cells"][4]["source"] = v20._lines(
        _patch_runtime(_source(notebook["cells"][4]))
    )
    v20._with_cell_ids(notebook["cells"])
    return notebook


def main() -> int:
    notebook = build_notebook()
    OUTPUT_NOTEBOOK.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    print("Wrote", OUTPUT_NOTEBOOK)
    print("Source submission:", json.dumps(SOURCE_SUBMISSION, sort_keys=True))
    print("Notebook SHA256:", hashlib.sha256(OUTPUT_NOTEBOOK.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
