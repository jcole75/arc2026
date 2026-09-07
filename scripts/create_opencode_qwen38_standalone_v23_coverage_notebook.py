#!/usr/bin/env python3
"""Build the evidence-gated v23 coverage successor to v20 recovery.

This preserves the exact validated v20 serving/runtime artifact and applies a
small preregistered scheduler/source-stage policy: a 1,200-second solver
ceiling, the unused direct-precommit reduced to a one-second/one-token stub,
and a reserved label-free retry window.  It never pushes or submits the
resulting notebook.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import create_opencode_qwen38_standalone_v20_recovery_notebook as v20


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_NOTEBOOK = (
    ROOT
    / "notebooks/arc2026-opencode-qwen38-l4x4-standalone-v23-coverage-kaggle.ipynb"
)
PLAN = ROOT / "docs/experiments/qwen38_kaggle_v23_standard_noprecommit_1200_plan_20260830.json"

POLICY_DELTA = {
    "CORRECTION_PROFILE": (
        "v23-coverage-standard-noprecommit-stage1200-readiness-buffer-checkpoint-v1"
    ),
    "ENSEMBLE_OPENCODE_STAGE_TIMEOUT": 1200,
    "ENSEMBLE_OPENCODE_PRECOMMIT_TIMEOUT": 1,
    "ENSEMBLE_OPENCODE_PRECOMMIT_REASONING_BUDGET": 0,
    "ENSEMBLE_OPENCODE_PRECOMMIT_UNRESTRICTED_REASONING": False,
    "ENSEMBLE_OPENCODE_PRECOMMIT_OUTPUT_LIMIT": 1,
    "ENSEMBLE_OPENCODE_RETRY_STAGE_TIMEOUT": 1800,
    "ENSEMBLE_OPENCODE_RETRY_RESERVE_SECONDS": 3600,
    # Visible-side regression gate only. Competition reruns ignore this list
    # and enumerate every task in the hidden challenge file.
    "EVAL_ONLY_KEYS": ["16de56c4", "221dfab4", "247ef758", "4a21e3da"],
}


def _source(cell: dict) -> str:
    value = cell.get("source", [])
    return "".join(value) if isinstance(value, list) else str(value)


def _replace_once(source: str, old: str, new: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"expected exactly one setting fragment, found {count}: {old!r}")
    return source.replace(old, new, 1)


def _patch_settings(source: str) -> str:
    replacements = (
        (
            'CORRECTION_PROFILE = "v20-recovery-readiness-buffer-reasoning-checkpoint-v1"',
            'CORRECTION_PROFILE = '
            '"v23-coverage-standard-noprecommit-stage1200-readiness-buffer-checkpoint-v1"',
        ),
        (
            "ENSEMBLE_OPENCODE_STAGE_TIMEOUT = 14400",
            "ENSEMBLE_OPENCODE_STAGE_TIMEOUT = 1200",
        ),
        (
            "ENSEMBLE_OPENCODE_PRECOMMIT_TIMEOUT = 14400",
            "ENSEMBLE_OPENCODE_PRECOMMIT_TIMEOUT = 1",
        ),
        (
            "ENSEMBLE_OPENCODE_PRECOMMIT_REASONING_BUDGET = 8192",
            "ENSEMBLE_OPENCODE_PRECOMMIT_REASONING_BUDGET = 0",
        ),
        (
            "ENSEMBLE_OPENCODE_PRECOMMIT_UNRESTRICTED_REASONING = True",
            "ENSEMBLE_OPENCODE_PRECOMMIT_UNRESTRICTED_REASONING = False",
        ),
        (
            "ENSEMBLE_OPENCODE_PRECOMMIT_OUTPUT_LIMIT = 32768",
            "ENSEMBLE_OPENCODE_PRECOMMIT_OUTPUT_LIMIT = 1",
        ),
    )
    for old, new in replacements:
        source = _replace_once(source, old, new)
    source = _replace_once(
        source,
        'EVAL_ONLY_KEYS = [\n'
        '    "16b78196", "16de56c4", "247ef758", "36a08778", "3dc255db",\n'
        '    "409aa875", "4a21e3da", "4c416de3", "62593bfd", "7b3084d4",\n'
        '    "9385bd28", "abc82100", "c7f57c3e", "d35bdbdc", "f560132c",\n'
        ']\n',
        '# Four-task visible actual-L4 quality gate. Selection used only frozen\n'
        '# historical positive controls; labels are unavailable to generation.\n'
        'EVAL_ONLY_KEYS = ["16de56c4", "221dfab4", "247ef758", "4a21e3da"]\n',
    )
    source = _replace_once(
        source,
        "ENSEMBLE_OPENCODE_STAGE_TIMEOUT = 1200\n",
        "ENSEMBLE_OPENCODE_STAGE_TIMEOUT = 1200\n"
        "# Reserve a final label-free retry window for objectively unresolved slots.\n"
        "ENSEMBLE_OPENCODE_RETRY_STAGE_TIMEOUT = 1800\n"
        "ENSEMBLE_OPENCODE_RETRY_RESERVE_SECONDS = 3600\n",
    )
    return source


def _patch_runtime(source: str) -> str:
    source = _replace_once(
        source,
        "    fallback_timeout_seconds = max(1, remaining_seconds - final_buffer_seconds)\n",
        "    fallback_timeout_seconds = max(1, remaining_seconds - final_buffer_seconds)\n"
        "    retry_reserve_seconds = max(0, int(getattr(\n"
        "        CFG, 'ENSEMBLE_OPENCODE_RETRY_RESERVE_SECONDS', 3600\n"
        "    )))\n"
        "    first_pass_process_timeout = max(1, fallback_timeout_seconds - retry_reserve_seconds)\n"
        "    first_pass_internal_buffer = 60\n"
        "    first_pass_deadline_seconds = first_pass_process_timeout + first_pass_internal_buffer\n",
    )
    source = _replace_once(
        source,
        '        "--deadline-seconds", str(remaining_seconds),\n'
        '        "--final-buffer-seconds", str(final_buffer_seconds),\n',
        '        "--deadline-seconds", str(first_pass_deadline_seconds),\n'
        '        "--final-buffer-seconds", str(first_pass_internal_buffer),\n',
    )
    source = _replace_once(
        source,
        "        returncode = process.wait(timeout=fallback_timeout_seconds)\n",
        "        returncode = process.wait(timeout=first_pass_process_timeout + 30)\n",
    )
    source = _replace_once(
        source,
        '            fallback_timeout_seconds,\n'
        '            "seconds; keeping the last atomically checkpointed submission.json",\n',
        '            first_pass_process_timeout,\n'
        '            "seconds; keeping the last atomically checkpointed submission.json",\n',
    )
    retry_block = r'''    finally:
        attach_fallback_hardening_evidence(working / "opencode_fallback_records.json")

    # Reclassify the first-pass submission without its original all-empty slot
    # report. Valid candidates remain authoritative; only placeholders, input
    # copies, malformed grids, or genuinely empty slots become retry work.
    retry_remaining_seconds = max(0, int(float(clock["hard_stop"]) - time.time()))
    retry_minimum_seconds = final_buffer_seconds + 120
    if retry_remaining_seconds > retry_minimum_seconds:
        retry_command = list(command)

        def _set_cli_value(flag, value):
            position = retry_command.index(flag)
            retry_command[position + 1] = str(value)

        def _drop_cli_pair(flag):
            if flag in retry_command:
                position = retry_command.index(flag)
                del retry_command[position:position + 2]

        _drop_cli_pair("--slot-report")
        _drop_cli_pair("--nvarc-output-dir")
        _set_cli_value("--nvarc-submission", working / "submission.json")
        _set_cli_value("--output", working / "submission.json")
        _set_cli_value("--records-output", working / "opencode_retry_records.json")
        _set_cli_value("--scratch-root", working / "opencode-retry-workspaces")
        _set_cli_value(
            "--stage-timeout",
            int(getattr(CFG, "ENSEMBLE_OPENCODE_RETRY_STAGE_TIMEOUT", 1800)),
        )
        _set_cli_value("--deadline-seconds", retry_remaining_seconds)
        _set_cli_value("--final-buffer-seconds", final_buffer_seconds)
        retry_timeout_seconds = max(1, retry_remaining_seconds - final_buffer_seconds)
        print(
            "Starting label-free unresolved-slot retry pass:",
            json.dumps({
                "remaining_seconds": retry_remaining_seconds,
                "retry_timeout_seconds": retry_timeout_seconds,
                "stage_timeout_seconds": int(getattr(
                    CFG, "ENSEMBLE_OPENCODE_RETRY_STAGE_TIMEOUT", 1800
                )),
                "classification": "empty_placeholder_invalid_or_query_input_copy_only",
                "checkpoint_path": str(working / "submission.json"),
            }, sort_keys=True),
            flush=True,
        )
        retry_process = None
        try:
            retry_process = subprocess.Popen(retry_command, start_new_session=True)
            retry_returncode = retry_process.wait(timeout=retry_timeout_seconds + 30)
            print("OpenCode unresolved-slot retry return code:", retry_returncode)
        except subprocess.TimeoutExpired:
            print(
                "OpenCode unresolved-slot retry reached the final cutoff; preserving "
                "the last atomically checkpointed submission.json",
                flush=True,
            )
            if retry_process is not None and retry_process.poll() is None:
                try:
                    os.killpg(retry_process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    retry_process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(retry_process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    retry_process.wait(timeout=15)
        finally:
            attach_fallback_hardening_evidence(working / "opencode_retry_records.json")
    else:
        print(
            "Skipping unresolved-slot retry: insufficient time after first pass; "
            f"remaining={retry_remaining_seconds}s required>{retry_minimum_seconds}s",
            flush=True,
        )
'''
    source = _replace_once(
        source,
        '    finally:\n'
        '        attach_fallback_hardening_evidence(working / "opencode_fallback_records.json")\n',
        retry_block,
    )
    return source


def _patch_intro(source: str) -> str:
    marker = "Prepared for inspection only; this artifact is not pushed or submitted."
    replacement = (
        "This v23 coverage candidate keeps the exact four-independent-L4 v20 runtime "
        "but caps each standard xhigh solver at 1,200 seconds and reduces the unused "
        "direct-precommit stage to a one-second, one-token stub. Four workers therefore "
        "have theoretical first-pass capacity for 128 worst-case tasks before small setup overhead, "
        "versus only about 11 tasks under the old 14,400-second ceiling. This is "
        "capacity evidence only, not a score projection. The visible run is restricted "
        "to four historically positive controls for an actual-L4 quality gate; a hidden "
        "competition rerun still enumerates every task in its challenge file.\n\n"
        "The paired GH200 precommit gate passed and permits only the next visible "
        "actual-L4 check. Prepared for inspection only; this artifact is not pushed "
        "or submitted until that exact L4 quality/runtime gate passes."
    )
    return _replace_once(source, marker, replacement)


def _assignment_values(source: str) -> dict[str, object]:
    lines = source.splitlines(keepends=True)
    if not lines or lines[0].strip() != "%%writefile settings.py":
        raise RuntimeError("settings cell header mismatch")
    tree = ast.parse("".join(lines[1:]))
    result: dict[str, object] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                result[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
    return result


def build_notebook() -> dict:
    notebook = v20.build_notebook()
    if len(notebook.get("cells", [])) != 5:
        raise RuntimeError("v20 recovery notebook topology changed")
    notebook["cells"][0]["source"] = v20._lines(_patch_intro(_source(notebook["cells"][0])))
    settings = _patch_settings(_source(notebook["cells"][1]))
    values = _assignment_values(settings)
    for key, expected in POLICY_DELTA.items():
        if values.get(key) != expected:
            raise RuntimeError(f"effective policy mismatch for {key}: {values.get(key)!r}")
    notebook["cells"][1]["source"] = v20._lines(settings)
    notebook["cells"][4]["source"] = v20._lines(_patch_runtime(_source(notebook["cells"][4])))
    v20._with_cell_ids(notebook["cells"])
    notebook.setdefault("metadata", {})["arc2026_v23_coverage"] = {
        "plan_sha256": hashlib.sha256(PLAN.read_bytes()).hexdigest(),
        "base_remote_source_sha256": "85d2e0c04c1fcd18f3ea36b1a82b08473a83e93e4eafdb23d6145d549d71d5e0",
        "push_status": "not_pushed_pending_actual_l4_quality_gate",
        "visible_actual_l4_gate_task_ids": POLICY_DELTA["EVAL_ONLY_KEYS"],
    }
    return notebook


def concatenated_source_sha256(notebook: dict) -> str:
    text = "".join(_source(cell) for cell in notebook["cells"])
    return hashlib.sha256(text.encode()).hexdigest()


def main() -> int:
    notebook = build_notebook()
    OUTPUT_NOTEBOOK.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    print("Wrote", OUTPUT_NOTEBOOK)
    print("Concatenated cell-source SHA256:", concatenated_source_sha256(notebook))
    print("Plan SHA256:", hashlib.sha256(PLAN.read_bytes()).hexdigest())
    print("Push status: not pushed pending actual-L4 quality gate")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
