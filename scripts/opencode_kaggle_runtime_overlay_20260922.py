#!/usr/bin/env python3
"""Overlay the current ensemble/runtime fixes onto a frozen Kaggle bundle.

The NVFP4 quick-conclusion notebooks start from a promoted bundle whose
runner and evaluator are intentionally frozen.  A historical repair helper
then adds the shared generation deadline, but it predates the current
task-budget and ensemble validation fixes.  This module is a small,
build-time-only overlay for that boundary:

* the ensemble module is copied as a whole, so merge/build validation and
  candidate provenance policy cannot drift from the checked-in source;
* only the corrected runner functions and narrow parser options are
  transplanted into the promoted runner;
* the evaluator's deadline guards are added with exact source anchors, while
  preserving the existing evaluator body and its historical deadline patch.

It deliberately does not import or execute the runtime bundle.  Call
``patch_bundle`` after any promoted files have been selected and before the
archive/SHA256SUMS is produced.  The operation is idempotent, which lets a
caller retain an older repair helper for unrelated publication changes.
"""

from __future__ import annotations

import ast
import base64
from collections.abc import Mapping, MutableMapping
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RUNNER_NAME = "scripts/run_nvarc_opencode_fallback.py"
EVALUATOR_NAME = "scripts/eval_opencode_precommit_reconcile_arc2.py"
ENSEMBLE_NAME = "src/modules/nvarc_opencode_ensemble.py"
OPENCODE_RUNNER_NAME = "src/modules/opencode_arc_runner.py"
RELAY_NAME = "src/modules/landlock_rlm_relay_20260908.py"
CAPTURE_NAME = "scripts/capture_openai_http_traffic.py"
DEADLINE_NAME = "scripts/opencode_kaggle_deadline_20260918.py"
PUBLIC2H_NOTEBOOK_NAME = "notebooks/arc2026-opencode-public2h-c16-bounded-20260919.ipynb"
_HISTORICAL_PROOT_FILES = (
    RUNNER_NAME,
    EVALUATOR_NAME,
    OPENCODE_RUNNER_NAME,
)

_RUNNER_FUNCTIONS = ("_evaluate_job", "_bounded_worker_args")
_DEADLINE_HELPER = "from opencode_kaggle_deadline_20260918 import scheduler_stop_unix"
_STAGE_HELPER = "from opencode_kaggle_deadline_20260918 import stage_remaining_seconds"


class OverlayError(ValueError):
    """Raised when a frozen bundle does not match a required source contract."""


def patch_l4_no_write_rescue_launch(source: str) -> str:
    """Give the L4 quick-conclusion residual one finite code-delivery rescue."""
    replacements = {
        '"--no-write-rescue-timeout", "inf"': '"--no-write-rescue-timeout", "180"',
        '"--no-write-rescue-max-steps", "0"': '"--no-write-rescue-max-steps", "3"',
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise OverlayError(f"expected one L4 no-write rescue launch option: {old}")
        source = source.replace(old, new, 1)
    return source


def _text(files: Mapping[str, bytes], name: str) -> str:
    raw = files.get(name)
    if not isinstance(raw, (bytes, bytearray)):
        raise OverlayError(f"bundle is missing byte source {name!r}")
    try:
        return bytes(raw).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise OverlayError(f"bundle source {name!r} is not UTF-8") from exc


def _source(root: Path, name: str) -> str:
    path = root / name
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise OverlayError(f"current source is unavailable: {path}") from exc


def _source_bytes(root: Path, name: str) -> bytes:
    path = root / name
    try:
        return path.read_bytes()
    except OSError as exc:
        raise OverlayError(f"current source is unavailable: {path}") from exc


def _historical_proot_sources(root: Path) -> dict[str, str]:  # noqa: PLR0912
    """Extract the Kaggle-verified PRoot bridge sources from the public2h notebook.

    The promoted quick bundle intentionally comes from a later run that removed
    the bridge from its frozen runner.  Keep the donor explicit and content
    addressed rather than copying a mutable mounted run directory.  This helper
    runs only while a notebook is being built locally; the resulting archive
    contains ordinary Python sources and never imports the donor notebook.
    """
    notebook_path = root / PUBLIC2H_NOTEBOOK_NAME
    try:
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OverlayError(f"historical PRoot donor notebook is unavailable: {notebook_path}") from exc
    constants: dict[str, Any] | None = None
    for cell in notebook.get("cells", []):
        if not isinstance(cell, dict):
            continue
        raw_source = cell.get("source", "")
        source = "".join(raw_source) if isinstance(raw_source, list) else str(raw_source)
        if "BUNDLE_B64" not in source:
            continue
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            if not any(isinstance(target, ast.Name) and target.id == "CONSTANTS" for target in node.targets):
                continue
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError, SyntaxError):
                continue
            if isinstance(value, dict) and isinstance(value.get("BUNDLE_B64"), str):
                constants = value
                break
        if constants is not None:
            break
    if constants is None:
        raise OverlayError(f"historical donor notebook has no literal CONSTANTS bundle: {notebook_path}")
    try:
        packed = gzip.decompress(base64.b64decode(constants["BUNDLE_B64"]))
        with tarfile.open(fileobj=io.BytesIO(packed), mode="r:gz") as archive:
            extracted = {
                member.name: archive.extractfile(member).read()
                for member in archive.getmembers()
                if member.isfile() and member.name in _HISTORICAL_PROOT_FILES
            }
    except (OSError, EOFError, ValueError, tarfile.TarError) as exc:
        raise OverlayError(f"cannot unpack historical PRoot donor notebook: {notebook_path}") from exc
    missing = [name for name in _HISTORICAL_PROOT_FILES if name not in extracted]
    if missing:
        raise OverlayError(f"historical donor bundle is missing PRoot sources: {missing}")
    return {name: raw.decode("utf-8") for name, raw in extracted.items()}


def _top_level_function(source: str, name: str) -> ast.FunctionDef:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise OverlayError(f"cannot parse source while looking for {name}: {exc}") from exc
    matches = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    if len(matches) != 1:
        raise OverlayError(f"expected one top-level function {name!r}, found {len(matches)}")
    return matches[0]


def _replace_top_level_function(target: str, source: str, name: str) -> str:
    """Replace exactly one top-level function using AST line boundaries."""
    target_node = _top_level_function(target, name)
    source_node = _top_level_function(source, name)
    source_lines = source.splitlines(keepends=True)
    replacement = "".join(source_lines[source_node.lineno - 1 : source_node.end_lineno])
    if not replacement.endswith("\n"):
        replacement += "\n"
    target_lines = target.splitlines(keepends=True)
    return (
        "".join(target_lines[: target_node.lineno - 1])
        + replacement
        + "".join(target_lines[target_node.end_lineno :])
    )


def _top_level_function_text(source: str, name: str) -> str:
    node = _top_level_function(source, name)
    lines = source.splitlines(keepends=True)
    replacement = "".join(lines[node.lineno - 1 : node.end_lineno])
    return replacement if replacement.endswith("\n") else replacement + "\n"


def _replace_in_top_level_function(
    source: str,
    name: str,
    old: str,
    new: str,
    *,
    required: bool = True,
) -> str:
    """Apply an exact replacement inside one function only.

    Frozen runners contain repeated metadata anchors. Restricting these small
    edits to the intended function avoids changing a similarly named field in
    the main dispatch path.
    """
    node = _top_level_function(source, name)
    lines = source.splitlines(keepends=True)
    body = "".join(lines[node.lineno - 1 : node.end_lineno])
    count = body.count(old)
    if required and count != 1:
        raise OverlayError(
            f"expected one {name} replacement anchor, found {count}: {old!r}"
        )
    if not count:
        return source
    body = body.replace(old, new, 1)
    return "".join(lines[: node.lineno - 1]) + body + "".join(lines[node.end_lineno :])


def _insert_before_line(source: str, predicate: Any, insertion: str, *, label: str) -> str:
    lines = source.splitlines(keepends=True)
    indices = [index for index, line in enumerate(lines) if predicate(line)]
    if len(indices) != 1:
        raise OverlayError(f"expected one {label} anchor, found {len(indices)}")
    index = indices[0]
    if insertion and not insertion.endswith("\n"):
        insertion += "\n"
    return "".join(lines[:index]) + insertion + "".join(lines[index:])


def _parser_has_option(source: str, option: str) -> bool:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise OverlayError(f"cannot parse runner while checking {option}: {exc}") from exc
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr != "add_argument":
            continue
        if any(isinstance(arg, ast.Constant) and arg.value == option for arg in node.args):
            return True
    return False


def _ensure_import(source: str, import_line: str, *, before_function: str) -> str:
    if import_line in source:
        return source
    return _insert_before_line(
        source,
        lambda line: line.startswith(f"def {before_function}("),
        import_line + "\n",
        label=f"{before_function} definition",
    )


def _ensure_runner_parser_options(source: str) -> str:
    """Add options used by current policy if the promoted parser lacks them."""
    if "--global-stop-unix" not in source:
        source = _insert_before_line(
            source,
            lambda line: line.lstrip().startswith("parser.add_argument(")
            and "--deadline-seconds" in line,
            '    parser.add_argument("--global-stop-unix", type=float, default=float("inf"))\n',
            label="runner global-stop parser",
        )
    if not _parser_has_option(source, "--task-budget-seconds"):
        source = _insert_before_line(
            source,
            lambda line: line.lstrip().startswith("parser.add_argument(")
            and "--no-task-timeout" in line,
            "    parser.add_argument(\n"
            '        "--task-budget-seconds", type=float, default=None,\n'
            '        help="Optional total wall-clock budget for each admitted task, "\n'
            '             "including rescue and repair stages.",\n'
            "    )\n",
            label="runner task-budget parser",
        )
    return source


def _ensure_runner_proot_bridge(source: str, historical: str) -> str:
    """Restore the public2h PRoot RLM CLI, policy, and checkpoint identity."""
    if not _parser_has_option(source, "--proot-rlm-bridge"):
        parser_block = (
            "    parser.add_argument('--proot-rlm-bridge', action='store_true',\n"
            "        help=('Opt in to the host model relay over the hardened PRoot loopback bridge; '\n"
            "              'requires RLM, single-code-only, prompt-only queries, --proot-allow-bash, '\n"
            "              'and the existing offline PRoot policy.'))\n"
        )
        source = _replace_in_top_level_function(
            source,
            "parse_args",
            "    parser.add_argument('--rlm-vision', action='store_true',\n",
            parser_block + "    parser.add_argument('--rlm-vision', action='store_true',\n",
        )

    proot_policy = (
        "    if args.landlock_rlm_bridge and args.proot_rlm_bridge:\n"
        "        raise SystemExit('--landlock-rlm-bridge and --proot-rlm-bridge are mutually exclusive')\n"
        "    if args.proot_rlm_bridge and (\n"
        "        not args.rlm_training_context or not args.single_code_only\n"
        "        or not args.opencode_sandbox or args.sandbox_network_mode != 'proot'\n"
        "        or not args.prompt_only_test_inputs\n"
        "        or not args.proot_allow_bash\n"
        "    ):\n"
        "        raise SystemExit(\n"
        "            '--proot-rlm-bridge requires single-code-only, RLM training context, '\n"
        "            'PRoot sandbox, prompt-only queries, --proot-allow-bash, and '\n"
        "            'the existing offline PRoot policy'\n"
        "        )\n"
    )
    if "--proot-rlm-bridge requires single-code-only, RLM training context" not in source:
        source = _replace_in_top_level_function(
            source,
            "main",
            "    if (args.code_only_phase2_prompt or args.post_code_second_candidate) and not args.single_code_only:\n",
            (
                proot_policy
                + "    if (args.code_only_phase2_prompt or args.post_code_second_candidate) and "
                "not args.single_code_only:\n"
            ),
        )

    manifest_line = '            "proot_rlm_bridge": bool(getattr(args, "proot_rlm_bridge", False)),\n'
    if manifest_line not in _top_level_function_text(source, "_resume_manifest"):
        source = _replace_in_top_level_function(
            source,
            "_resume_manifest",
            '            "proot_native_tools_verified": bool(getattr(args, "proot_native_tools_verified", False)),\n',
            '            "proot_native_tools_verified": bool(getattr(args, "proot_native_tools_verified", False)),\n'
            + manifest_line,
        )
    main_manifest_line = '        "proot_rlm_bridge": bool(getattr(args, "proot_rlm_bridge", False)),\n'
    if main_manifest_line not in _top_level_function_text(source, "main"):
        source = _replace_in_top_level_function(
            source,
            "main",
            '        "proot_native_tools_verified": bool(getattr(args, "proot_native_tools_verified", False)),\n',
            '        "proot_native_tools_verified": bool(getattr(args, "proot_native_tools_verified", False)),\n'
            + main_manifest_line,
        )
    # The donor is intentionally consumed here rather than silently relying on
    # a string copied into this overlay.  It also gives us an early contract
    # check if a future public2h bundle changes the bridge policy.
    if "--proot-rlm-bridge" not in historical or "proot_rlm_bridge" not in historical:
        raise OverlayError("historical runner donor lacks the PRoot RLM bridge contract")
    return source


def _ensure_runner_global_stop(source: str) -> str:
    """Bind the runner's relative deadline to the notebook-wide stop time."""
    source = _ensure_import(
        source,
        _DEADLINE_HELPER,
        before_function="_bounded_worker_args",
    )
    if "stop_at = scheduler_stop_unix(args, started)" not in source:
        anchor = "    args.stop_at_unix = stop_at\n"
        if source.count(anchor) != 1:
            raise OverlayError("expected one runner stop_at_unix assignment")
        source = source.replace(
            anchor,
            "    stop_at = scheduler_stop_unix(args, started)\n" + anchor,
            1,
        )
    if '"global_generation_stop_unix": stop_at' not in source:
        anchor = '    metadata = {\n        **shared_slot_identity(args),\n'
        if source.count(anchor) != 1:
            raise OverlayError("expected one runner metadata anchor")
        source = source.replace(
            anchor,
            anchor + '        "global_generation_stop_unix": stop_at,\n',
            1,
        )
    return source


def _ensure_runner_validation_and_budget_identity(source: str) -> str:
    """Carry slot-report rejection and task-budget identity into old runners."""
    if "    validate_slot_report,\n" not in source:
        import_anchor = "    validate_airv_view_records,\n"
        if source.count(import_anchor) != 1:
            raise OverlayError("expected one runner ensemble import anchor")
        source = source.replace(
            import_anchor,
            import_anchor + "    validate_slot_report,\n",
            1,
        )

    if "baseline_submission=nvarc_submission" not in source:
        guard = (
            "    try:\n"
            "        validate_slot_report(\n"
            "            slot_report,\n"
            "            challenges,\n"
            "            baseline_submission=nvarc_submission,\n"
            "        )\n"
            "    except ValueError as exc:\n"
            "        source = \"frozen\" if args.slot_report is not None else \"generated\"\n"
            "        raise SystemExit(f\"invalid {source} NVARC slot report: {exc}\") from exc\n"
        )
        source = _insert_before_line(
            source,
            lambda line: line == "    slot_summary = summarize_slot_report(slot_report)\n",
            guard,
            label="runner slot-summary validation",
        )

    build_binding = (
        "        allowed_task_ids=allowed_task_ids,\n"
        "        baseline_submission=nvarc_submission,\n"
    )
    if build_binding not in source:
        source = _replace_in_top_level_function(
            source,
            "main",
            "        allowed_task_ids=allowed_task_ids,\n    )\n",
            "        allowed_task_ids=allowed_task_ids,\n"
            "        baseline_submission=nvarc_submission,\n"
            "    )\n",
        )

    if "--task-budget-seconds must be finite and at least 60 seconds" not in source:
        validation = (
            "    if args.task_budget_seconds is not None and (\n"
            "        not math.isfinite(args.task_budget_seconds) or args.task_budget_seconds < 60\n"
            "    ):\n"
            "        raise SystemExit(\"--task-budget-seconds must be finite and at least 60 seconds\")\n"
        )
        source = _replace_in_top_level_function(
            source,
            "main",
            "        args.stage_timeout = float(\"inf\")\n",
            "        args.stage_timeout = float(\"inf\")\n" + validation,
        )

    # The checkpoint manifest is the resume identity.  A changed per-task
    # budget must therefore refuse to reuse old records, even when the outer
    # notebook deadline and model settings are unchanged.
    if '"task_budget_seconds": getattr(args, "task_budget_seconds", None)' not in source:
        source = _replace_in_top_level_function(
            source,
            "_resume_manifest",
            '            "no_task_timeout": bool(getattr(args, "no_task_timeout", False)),\n',
            '            "no_task_timeout": bool(getattr(args, "no_task_timeout", False)),\n'
            '            "task_budget_seconds": getattr(args, "task_budget_seconds", None),\n',
        )
    return source


def _ensure_evaluator_solver_deadlines(source: str, current_source: str) -> str:
    """Use the deadline-aware host solver verifier and bind every call to it."""
    source = _replace_top_level_function(source, current_source, "execute_task_solver")

    # The promoted evaluator has seven host-side execution calls.  Add the
    # absolute notebook stop to each one, including rescue and post-reconcile
    # rechecks.  Regex preserves the varying indentation of nested branches.
    pattern = re.compile(r"^(\s*)test_inputs=host_test_inputs,\n(\s*)\)\s*$", re.MULTILINE)
    source, _count = pattern.subn(
        lambda match: (
            f"{match.group(1)}test_inputs=host_test_inputs,\n"
            f"{match.group(1)}deadline_unix=getattr(args, \"stop_at_unix\", None),\n"
            f"{match.group(2)})"
        ),
        source,
    )
    # Do not silently publish a bundle with a partially patched evaluator.
    final_count = source.count('deadline_unix=getattr(args, "stop_at_unix", None)')
    if final_count != 7:
        raise OverlayError(
            f"expected seven evaluator host-solver deadline anchors, found {final_count}"
        )
    return source


def _ensure_evaluator_proot_bridge(source: str, historical: str) -> str:
    """Restore PRoot bridge routing and fail-closed evaluator policy checks."""
    run_stage_block = (
        "        if bool(getattr(args, 'proot_rlm_bridge', False)):\n"
        "            rlm_options['proot_rlm_bridge'] = True\n"
    )
    run_stage_text = _top_level_function_text(source, "run_stage")
    if "rlm_options['proot_rlm_bridge'] = True" not in run_stage_text:
        source = _replace_in_top_level_function(
            source,
            "run_stage",
            "        if bool(getattr(args, 'landlock_rlm_bridge', False)):\n"
            "            rlm_options['landlock_rlm_bridge'] = True\n",
            "        if bool(getattr(args, 'landlock_rlm_bridge', False)):\n"
            "            rlm_options['landlock_rlm_bridge'] = True\n"
            + run_stage_block,
        )

    proot_validation = (
        "    proot_bridge = bool(getattr(args, 'proot_rlm_bridge', False))\n"
        "    if proot_bridge and (\n"
        "        not rlm_enabled or not bool(getattr(args, 'single_code_only', False))\n"
        "        or not args.opencode_sandbox or sandbox_mode != 'proot'\n"
        "        or not prompt_only_test_inputs\n"
        "        or not bool(getattr(args, 'proot_allow_bash', False))\n"
        "    ):\n"
        "        raise ValueError(\n"
        "            'PRoot RLM bridge requires single-code-only, RLM training context, '\n"
        "            'prompt-only queries, PRoot sandbox, and proot-allow-bash'\n"
        "        )\n"
        "    if landlock_bridge and proot_bridge:\n"
        "        raise ValueError('Landlock and PRoot RLM bridges are mutually exclusive')\n"
    )
    evaluate_text = _top_level_function_text(source, "evaluate_code_only_task")
    if "proot_bridge = bool(getattr(args, 'proot_rlm_bridge', False))" not in evaluate_text:
        source = _replace_in_top_level_function(
            source,
            "evaluate_code_only_task",
            "    if landlock_bridge and (not rlm_enabled or not args.opencode_sandbox\n"
            "                            or sandbox_mode != 'landlock'):\n"
            "        raise ValueError('Landlock RLM bridge requires RLM training context and Landlock sandbox')\n",
            "    if landlock_bridge and (not rlm_enabled or not args.opencode_sandbox\n"
            "                            or sandbox_mode != 'landlock'):\n"
            "        raise ValueError('Landlock RLM bridge requires RLM training context and Landlock sandbox')\n"
            + proot_validation,
        )
    old_rlm_mode = (
        "        if (not prompt_only_test_inputs or not args.opencode_sandbox\n"
        "                or not (sandbox_mode == 'isolated' or (sandbox_mode == 'landlock' and landlock_bridge))):\n"
        "            raise ValueError('RLM training context requires isolated sandbox and "
        "prompt-only queries, or an explicit Landlock RLM bridge with prompt-only queries')\n"
    )
    new_rlm_mode = (
        "        if (not prompt_only_test_inputs or not args.opencode_sandbox\n"
        "                or not (sandbox_mode == 'isolated'\n"
        "                        or (sandbox_mode == 'landlock' and landlock_bridge)\n"
        "                        or (sandbox_mode == 'proot' and proot_bridge))):\n"
        "            raise ValueError('RLM training context requires isolated sandbox and "
        "prompt-only queries, or an explicit PRoot/Landlock RLM bridge with prompt-only queries')\n"
    )
    if old_rlm_mode in _top_level_function_text(source, "evaluate_code_only_task"):
        source = _replace_in_top_level_function(source, "evaluate_code_only_task", old_rlm_mode, new_rlm_mode)
    old_config_bridge = (
        "        if landlock_bridge:\n"
        "            # Native OpenCode inserts this field into a config that lacks it.\n"
        "            # Seed it before freezing the protected fixture so the bridge can\n"
        "            # continue rejecting every in-flight configuration mutation.\n"
        "            native_config_path = scratch_dir / 'opencode.json'\n"
        "            native_config = json.loads(native_config_path.read_text())\n"
        "            native_config.setdefault('$schema', 'https://opencode.ai/config.json')\n"
        "            native_config_path.write_text(json.dumps(native_config, indent=2) + '\\n')\n"
        "            workspace_preflight['landlock_rlm_bridge'] = True\n"
    )
    new_config_bridge = (
        "        if landlock_bridge or proot_bridge:\n"
        "            # Native OpenCode inserts this field into a config that lacks it.\n"
        "            # Seed it before freezing the protected fixture so the bridge can\n"
        "            # continue rejecting every in-flight configuration mutation.\n"
        "            native_config_path = scratch_dir / 'opencode.json'\n"
        "            native_config = json.loads(native_config_path.read_text())\n"
        "            native_config.setdefault('$schema', 'https://opencode.ai/config.json')\n"
        "            native_config_path.write_text(json.dumps(native_config, indent=2) + '\\n')\n"
        "            if landlock_bridge:\n"
        "                workspace_preflight['landlock_rlm_bridge'] = True\n"
        "            if proot_bridge:\n"
        "                workspace_preflight['proot_rlm_bridge'] = True\n"
    )
    if old_config_bridge in _top_level_function_text(source, "evaluate_code_only_task"):
        source = _replace_in_top_level_function(source, "evaluate_code_only_task", old_config_bridge, new_config_bridge)

    parser_block = (
        "    parser.add_argument('--proot-rlm-bridge', action='store_true',\n"
        "        help='Route prompt-only RLM calls through the host-owned loopback bridge inside PRoot.')\n"
    )
    if not _parser_has_option(source, "--proot-rlm-bridge"):
        source = _replace_in_top_level_function(
            source,
            "parse_args",
            '    parser.add_argument("--scratch-root", type=Path, required=True)\n',
            parser_block + '    parser.add_argument("--scratch-root", type=Path, required=True)\n',
        )
    main_policy = (
        "    if args.proot_rlm_bridge and (\n"
        "        not args.rlm_training_context\n"
        "        or not args.single_code_only\n"
        "        or not args.prompt_only_test_inputs\n"
        "        or not args.opencode_sandbox\n"
        "        or args.sandbox_network_mode != \"proot\"\n"
        "        or not args.proot_allow_bash\n"
        "    ):\n"
        "        raise SystemExit(\n"
        "            \"--proot-rlm-bridge requires --rlm-training-context, --single-code-only, \"\n"
        "            \"--prompt-only-test-inputs, --opencode-sandbox, PRoot mode, \"\n"
        "            \"and --proot-allow-bash\"\n"
        "        )\n"
    )
    if "--proot-rlm-bridge requires --rlm-training-context" not in source:
        source = _replace_in_top_level_function(
            source,
            "main",
            '    args.opencode_variant = str(args.opencode_variant).strip()\n',
            main_policy + '    args.opencode_variant = str(args.opencode_variant).strip()\n',
        )
    if "--proot-rlm-bridge" not in historical:
        raise OverlayError("historical evaluator donor lacks the PRoot RLM bridge contract")
    return source


def _ensure_opencode_process_group_safety(source: str, current_source: str) -> str:
    """Avoid killpg races that can turn a completed stage into a failure."""
    if "def _signal_opencode_process_group(" not in source:
        helper = _top_level_function_text(current_source, "_signal_opencode_process_group")
        source = _insert_before_line(
            source,
            lambda line: line.startswith("def terminate_active_opencode_process_groups("),
            helper,
            label="OpenCode process-group terminator",
        )
    if "_signal_opencode_process_group(process_group, sig)" not in source:
        old = "        with contextlib.suppress(ProcessLookupError):\n            os.killpg(process_group, sig)\n"
        if source.count(old) != 1:
            raise OverlayError("expected one active OpenCode process-group kill anchor")
        source = source.replace(old, "        _signal_opencode_process_group(process_group, sig)\n", 1)

    # The frozen runner has six direct stage kills plus one final cleanup kill.
    # Keep the helper's own os.killpg call untouched.
    for sig_name in ("SIGTERM", "SIGKILL"):
        source = source.replace(
            f"os.killpg(process.pid, signal.{sig_name})",
            f"_signal_opencode_process_group(process.pid, signal.{sig_name})",
        )
    source = source.replace(
        "                with contextlib.suppress(ProcessLookupError):\n"
        "                    _signal_opencode_process_group(process.pid, signal.SIGTERM)\n",
        "                _signal_opencode_process_group(process.pid, signal.SIGTERM)\n",
    )
    if "os.killpg(process.pid" in source:
        raise OverlayError("OpenCode runner still has an unguarded process-group kill")
    return source


def _ensure_opencode_proot_bridge(source: str, historical: str) -> str:
    """Add the donor's host-relay route while retaining quick-run guards."""
    function = _top_level_function_text(source, "run_opencode_agent")
    if "proot_rlm_bridge: bool = False" not in function:
        source = _replace_in_top_level_function(
            source,
            "run_opencode_agent",
            "    landlock_rlm_bridge: bool = False,\n",
            "    landlock_rlm_bridge: bool = False,\n"
            "    proot_rlm_bridge: bool = False,\n",
        )
    old_validation = (
        "    if landlock_rlm_bridge and (not sandbox or sandbox_network_mode != \"landlock\"):\n"
        "        raise ValueError(\"Landlock RLM bridge requires sandbox_network_mode='landlock'\")\n"
        "    if landlock_rlm_bridge and landlock_abi_version() < 4:\n"
        "        raise RuntimeError(\"Landlock RLM bridge requires Landlock ABI 4 TCP destination rules\")\n"
        "    relay_available = sandbox and (\n"
        "        sandbox_network_mode == \"isolated\" or (sandbox_network_mode == \"landlock\" and "
        "landlock_rlm_bridge)\n"
        "    )\n"
    )
    new_validation = (
        "    if landlock_rlm_bridge and (not sandbox or sandbox_network_mode != \"landlock\"):\n"
        "        raise ValueError(\"Landlock RLM bridge requires sandbox_network_mode='landlock'\")\n"
        "    if landlock_rlm_bridge and landlock_abi_version() < 4:\n"
        "        raise RuntimeError(\"Landlock RLM bridge requires Landlock ABI 4 TCP destination rules\")\n"
        "    if proot_rlm_bridge and (not sandbox or sandbox_network_mode != \"proot\"):\n"
        "        raise ValueError(\"PRoot RLM bridge requires sandbox_network_mode='proot'\")\n"
        "    if proot_rlm_bridge and not proot_allow_bash:\n"
        "        raise ValueError(\"PRoot RLM bridge requires proot_allow_bash\")\n"
        "    if landlock_rlm_bridge and proot_rlm_bridge:\n"
        "        raise ValueError(\"Landlock and PRoot RLM bridges are mutually exclusive\")\n"
        "    relay_available = sandbox and (\n"
        "        sandbox_network_mode == \"isolated\"\n"
        "        or (sandbox_network_mode == \"landlock\" and landlock_rlm_bridge)\n"
        "        or (sandbox_network_mode == \"proot\" and proot_rlm_bridge)\n"
        "    )\n"
    )
    if old_validation in _top_level_function_text(source, "run_opencode_agent"):
        source = _replace_in_top_level_function(source, "run_opencode_agent", old_validation, new_validation)

    old_relay_context = (
        "    elif sandbox and sandbox_network_mode == \"landlock\" and landlock_rlm_bridge:\n"
    )
    new_relay_context = (
        "    elif sandbox and (\n"
        "        (sandbox_network_mode == \"landlock\" and landlock_rlm_bridge)\n"
        "        or (sandbox_network_mode == \"proot\" and proot_rlm_bridge)\n"
        "    ):\n"
    )
    if old_relay_context in _top_level_function_text(source, "run_opencode_agent"):
        source = _replace_in_top_level_function(source, "run_opencode_agent", old_relay_context, new_relay_context)

    function = _top_level_function_text(source, "run_opencode_agent")
    if "rlm_bridge_port: int | None = None" not in function:
        source = _replace_in_top_level_function(
            source,
            "run_opencode_agent",
            "    landlock_bridge_port: int | None = None\n",
            "    landlock_bridge_port: int | None = None\n"
            "    rlm_bridge_port: int | None = None\n",
        )
    old_bridge_setup = (
        "        if sandbox and sandbox_network_mode == \"landlock\" and landlock_rlm_bridge:\n"
        "            if relay is None or relay.socket_path is None:\n"
        "                raise RuntimeError(\"Landlock RLM bridge requires a running LocalModelRelay\")\n"
        "            bridge = relay_stack.enter_context(_landlock_rlm_bridge(relay.socket_path))\n"
        "            landlock_bridge_port = bridge.port\n"
        "            relay_stack.enter_context(_temporary_landlock_relay_configs(scratch_dir, bridge.relay_url))\n"
    )
    new_bridge_setup = (
        "        bridge_requested = sandbox and (\n"
        "            (sandbox_network_mode == \"landlock\" and landlock_rlm_bridge)\n"
        "            or (sandbox_network_mode == \"proot\" and proot_rlm_bridge)\n"
        "        )\n"
        "        if bridge_requested:\n"
        "            if relay is None or relay.socket_path is None:\n"
        "                raise RuntimeError(\"RLM bridge requires a running LocalModelRelay\")\n"
        "            bridge = relay_stack.enter_context(_landlock_rlm_bridge(relay.socket_path))\n"
        "            rlm_bridge_port = bridge.port\n"
        "            if sandbox_network_mode == \"landlock\":\n"
        "                landlock_bridge_port = bridge.port\n"
        "                relay_stack.enter_context(_temporary_landlock_relay_configs(scratch_dir, bridge.relay_url))\n"
    )
    if old_bridge_setup in _top_level_function_text(source, "run_opencode_agent"):
        source = _replace_in_top_level_function(source, "run_opencode_agent", old_bridge_setup, new_bridge_setup)
    source = _replace_in_top_level_function(
        source,
        "run_opencode_agent",
        "            port = landlock_bridge_port or parsed.port or 80\n",
        "            port = rlm_bridge_port or parsed.port or 80\n",
        required=False,
    )
    proot_relay = (
        "                if proot_rlm_bridge:\n"
        "                    relay_stack.enter_context(\n"
        "                        _temporary_landlock_relay_configs(scratch_dir, bridge.relay_url)\n"
        "                    )\n"
    )
    if "if proot_rlm_bridge:" not in _top_level_function_text(source, "run_opencode_agent"):
        source = _replace_in_top_level_function(
            source,
            "run_opencode_agent",
            "                proot_stage_bash_allowed = enforce_proot_agent_permissions(\n"
            "                    scratch_dir,\n"
            "                    allow_hardened_shell=proot_allow_bash,\n"
            "                    proot_native_tools_verified=proot_native_tools_verified,\n"
            "                )\n",
            "                proot_stage_bash_allowed = enforce_proot_agent_permissions(\n"
            "                    scratch_dir,\n"
            "                    allow_hardened_shell=proot_allow_bash,\n"
            "                    proot_native_tools_verified=proot_native_tools_verified,\n"
            "                )\n"
            + proot_relay,
        )
    function = _top_level_function_text(source, "run_opencode_agent")
    if '"proot_rlm_bridge": bool(proot_rlm_bridge)' not in function:
        source = _replace_in_top_level_function(
            source,
            "run_opencode_agent",
            '            "landlock_rlm_bridge": bool(landlock_rlm_bridge),\n',
            '            "landlock_rlm_bridge": bool(landlock_rlm_bridge),\n'
            '            "proot_rlm_bridge": bool(proot_rlm_bridge),\n'
            '            "rlm_bridge_port": rlm_bridge_port,\n',
        )
    if "proot_rlm_bridge: bool = False" not in historical or "bridge_requested" not in historical:
        raise OverlayError("historical OpenCode donor lacks the PRoot RLM bridge contract")
    return source


def _ensure_opencode_request_buffering(source: str) -> str:
    """Keep relay request prefixes mutable and return exact bytes."""
    if "body_prefix = bytearray(body_prefix)" not in source:
        anchor = "        raw_headers, body_prefix = bytes(buffer).split(delimiter, 1)\n"
        if source.count(anchor) != 1:
            raise OverlayError("expected one OpenCode request-body prefix anchor")
        source = source.replace(anchor, anchor + "        body_prefix = bytearray(body_prefix)\n", 1)
    replacements = {
        "                return raw_headers + delimiter + body_prefix, False":
        "                return raw_headers + delimiter + bytes(body_prefix), False",
        "            body_prefix += chunk":
        "            body_prefix.extend(chunk)",
        "            return raw_headers + delimiter + body_prefix, False":
        "            return raw_headers + delimiter + bytes(body_prefix), False",
        "        return raw_headers + delimiter + body_prefix, True":
        "        return raw_headers + delimiter + bytes(body_prefix), True",
    }
    for old, new in replacements.items():
        source = source.replace(old, new)
    return source


def _ensure_opencode_tmp_workspace(source: str) -> str:
    """Give the isolated OpenCode process a writable, workspace-local /tmp."""
    old_dirs = '    for relative in (".home", ".cache", ".local/share", ".config/opencode"):\n'
    new_dirs = '    for relative in (".home", ".cache", ".local/share", ".config/opencode", ".tmp"):\n'
    if new_dirs not in source:
        if source.count(old_dirs) < 1:
            raise OverlayError("expected one OpenCode sandbox directory anchor")
        source = source.replace(old_dirs, new_dirs, 1)
    if '            "TMPDIR",\n            "/workspace/.tmp",\n' not in source:
        anchor = '            "XDG_CACHE_HOME",\n            "/workspace/.cache",\n'
        if source.count(anchor) != 1:
            raise OverlayError("expected one OpenCode bubblewrap environment anchor")
        source = source.replace(
            anchor,
            anchor
            + '            "--setenv",\n'
            + '            "TMPDIR",\n'
            + '            "/workspace/.tmp",\n'
            + '            "--setenv",\n'
            + '            "TMP",\n'
            + '            "/workspace/.tmp",\n'
            + '            "--setenv",\n'
            + '            "TEMP",\n'
            + '            "/workspace/.tmp",\n',
            1,
        )
    return source


def _ensure_evaluator_global_stop(source: str) -> str:
    """Add deadline checks without replacing the frozen evaluator body."""
    source = _ensure_import(source, _STAGE_HELPER, before_function="run_stage")
    stage_anchor = "        remaining = max(1.0, stage_budget - (time.time() - started))\n"
    if "remaining = stage_remaining_seconds(args, stage_budget - (time.time() - started), time.time())" not in source:
        if source.count(stage_anchor) != 1:
            raise OverlayError("expected one evaluator stage-time anchor")
        source = source.replace(
            stage_anchor,
            "        remaining = stage_remaining_seconds(args, stage_budget - (time.time() - started), time.time())\n"
            '        if remaining <= 0:\n'
            '            model_result = {**model_result, "stop_reason": '
            '"global_or_stage_deadline", "timed_out": True}\n'
            "            break\n",
            1,
        )
    replay_anchor = "        replay_trace, replay_feedback = replay_literal_tool_calls(\n"
    replay_guard = (
        "remaining = stage_remaining_seconds(args, stage_budget - "
        "(time.time() - started), time.time())\n"
        "        if remaining <= 0:\n"
        "            break\n"
        "        replay_trace"
    )
    if replay_guard not in source:
        if source.count(replay_anchor) != 1:
            raise OverlayError("expected one evaluator replay anchor")
        source = source.replace(
            replay_anchor,
            "        remaining = stage_remaining_seconds(args, stage_budget - (time.time() - started), time.time())\n"
            "        if remaining <= 0:\n"
            "            break\n"
            + replay_anchor,
            1,
        )
    old_deadline = (
        "            'deadline_unix': (None if getattr(args, 'no_task_timeout', False)\n"
        "                              else started + float(args.stage_timeout) - 10),"
    )
    new_deadline = (
        "            'deadline_unix': (getattr(args, 'stop_at_unix', None) "
        "if getattr(args, 'no_task_timeout', False)\n"
        "                              else min(getattr(args, 'stop_at_unix', "
        "float('inf')), started + float(args.stage_timeout) - 10)),"
    )
    if new_deadline not in source:
        if source.count(old_deadline) != 1:
            raise OverlayError("expected one evaluator RLM deadline anchor")
        source = source.replace(old_deadline, new_deadline, 1)
    if '"global_generation_stop_unix": getattr(args, "stop_at_unix", None)' not in source:
        anchor = '            "literal_tool_replays": raw_replays,\n'
        if source.count(anchor) != 1:
            raise OverlayError("expected one evaluator result metadata anchor")
        source = source.replace(
            anchor,
            anchor + '            "global_generation_stop_unix": getattr(args, "stop_at_unix", None),\n',
            1,
        )
    return source


def _compile_python_files(files: Mapping[str, bytes]) -> None:
    for name, raw in files.items():
        if not name.endswith(".py"):
            continue
        try:
            compile(raw, name, "exec")
        except SyntaxError as exc:
            raise OverlayError(f"overlay produced invalid Python in {name}: {exc}") from exc


def _update_sha256sums(files: MutableMapping[str, bytes]) -> None:
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(raw).hexdigest()}  {name}\n"
        for name, raw in sorted(files.items())
        if name != "SHA256SUMS"
    ).encode("utf-8")


def patch_bundle(
    files: MutableMapping[str, bytes],
    *,
    source_root: Path | None = None,
) -> MutableMapping[str, bytes]:
    """Apply the current runtime overlay to a frozen bundle mapping.

    ``files`` is updated in place and returned for compatibility with the
    existing notebook builders' ``repair.patch_bundle`` contract.
    """
    if not isinstance(files, MutableMapping):
        raise TypeError("files must be a mutable mapping of archive paths to bytes")
    root = (source_root or ROOT).resolve()

    current_runner = _source(root, RUNNER_NAME)
    current_evaluator = _source(root, EVALUATOR_NAME)
    current_opencode_runner = _source(root, OPENCODE_RUNNER_NAME)
    current_relay = _source_bytes(root, RELAY_NAME)
    current_capture = _source_bytes(root, CAPTURE_NAME)
    current_ensemble = _source_bytes(root, ENSEMBLE_NAME)
    historical_proot = _historical_proot_sources(root)
    target_runner = _text(files, RUNNER_NAME)
    target_evaluator = _text(files, EVALUATOR_NAME)
    target_opencode_runner = _text(files, OPENCODE_RUNNER_NAME)
    _text(files, CAPTURE_NAME)

    # Preserve the promoted runner/evaluator around the small fixes that are
    # known to be portable across the frozen bundle boundary.
    for function_name in _RUNNER_FUNCTIONS:
        target_runner = _replace_top_level_function(
            target_runner, current_runner, function_name
        )
    target_runner = _ensure_runner_parser_options(target_runner)
    target_runner = _ensure_runner_proot_bridge(
        target_runner, historical_proot[RUNNER_NAME]
    )
    target_runner = _ensure_runner_global_stop(target_runner)
    target_runner = _ensure_runner_validation_and_budget_identity(target_runner)
    target_evaluator = _ensure_evaluator_solver_deadlines(target_evaluator, current_evaluator)
    target_evaluator = _ensure_evaluator_proot_bridge(
        target_evaluator, historical_proot[EVALUATOR_NAME]
    )
    target_evaluator = _ensure_evaluator_global_stop(target_evaluator)
    target_opencode_runner = _ensure_opencode_proot_bridge(
        target_opencode_runner, historical_proot[OPENCODE_RUNNER_NAME]
    )
    target_opencode_runner = _ensure_opencode_process_group_safety(
        target_opencode_runner, current_opencode_runner
    )
    target_opencode_runner = _ensure_opencode_request_buffering(target_opencode_runner)
    target_opencode_runner = _ensure_opencode_tmp_workspace(target_opencode_runner)

    files[RUNNER_NAME] = target_runner.encode("utf-8")
    files[EVALUATOR_NAME] = target_evaluator.encode("utf-8")
    files[OPENCODE_RUNNER_NAME] = target_opencode_runner.encode("utf-8")
    # The relay implementation is required by the restored PRoot bridge.  A
    # mounted promoted bundle may predate that module, so stage the audited
    # source whenever it is absent (or stale) instead of leaving an import
    # failure for Kaggle runtime.
    files[RELAY_NAME] = current_relay
    files[CAPTURE_NAME] = current_capture
    files[ENSEMBLE_NAME] = current_ensemble
    deadline_path = root / DEADLINE_NAME
    if not deadline_path.is_file():
        raise OverlayError(f"deadline helper is unavailable: {deadline_path}")
    files[DEADLINE_NAME] = deadline_path.read_bytes()
    _compile_python_files(files)
    _update_sha256sums(files)
    return files


__all__ = ["OverlayError", "patch_bundle"]
