#!/usr/bin/env python3
"""Evaluate ARC with a precommitted manual grid, code candidate, and reconciliation turn."""

from __future__ import annotations

import argparse
import ast
from collections.abc import Mapping
import contextlib
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable
from urllib import error as urllib_error
from urllib import request as urllib_request
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from arc_eval_parse import parse_grid_from_text  # noqa: E402
from src.modules import opencode_arc_runner as harness  # noqa: E402
from src.modules import opencode_arc_efficiency as efficiency


DEFAULT_CHALLENGES = (
    ROOT / "dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json"
)
DEFAULT_SOLUTIONS = ROOT / "dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_solutions.json"
DEFAULT_ITEMS = "221dfab4:0,78332cb0:1"

TRAIN_ONLY_TESTS = harness.TESTS_TEMPLATE


_RLM_HELPER_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
DEFAULT_RLM_HELPER_WALL_SECONDS = 90.0
DEFAULT_RLM_HELPER_MAX_TOKENS = 8192
MAX_RLM_HELPER_MAX_TOKENS = 32768


def parse_rlm_helper_wall_seconds(value: str | float | int | None) -> float | None:
    """Parse the opt-in helper wall budget; ``none`` explicitly uncaps it."""
    if value is None:
        return None
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"none", "inf", "infinity", "uncapped"}:
            return None
        value = normalized
    try:
        seconds = float(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            "helper wall seconds must be a positive number or none"
        ) from exc
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError(
            "helper wall seconds must be a positive number or none"
        )
    return seconds


def rlm_helper_wall_seconds(args: argparse.Namespace) -> float | None:
    """Canonicalize the helper wall setting for config and resume identity.

    Older test/programmatic Namespaces may not contain the new field.  Treat
    that absence as the historical 90-second default, while preserving an
    explicit ``None`` as the uncapped experiment setting.
    """
    values = vars(args) if hasattr(args, "__dict__") else {}
    if "rlm_helper_wall_seconds" not in values:
        return DEFAULT_RLM_HELPER_WALL_SECONDS
    raw = values["rlm_helper_wall_seconds"]
    if raw is None:
        return None
    try:
        return parse_rlm_helper_wall_seconds(raw)
    except argparse.ArgumentTypeError as exc:
        raise ValueError(str(exc)) from exc


def parse_opencode_bash_timeout_ms(value: str | int) -> int:
    try:
        if isinstance(value, bool):
            raise ValueError("boolean is not a timeout")
        milliseconds = int(str(value).strip())
        harness.native_bash_timeout_env(milliseconds)
        return milliseconds
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def native_bash_timeout_identity(args: argparse.Namespace) -> dict[str, int]:
    raw = getattr(args, "opencode_bash_default_timeout_ms", None)
    if raw is None:
        return {}
    return {"opencode_bash_default_timeout_ms": parse_opencode_bash_timeout_ms(raw)}


def early_runnable_hypothesis_identity(args: argparse.Namespace) -> dict[str, Any]:
    """Return content-bound identity for the opt-in early runnable checkpoint."""
    values = vars(args) if hasattr(args, "__dict__") else {}
    enabled = values.get("early_runnable_hypothesis", False)
    if type(enabled) is not bool:
        raise ValueError("early_runnable_hypothesis must be a boolean")
    if not enabled:
        return {}
    if not bool(getattr(args, "autonomous_artifact_contract", False)):
        raise ValueError("--early-runnable-hypothesis requires --autonomous-artifact-contract")
    from arc_opencode_autonomous_contract import (
        EARLY_RUNNABLE_HYPOTHESIS_SCHEMA,
        EARLY_RUNNABLE_HYPOTHESIS_SHA256,
        effective_autonomous_artifact_contract,
    )
    effective_sha256 = hashlib.sha256(
        effective_autonomous_artifact_contract(early_runnable_hypothesis=True).encode("utf-8")
    ).hexdigest()
    return {
        "early_runnable_hypothesis": True,
        "early_runnable_hypothesis_schema": EARLY_RUNNABLE_HYPOTHESIS_SCHEMA,
        "early_runnable_hypothesis_sha256": EARLY_RUNNABLE_HYPOTHESIS_SHA256,
        "early_runnable_hypothesis_effective_prompt_sha256": effective_sha256,
    }


def autonomous_artifact_identity(args: argparse.Namespace) -> dict[str, Any]:
    early_identity = early_runnable_hypothesis_identity(args)
    if not getattr(args, "autonomous_artifact_contract", False):
        return {}
    from arc_opencode_autonomous_contract import AUTONOMOUS_ARTIFACT_CONTRACT, CONTRACT_SCHEMA
    identity: dict[str, Any] = {
        "autonomous_artifact_contract": CONTRACT_SCHEMA,
        "autonomous_artifact_contract_sha256": hashlib.sha256(
            AUTONOMOUS_ARTIFACT_CONTRACT.encode("utf-8")
        ).hexdigest(),
    }
    identity.update(early_identity)
    return identity


def native_repl_tool_identity(args: argparse.Namespace) -> dict[str, Any]:
    if not getattr(args, "rlm_native_repl_tool", False):
        return {}
    from arc_opencode_repl_tool import TOOL_SOURCE, TOOL_INSTRUCTION, DIRECT_CELL_PROMPT, _runtime_root
    from arc_opencode_repl_runtime import runtime_manifest
    runtime_sha256 = getattr(args, '_native_repl_runtime_sha256', None)
    if runtime_sha256 is None:
        runtime_sha256 = runtime_manifest(_runtime_root(None))['sha256']
        args._native_repl_runtime_sha256 = runtime_sha256
    identity = {
        "rlm_native_repl_tool": True,
        "rlm_native_repl_runtime_sha256": runtime_sha256,
        "rlm_native_repl_tool_sha256": hashlib.sha256(TOOL_SOURCE.encode()).hexdigest(),
        "rlm_native_repl_instruction_sha256": hashlib.sha256(TOOL_INSTRUCTION.encode()).hexdigest(),
    }
    prompt_mode = getattr(args, 'rlm_native_repl_prompt', 'append')
    if prompt_mode not in ('append', 'direct'):
        raise ValueError('Unknown native REPL prompt mode')
    if prompt_mode == 'direct':
        identity.update({
            'rlm_native_repl_prompt': 'direct',
            'rlm_native_repl_cell_prompt_sha256': hashlib.sha256(DIRECT_CELL_PROMPT.encode()).hexdigest(),
        })
    return identity


def native_compaction_continue_identity(args: argparse.Namespace) -> dict[str, Any]:
    """Return the content-bound identity for the optional continuation plugin.

    The plugin is deliberately not enabled by changing ``opencode.json``.  A
    caller stages the exact source into the task workspace and the backend
    mounts that one file read-only.  Computing the digest here also binds
    resume manifests before any per-task workspace exists.
    """
    if not bool(getattr(args, "native_compaction_continue", False)):
        return {}
    if not bool(getattr(args, "opencode_sandbox", False)) or getattr(
        args, "sandbox_network_mode", "isolated"
    ) != "isolated":
        raise ValueError(
            "--native-compaction-continue requires --opencode-sandbox and isolated mode"
        )
    from arc_opencode_compaction_continue import ARC_CONTINUE, DEFAULT_CONTINUE, plugin_source

    expected_sha256 = hashlib.sha256(plugin_source().encode("utf-8")).hexdigest()
    configured_sha256 = getattr(args, "_native_compaction_continue_plugin_sha256", None)
    if configured_sha256 is not None and configured_sha256 != expected_sha256:
        raise ValueError("native compaction continuation plugin digest does not match the pinned source")
    args._native_compaction_continue_plugin_sha256 = expected_sha256
    return {
        "native_compaction_continue": True,
        "native_compaction_continue_plugin_sha256": expected_sha256,
        "native_compaction_continue_plugin_path": ".opencode/plugins/arc-compaction-continue.js",
        "native_compaction_continue_plugin_scope": (
            "Exact marked synthetic continuation only; no query labels"
        ),
        "native_compaction_continue_default_sha256": hashlib.sha256(
            DEFAULT_CONTINUE.encode("utf-8")
        ).hexdigest(),
        "native_compaction_continue_replacement_sha256": hashlib.sha256(
            ARC_CONTINUE.encode("utf-8")
        ).hexdigest(),
    }


def stage_native_compaction_continue_plugin(
    scratch_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Stage the pinned project plugin before the runner freezes the workspace."""
    identity = native_compaction_continue_identity(args)
    if not identity:
        return {}
    from arc_opencode_compaction_continue import seed_compaction_continue_plugin

    plugin_parent = scratch_dir / ".opencode/plugins"
    for parent in (scratch_dir / ".opencode", plugin_parent):
        if parent.is_symlink() or (parent.exists() and not parent.is_dir()):
            raise RuntimeError(f"unsafe native compaction continuation plugin parent: {parent}")
    plugin_path = plugin_parent / "arc-compaction-continue.js"
    if plugin_path.is_symlink() or (plugin_path.exists() and not plugin_path.is_file()):
        raise RuntimeError(f"unsafe existing native compaction continuation plugin: {plugin_path}")
    receipt = seed_compaction_continue_plugin(scratch_dir)
    if plugin_path.is_symlink() or not plugin_path.is_file():
        raise RuntimeError("native compaction continuation plugin was not staged as a regular file")
    observed_sha256 = hashlib.sha256(plugin_path.read_bytes()).hexdigest()
    if observed_sha256 != identity["native_compaction_continue_plugin_sha256"]:
        raise RuntimeError(
            "staged native compaction continuation plugin digest does not match the pinned source"
        )
    if receipt.get("sha256") != observed_sha256:
        raise RuntimeError("native compaction continuation receipt digest mismatch")
    return {**identity, **receipt, "staged": True}


def configure_autonomous_artifact(scratch_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    """Opt in without replacing the native provider prompt or changing budgets."""
    identity = autonomous_artifact_identity(args)
    if not identity:
        return {}
    from arc_opencode_autonomous_contract import (
        effective_autonomous_artifact_contract, write_autonomous_artifact_config,
    )
    instruction_name = "autonomous-artifact-contract.txt"
    contract = effective_autonomous_artifact_contract(
        early_runnable_hypothesis=bool(getattr(args, "early_runnable_hypothesis", False))
    )
    (scratch_dir / instruction_name).write_text(contract + "\n", encoding="utf-8")
    receipt = write_autonomous_artifact_config(
        scratch_dir / "opencode.json", instruction_path="./" + instruction_name,
        contract=contract,
    )
    return {**identity, "config_receipt": receipt}


def parse_rlm_helper_max_tokens(value: str | float | int | None) -> int:
    """Parse the explicit depth-one helper output-token cap.

    The historical 8192-token cap remains the default.  ``32768`` is the
    largest supported opt-in because the serving admission plan must reserve
    the full prompt plus output allowance before a run starts.
    """
    if value is None:
        return DEFAULT_RLM_HELPER_MAX_TOKENS
    if isinstance(value, bool):
        raise argparse.ArgumentTypeError(
            f"helper max tokens must be an integer from 1 through {MAX_RLM_HELPER_MAX_TOKENS}"
        )
    if isinstance(value, float) and not value.is_integer():
        raise argparse.ArgumentTypeError(
            f"helper max tokens must be an integer from 1 through {MAX_RLM_HELPER_MAX_TOKENS}"
        )
    try:
        normalized = int(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            f"helper max tokens must be an integer from 1 through {MAX_RLM_HELPER_MAX_TOKENS}"
        ) from exc
    if not 0 < normalized <= MAX_RLM_HELPER_MAX_TOKENS:
        raise argparse.ArgumentTypeError(
            f"helper max tokens must be an integer from 1 through {MAX_RLM_HELPER_MAX_TOKENS}"
        )
    return normalized


def rlm_helper_max_tokens(args: argparse.Namespace) -> int:
    """Canonicalize the helper output cap for config and resume identity."""
    values = vars(args) if hasattr(args, "__dict__") else {}
    raw = values.get("rlm_helper_max_tokens", DEFAULT_RLM_HELPER_MAX_TOKENS)
    try:
        return parse_rlm_helper_max_tokens(raw)
    except argparse.ArgumentTypeError as exc:
        raise ValueError(str(exc)) from exc


def rlm_runtime_budget_notice(args: argparse.Namespace) -> str:
    """Expose opted-in runtime limits without changing historical prompts."""
    tokens = rlm_helper_max_tokens(args)
    wall = rlm_helper_wall_seconds(args)
    bash = native_bash_timeout_identity(args).get('opencode_bash_default_timeout_ms')
    if (tokens == DEFAULT_RLM_HELPER_MAX_TOKENS
            and wall == DEFAULT_RLM_HELPER_WALL_SECONDS and bash is None):
        return ''
    wall_text = 'no helper-specific wall cap' if wall is None else f'{wall:g} seconds'
    notice = (f'Current runtime settings: each helper has an output cap of {tokens} tokens '
              f'and {wall_text}.')
    if bash is not None:
        notice += (f' The native Bash default timeout is {bash / 1000:g} seconds when '
                   'the tool call omits timeout. A per-call timeout overrides that default; '
                   'a shorter timeout can end the command before the helper returns.')
    notice += ' Task deadlines and transport limits still apply.'
    return notice


def rlm_helper_identity(args: argparse.Namespace) -> dict[str, str]:
    """Validate and canonicalize the optional depth-one helper endpoint.

    The helper is reachable only through the host-owned loopback relay.  Keep
    this validation at the evaluator boundary as well as in the relay so a
    malformed or non-RLM resume cannot silently acquire a second model path.
    An empty result is intentional: old runs without the opt-in retain their
    previous checkpoint identity and metadata shape.
    """
    raw_base_url = getattr(args, "rlm_helper_base_url", None)
    raw_model_id = getattr(args, "rlm_helper_model_id", None)
    if raw_base_url is None and raw_model_id is None:
        return {}
    if (raw_base_url is None) != (raw_model_id is None):
        raise ValueError(
            "--rlm-helper-base-url and --rlm-helper-model-id must be supplied together"
        )
    if not bool(getattr(args, "rlm_training_context", False)):
        raise ValueError("RLM helper endpoint requires --rlm-training-context")
    base_url = str(raw_base_url).strip().rstrip("/")
    model_id = str(raw_model_id).strip()
    if not base_url:
        raise ValueError("--rlm-helper-base-url must be non-empty")
    if not model_id:
        raise ValueError("--rlm-helper-model-id must be non-empty")
    parsed = urlparse(base_url)
    try:
        parsed_port = parsed.port
    except ValueError as exc:
        raise ValueError("--rlm-helper-base-url must contain a valid port") from exc
    if (
        parsed.scheme.lower() != "http"
        or parsed.hostname not in _RLM_HELPER_LOOPBACK_HOSTS
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or not parsed.netloc
        or parsed.path not in {"", "/", "/v1", "/v1/"}
        or parsed_port == 0
    ):
        raise ValueError(
            "--rlm-helper-base-url must be an HTTP loopback endpoint "
            "(127.0.0.1, localhost, or ::1) with no arbitrary path"
        )
    # LocalModelRelay connects to the host/port and supplies the API path
    # itself.  Canonicalize equivalent root or /v1 spellings so checkpoint
    # identity reflects the endpoint that is actually contacted.
    host = parsed.hostname or ""
    authority = f"[{host}]" if ":" in host else host
    if parsed_port is not None:
        authority += f":{parsed_port}"
    canonical_base_url = f"http://{authority}"
    return {
        "rlm_helper_base_url": canonical_base_url,
        "rlm_helper_model_id": model_id,
    }


DETAILED_TRAIN_ONLY_TESTS = r'''"""Verify solver.transform on training pairs with bounded diagnostics.

The diagnostics below contain only supplied training labels.  Test inputs are
never loaded or executed by this verifier.
"""
import json
from pathlib import Path

from solver import transform


def normalize_grid(value):
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"grid must be a list/tuple, got {type(value).__name__}")
    rows = [list(row) for row in value]
    if rows and any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("grid rows must have equal width")
    return rows


def shape(grid):
    return [len(grid), len(grid[0]) if grid else 0]


data = json.loads(Path("arc_data.json").read_text())
failures = []
for pair_index, pair in enumerate(data["train"]):
    original = [list(row) for row in pair["input"]]
    supplied = [list(row) for row in original]
    expected = normalize_grid(pair["output"])
    try:
        actual = normalize_grid(transform(supplied))
    except Exception as exc:
        failures.append(f"training pair {pair_index}: ERROR {type(exc).__name__}: {exc}")
        continue
    if supplied != original:
        failures.append(f"training pair {pair_index}: transform mutated its input")
    if actual == expected:
        continue
    if shape(actual) != shape(expected):
        failures.append(
            f"training pair {pair_index}: SHAPE expected={shape(expected)} actual={shape(actual)}"
        )
        continue
    differences = []
    matches = 0
    total = sum(len(row) for row in expected)
    for row_index, expected_row in enumerate(expected):
        for column_index, expected_cell in enumerate(expected_row):
            actual_cell = actual[row_index][column_index]
            if actual_cell == expected_cell:
                matches += 1
            elif len(differences) < 12:
                differences.append(
                    [row_index, column_index, expected_cell, actual_cell]
                )
    failures.append(
        f"training pair {pair_index}: MISMATCH matched={matches}/{total} "
        f"accuracy={matches / max(1, total):.4f} "
        f"first_differences=[row,column,expected,actual]{differences}"
    )

if failures:
    print("FAILED on training pairs (training labels only):")
    print("\n".join(failures))
    raise SystemExit("training verification failed")
print(f"ALL {len(data['train'])} training pairs: PASSED")
print("TRAINING_ONLY_VERIFICATION=true")
print("No test input was executed.")
'''

ATOMIC_TRAINING_SCORE_SCRIPT = r'''"""Score one candidate only on immutable training pairs."""
import json
from pathlib import Path


def normalized_grid(value):
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"grid must be list/tuple, got {type(value).__name__}")
    rows = [list(row) for row in value]
    if rows and any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("grid rows must have equal width")
    return rows


def shape(value):
    return [len(value), len(value[0]) if value else 0]


report = {
    "compile_ok": False,
    "exact_pairs": 0,
    "total_pairs": 0,
    "minimum_pair_accuracy": 0.0,
    "mean_pair_accuracy": 0.0,
    "input_mutations": 0,
    "first_differences": [],
    "errors": [],
    "training_only": True,
    "test_inputs_executed": False,
}
data = json.loads(Path("arc_data.json").read_text())
pairs = data["train"]
report["total_pairs"] = len(pairs)
try:
    solver_path = Path("solver.py")
    source = solver_path.read_text()
    compiled = compile(source, str(solver_path), "exec")
    namespace = {
        "__name__": "atomic_candidate_solver",
        "__file__": str(solver_path),
    }
    exec(compiled, namespace)
    report["compile_ok"] = True
    transform = namespace["transform"]
    if not callable(transform):
        raise TypeError("transform is not callable")
except BaseException as exc:
    report["errors"].append(f"compile_or_import:{type(exc).__name__}:{exc}"[:500])
else:
    accuracies = []
    for pair_index, pair in enumerate(pairs):
        original = normalized_grid(pair["input"])
        supplied = [list(row) for row in original]
        expected = normalized_grid(pair["output"])
        try:
            actual = normalized_grid(transform(supplied))
        except BaseException as exc:
            accuracies.append(0.0)
            report["errors"].append(
                f"pair{pair_index}:{type(exc).__name__}:{exc}"[:500]
            )
            continue
        if supplied != original:
            report["input_mutations"] += 1
        if actual == expected and supplied == original:
            report["exact_pairs"] += 1
            accuracies.append(1.0)
            continue
        if shape(actual) != shape(expected):
            accuracies.append(0.0)
            if len(report["first_differences"]) < 12:
                report["first_differences"].append(
                    {
                        "pair": pair_index,
                        "kind": "shape",
                        "expected": shape(expected),
                        "actual": shape(actual),
                    }
                )
            continue
        matches = 0
        total = sum(len(row) for row in expected)
        for row_index, expected_row in enumerate(expected):
            for column_index, expected_cell in enumerate(expected_row):
                actual_cell = actual[row_index][column_index]
                if actual_cell == expected_cell:
                    matches += 1
                elif len(report["first_differences"]) < 12:
                    report["first_differences"].append(
                        [pair_index, row_index, column_index, expected_cell, actual_cell]
                    )
        accuracies.append(matches / max(1, total))
    if accuracies:
        report["minimum_pair_accuracy"] = round(min(accuracies), 6)
        report["mean_pair_accuracy"] = round(sum(accuracies) / len(accuracies), 6)
report["full_pass"] = bool(
    report["compile_ok"]
    and report["total_pairs"] > 0
    and report["exact_pairs"] == report["total_pairs"]
    and report["input_mutations"] == 0
)
print("ATOMIC_COMMIT_RESULT=" + json.dumps(report, sort_keys=True, separators=(",", ":")))
'''

PRECOMMIT_PROMPT = """Solve this ARC task directly before any solver is written or executed.

Reason from the training examples and infer one transformation that applies to every test
input in this task. You have no tools, files, programs, network access, or solver output.
Do not propose code. End with exactly `FINAL ANSWERS: {"test_outputs": [...]}` where the
list contains one rectangular JSON grid of integer colors 0-9 per test input, in the given
order. These independent answers will be frozen before the executable solver phase starts.
"""

PRECOMMIT_FORMAT_REPAIR_PROMPT = """Your direct ARC answer could not be parsed as the required JSON.

This is still the no-tools precommit phase: no solver has been written or executed, and no
solver output is available. Re-emit the direct answers for all {expected_count} test inputs as
one valid JSON object. Preserve the intended cell values. The outer `test_outputs` list must
contain exactly {expected_count} separate rectangular grids; every grid is a list of row lists;
every cell is an unquoted integer 0-9. End with exactly
`FINAL ANSWERS: {{"test_outputs": [GRID_0, GRID_1, ...]}}` and no text afterward.
"""

SOLVER_PROMPT = """Phase 2: independently implement the transformation.

A separate set of manual answers is frozen outside this workspace and is intentionally unavailable
to you during this phase. Do not seek or reconstruct it. Implement def transform(grid) in
solver.py from the training examples. The same function must handle every test input in the
task. Run only `python3 tests.py`; that verifier checks training pairs and deliberately never
executes the solver on any test input. Do not run solver.transform on test inputs through
any other command and do not print test predictions. Iterate until
all training pairs pass, then stop. A separate host-side sandbox will execute the final
solver only after your turn ends. As soon as `python3 tests.py` passes, write
`{"training_verified": true}` to solver_done.json and stop.
"""

CODE_ONLY_PROMPT = """Implement the ARC transformation as executable code.

Read the supplied training examples and all test inputs, then implement def transform(grid) in
solver.py. Run only `python3 tests.py`; it checks the training pairs and deliberately never
executes the solver on test inputs. The exact same function must be used for every test
input. Do not run solver.transform on test inputs or print test predictions. Iterate until
every training pair passes. Then write
`{"training_verified": true}` to solver_done.json and stop. A separate host sandbox will
execute the final shared solver on all test inputs only after your turn ends.
"""

EARLY_SOURCE_PROMPT_ADDENDUM = (
    "Keep a runnable version of your current transformation hypothesis in solver.py during "
    "exploration, even while some training examples fail. Check and refine it with python3 "
    "tests.py, updating solver.py as your hypothesis improves."
)
EARLY_SOURCE_PROMPT_SHA256 = hashlib.sha256(
    EARLY_SOURCE_PROMPT_ADDENDUM.encode("utf-8")
).hexdigest()

ATOMIC_COMMIT_PROMPT_ADDENDUM = """This treatment uses one atomic mutation tool.

Read the workspace normally, but change solver.py only by calling `commit_solver` with the
complete Python source. Generic write, edit, patch, and shell tools are disabled. Each commit
is compiled and evaluated only against the supplied training demonstrations in a separate
host sandbox. Use the returned exact-pair, cell-accuracy, and bounded-difference deltas to
refine the shared transform. The host preserves the best-scoring solver and stops the stage
immediately on a full demonstration pass. Never execute or infer feedback from test outputs.
"""

SOLVER_TOOL_FIRST_REQUIREMENT = """After the initial workspace reads,
your next tool phase must replace the stub in `solver.py` with a rough executable hypothesis
and run `python3 tests.py`. Keep refining `solver.py`; do not spend multiple analysis rounds
only creating auxiliary scripts. Work from the current workspace using relative file paths;
do not probe absolute host paths.
"""

ARC2_AGENT_SKILL_VERSION = "arc2-executable-induction-v1"

STRUCTURED_SYNTHESIS_REQUIREMENT = """Use a compact explorer-definer-refiner workflow with the
ARC-2 executable-induction skill.

Build a compact evidence ledger before extended coding: infer palette roles relative to the
dominant background; classify the output constructor (same-canvas edit, crop/extract, canonical
redraw, recompose, count/encode, or path completion); compare shape, changed-cell extent, color
counts, and 4- versus 8-connected objects; and describe each demonstration's transformation in
one sentence. Represent objects by reusable structure such as masks, holes/containment, rigid
footprints, repeated cross-sections, symmetry, alignment, and relative order.

Maintain at least two coherent rule families and at least two plausible hypotheses, and name the
evidence that rejects each loser.
Prefer the shortest relational rule whose parameters come from the current input. Penalize
arbitrary coordinates, fixed dimensions, example-specific branches, memorized grids, and
unexplained tie-breakers. A perfect training fit is necessary but is not proof of generalization.

Replace the solver stub with a provisional executable hypothesis by your sixth tool call, run
`python3 tests.py`, and refine from its training-only diagnostics. A wrong shape means revisit the
output constructor; widespread cell errors mean reject the rule family; localized errors suggest
object selection, connectivity, ordering, boundary termination, overlap precedence, or periodic
phase. Do not spend the budget building throwaway analysis scripts.

After all demonstrations pass, run an ambiguity audit before stopping: identify the nearest
alternative and the training evidence that rejects it; remove code branches unsupported by an
observed relation; and inspect the visible test-input object counts, topology, orientations,
sizes, and arrangements conceptually without copying or executing those inputs; do not execute
the solver on those test inputs. If the test
structure enters an unobserved regime, simplify the primary rule or preserve a coherent fallback
instead of inventing a tie-breaker. Apply only hypothesis-justified metamorphic checks to the
training pairs (for example color renaming, translation, padding, reflection, or rotation); do
not assume equivariance without evidence. Use color/translation/rotation/size invariance only when
the demonstrations support it. Report the chosen rule, rejected alternatives, exact training
status, remaining ambiguity, and reusable tactics. Re-run the immutable training verifier, then
let the host execute tests.
"""

ARC2_AGENT_SKILL_SHA256 = hashlib.sha256(STRUCTURED_SYNTHESIS_REQUIREMENT.encode("utf-8")).hexdigest()

NO_WRITE_RESCUE_PROMPT = """The initial exploration budget ended before solver.py was changed.

Commit the best current hypothesis now. Read the existing training-only workspace only as needed,
replace the stub in solver.py on your first edit-capable tool call, and immediately run
`python3 tests.py`. Use its training-only diagnostics to make bounded repairs. Prefer the simplest
rule supported across all demonstrations; do not create auxiliary analysis scripts, do not execute
the solver on test inputs, and do not print test predictions. When all training pairs pass, write
`{"training_verified": true, "no_write_rescue": true}` to solver_done.json and stop.
"""

TERMINAL_ARTIFACT_RECOVERY_PROMPT = """This is the final autonomous code stage and no interactive user is available.

Save the best current general transformation hypothesis now in solver.py. Use the native
workspace read, write, edit, and bash tools; do not answer with a code block in place of
editing the file. Run the unchanged training-only verifier `python3 tests.py` exactly once,
report its result briefly, and stop. Do not begin another repair or exploration cycle. Do not
inspect, execute, copy, or specialize on query inputs, task IDs, query answers, labels, or
scores. Do not ask for clarification.
"""


def _terminal_artifact_recovery_settings(args: argparse.Namespace) -> dict[str, Any]:
    """Validate and identify the opt-in unbounded terminal artifact recovery.

    The recovery is deliberately admitted only for a single-code run with no
    task/scheduler deadline.  It must never silently turn a bounded fallback
    worker into an unbounded one.
    """
    if not bool(getattr(args, "terminal_artifact_recovery", False)):
        return {}
    if not bool(getattr(args, "single_code_only", False)):
        raise ValueError("--terminal-artifact-recovery requires --single-code-only")
    if not bool(getattr(args, "no_task_timeout", False)):
        raise ValueError("--terminal-artifact-recovery requires --no-task-timeout")
    stage_timeout = getattr(args, "stage_timeout", None)
    try:
        stage_is_unbounded = math.isinf(float(stage_timeout)) and float(stage_timeout) > 0
    except (TypeError, ValueError):
        stage_is_unbounded = False
    if not stage_is_unbounded:
        raise ValueError("--terminal-artifact-recovery requires an unbounded stage timeout")
    def scheduler_float(name: str, raw: Any) -> float:
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"--terminal-artifact-recovery requires a valid {name}") from exc
        if math.isnan(value) or value == float("-inf"):
            raise ValueError(f"--terminal-artifact-recovery rejects invalid {name}")
        return value

    deadline_seconds = scheduler_float("scheduler deadline", getattr(args, "deadline_seconds", 0))
    if math.isfinite(deadline_seconds) and deadline_seconds != 0:
        raise ValueError("--terminal-artifact-recovery forbids a finite scheduler deadline")
    stop_at_unix = scheduler_float("scheduler stop time", getattr(args, "stop_at_unix", float("inf")))
    if stop_at_unix != float("inf"):
        raise ValueError("--terminal-artifact-recovery requires no finite scheduler stop time")
    if bool(getattr(args, "scheduler_deadline_clamped", False)):
        raise ValueError("--terminal-artifact-recovery cannot run under a clamped scheduler deadline")
    remaining = getattr(args, "scheduler_remaining_seconds_at_dispatch", None)
    if remaining is not None:
        remaining_seconds = scheduler_float("dispatch window", remaining)
        if remaining_seconds != float("inf"):
            raise ValueError("--terminal-artifact-recovery requires no finite dispatch window")
    if float(getattr(args, "no_write_rescue_timeout", 0) or 0) > 0:
        raise ValueError("--terminal-artifact-recovery is mutually exclusive with --no-write-rescue-timeout")
    if float(getattr(args, "code_delivery_reserve_seconds", 0) or 0) > 0:
        raise ValueError("--terminal-artifact-recovery is mutually exclusive with reserved code delivery")
    return {
        "terminal_artifact_recovery": True,
        "terminal_artifact_recovery_mode": "normal_solver_stage_once",
        "terminal_artifact_recovery_timeout": "unbounded",
        "terminal_artifact_recovery_max_agent_steps": 0,
        "terminal_artifact_recovery_max_unmodified_solver_steps": 0,
    }


def _normal_solver_stage_termination(stage: Any) -> tuple[bool, str]:
    """Return whether a solver stage ended normally and can be resumed safely."""
    if not isinstance(stage, dict):
        return False, "missing_solver_stage"
    model_result = stage.get("model_result")
    if not isinstance(model_result, dict):
        return False, "missing_model_result"
    audit = stage.get("audit")
    for evidence in (stage, model_result, audit if isinstance(audit, dict) else None):
        if not isinstance(evidence, dict):
            continue
        if evidence.get("protocol_breach") is True or evidence.get("protocol_clean") is False:
            return False, "protocol_breach"
    if model_result.get("backend") != "opencode":
        return False, "non_native_or_unknown_backend"
    if model_result.get("timed_out") is not False:
        return False, "timeout_status_unknown_or_true"
    if model_result.get("returncode") != 0:
        return False, "native_solver_returncode_not_zero"
    if model_result.get("error") not in (None, ""):
        return False, "native_solver_error_present"
    if model_result.get("stop_reason") is not None:
        return False, f"native_solver_stop_reason_{model_result.get('stop_reason')}"
    if any(
        bool(model_result.get(field))
        for field in ("stopped_after_artifact", "stopped_after_step_cap", "stopped_after_unmodified_step_cap")
    ):
        return False, "native_solver_intentional_or_capped_stop"
    if not stage.get("session_id"):
        return False, "missing_solver_session_id"
    return True, "normal_successful_native_solver_termination"

RECOVERY_TOOL_FIRST_REQUIREMENT = """Before doing any further analysis, inspect the current
`solver.py`, immediately write or edit a concrete repair, and run `python3 tests.py`. Keep
refining executable code from the training-only failures; do not spend multiple analysis
rounds only describing the error or creating auxiliary scripts. Use relative workspace paths.
"""

PRECOMMIT_HYPOTHESIS_CONTEXT = """A separate no-tools pass was completed and frozen before
this executable phase. Its transcript below contains no tool results, solver execution output,
or labels. Treat it only as a fallible hypothesis: use any useful structural insight to begin
coding sooner, but trust training-pair execution over the transcript and correct it when the
tests disagree. The frozen manual candidate remains independent and must not be edited.

--- BEGIN FROZEN NO-TOOLS REASONING ---
{reasoning}
--- END FROZEN NO-TOOLS REASONING ---

--- BEGIN FROZEN NO-TOOLS RESPONSE ---
{content}
--- END FROZEN NO-TOOLS RESPONSE ---
"""

CODE_RECOVERY_PROMPT = """The host-side execution of the current shared solver failed.

This is a runtime/validity failure, not label feedback. No expected test output is being
shown. Diagnose the error below, repair solver.py so one transform handles every training
and test input safely, and rerun `python3 tests.py`. Do not special-case a test index or
hard-code a test grid. When training verification passes, write
`{{"training_verified": true, "runtime_repaired": true}}` to solver_done.json and stop.

HOST EXECUTION ERROR:
{code_error}
"""

SECOND_CANDIDATE_PROMPT = """Produce a coherent second-best ARC answer for this task.

The executable solver phase is complete. For the test indices listed below, the submission
still lacks a usable candidate. If current attempt 1 is null, provide the best replacement;
otherwise provide a plausible distinct second transformation. Do not make arbitrary one-cell
perturbations. An exact copy of the corresponding test input is not a usable submission
candidate. Every requested non-null second output must differ from the corresponding attempt 1
while all requested outputs remain one coherent rule across the whole task. You have no tools
or network access. Return one ordered grid per test input, including unchanged placeholders for
indices that do not need replacement. End with exactly
`FINAL ANSWERS: {{"test_outputs": [...]}}`.

INDICES NEEDING A USABLE CANDIDATE: {needed_indices}
CURRENT ATTEMPT 1 OUTPUTS: {attempt_1_outputs}
"""

TWO_GUESSES_PROMPT = """The executable shared solver did not produce a valid candidate for
at least one test input. Produce two ordered, genuinely distinct top guesses for every test
input from the training examples alone. The first set is your best rule and the second set is
your next-best coherent rule; do not create arbitrary cell perturbations. Every proposed output
in both sets must differ from the corresponding test input; an exact input copy is not a usable
submission candidate. You have no tools, files, or network access. End with exactly
`FINAL GUESSES: {{"candidate_sets": [{{"test_outputs": [...]}}, {{"test_outputs": [...]}}]}}`.

HOST FAILURE (contains no labels): {code_error}
"""

PRIMARY_GUESS_PROMPT = """The executable shared solver did not produce a valid candidate for
at least one test input. Produce one best coherent output set for every test input from the
training examples alone. Every proposed output must differ from the corresponding test input;
an exact input copy is not a usable submission candidate. You have no tools, files, or network
access. End with exactly `FINAL ANSWERS: {{"test_outputs": [...]}}`.

HOST FAILURE (contains no labels): {code_error}
"""


def early_source_prompt_identity(args: argparse.Namespace) -> dict[str, Any]:
    """Return the opt-in early-source prompt identity, preserving old metadata shape."""
    if not bool(getattr(args, "early_source_prompt", False)):
        return {}
    if not bool(getattr(args, "single_code_only", False)):
        raise ValueError("--early-source-prompt requires --single-code-only")
    if getattr(args, "early_source_queue", None) is None:
        raise ValueError("--early-source-prompt requires --early-source-queue")
    return {
        "early_source_prompt": True,
        "early_source_prompt_sha256": EARLY_SOURCE_PROMPT_SHA256,
    }


def solver_prompt(
    base_prompt: str,
    args: argparse.Namespace,
    *,
    precommit_stage: dict[str, Any] | None = None,
) -> str:
    """Return the executable prompt with optional frozen context and early writing."""
    prompt = base_prompt
    if bool(getattr(args, "solver_use_precommit_reasoning", False)) and precommit_stage:
        # The normal prompt says the manual pass is unavailable. In this
        # experimental mode only, replace that sentence before appending the
        # explicitly fallible, label-free frozen transcript.
        prompt = prompt.replace(
            "A separate set of manual answers is frozen outside this workspace and is intentionally unavailable\n"
            "to you during this phase. Do not seek or reconstruct it. ",
            "A separate no-tools analysis was frozen before this executable phase. ",
            1,
        )
        prompt = (
            prompt.rstrip()
            + "\n\n"
            + PRECOMMIT_HYPOTHESIS_CONTEXT.format(
                reasoning=str(precommit_stage.get("reasoning") or "<none>"),
                content=str(precommit_stage.get("content") or "<none>"),
            )
        )
    if bool(getattr(args, "solver_tool_first", False)):
        prompt = prompt.rstrip() + "\n\n" + SOLVER_TOOL_FIRST_REQUIREMENT
    if bool(getattr(args, "structured_synthesis_prompt", False)):
        prompt = prompt.rstrip() + "\n\n" + STRUCTURED_SYNTHESIS_REQUIREMENT
    wikiskill_addendum = getattr(args, "wikiskill_process_addendum_text", None)
    if wikiskill_addendum:
        prompt = prompt.rstrip() + "\n\n" + str(wikiskill_addendum).strip()
    if early_source_prompt_identity(args):
        prompt = prompt.rstrip() + "\n\n" + EARLY_SOURCE_PROMPT_ADDENDUM
    return prompt


def configure_wikiskill_process_addendum(args: argparse.Namespace) -> None:
    """Load one hash-recorded public-trace process addendum, or disable it."""
    path = getattr(args, "wikiskill_process_addendum_file", None)
    if path is None:
        args.wikiskill_process_addendum_text = None
        args.wikiskill_process_addendum_sha256 = None
        return
    if not bool(getattr(args, "structured_synthesis_prompt", False)):
        raise SystemExit("--wikiskill-process-addendum-file requires --arc2-agent-skill")
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"WikiSkill process addendum is not a file: {path}")
    raw = path.read_bytes()
    if not raw or len(raw) > 16 * 1024:
        raise SystemExit("WikiSkill process addendum must be 1..16384 bytes")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SystemExit("WikiSkill process addendum must be UTF-8") from exc
    required = (
        "PUBLIC-TRACE PROCESS ADDENDUM",
        "anonymized",
        "public-training traces",
        "Never execute the solver on test inputs",
    )
    missing = [fragment for fragment in required if fragment not in text]
    if missing:
        raise SystemExit("WikiSkill process addendum is missing its safety contract: " + ", ".join(missing))
    args.wikiskill_process_addendum_text = text
    args.wikiskill_process_addendum_sha256 = hashlib.sha256(raw).hexdigest()


def recovery_prompt(code_error: str, args: argparse.Namespace) -> str:
    """Build runtime-recovery instructions, preserving tool-first experiments."""
    prompt = CODE_RECOVERY_PROMPT.format(code_error=code_error)
    if bool(getattr(args, "solver_tool_first", False)):
        prompt = prompt.rstrip() + "\n\n" + RECOVERY_TOOL_FIRST_REQUIREMENT
    return prompt


def compact_grid(grid: Any) -> str:
    return json.dumps(grid, separators=(",", ":"))


def valid_grid(value: Any) -> bool:
    if not isinstance(value, list) or not value or not isinstance(value[0], list) or not value[0]:
        return False
    width = len(value[0])
    return all(
        isinstance(row, list) and len(row) == width and all(isinstance(cell, int) and 0 <= cell <= 9 for cell in row)
        for row in value
    )


def complete_valid_code_result(result: Any, test_count: int) -> bool:
    """Return whether host-verified code produced every task output safely."""
    if not isinstance(result, dict) or result.get("error") or not result.get("training_ok"):
        return False
    candidates = result.get("candidates")
    return (
        isinstance(candidates, list)
        and len(candidates) == test_count
        and all(valid_grid(candidate) for candidate in candidates)
    )


def repair_preserves_known_candidates(before: Any, after: Any, test_count: int) -> bool:
    """Fail closed if a repair changes any already-valid executable candidate."""
    if not isinstance(after, dict) or not after.get("training_ok"):
        return False
    after_candidates = after.get("candidates")
    if not isinstance(after_candidates, list) or len(after_candidates) != test_count:
        return False
    before_candidates = before.get("candidates") if isinstance(before, dict) else None
    if not isinstance(before_candidates, list):
        return True
    for index, candidate in enumerate(before_candidates[:test_count]):
        if valid_grid(candidate) and after_candidates[index] != candidate:
            return False
    return True


def normalize_grid(value: Any) -> list[list[int]] | None:
    """Normalize an ARC grid with conservative compact-row support.

    Direct ARC passes occasionally return the prompt's compact digit format as
    ``["012", "345"]`` instead of ``[[0, 1, 2], [3, 4, 5]]``. The forms are
    unambiguous for ARC colors, so accept both while rejecting every non-digit
    value and multi-character cell string.
    """
    if not isinstance(value, list) or not value:
        return None
    normalized: list[list[int]] = []
    for row in value:
        if isinstance(row, str):
            if not row or any(cell not in "0123456789" for cell in row):
                return None
            normalized.append([int(cell) for cell in row])
            continue
        if not isinstance(row, list) or not row:
            return None
        normalized_row: list[int] = []
        for cell in row:
            if isinstance(cell, bool):
                return None
            if isinstance(cell, int) and 0 <= cell <= 9:
                normalized_row.append(cell)
            elif isinstance(cell, str) and len(cell) == 1 and cell in "0123456789":
                normalized_row.append(int(cell))
            else:
                return None
        normalized.append(normalized_row)
    return normalized if valid_grid(normalized) else None


_MALFORMED_TASK_OUTPUTS_MARKER = re.compile(
    r'"(?:test_outputs|outputs)"\s*:\s*',
    flags=re.IGNORECASE,
)


def _recover_unbracketed_task_outputs(
    text: str,
    expected_count: int,
) -> list[list[list[int]]] | None:
    """Recover one specific malformed multi-grid JSON form, fail closed otherwise.

    Some completed grouped runs emitted ``{"test_outputs": GRID_0, GRID_1}``
    instead of wrapping the grids in an outer list.  This deliberately does
    *not* scan arbitrary bracketed values: it starts immediately after an
    explicit JSON ``test_outputs``/``outputs`` marker, raw-decodes exactly the
    requested number of individually valid grids, and requires the enclosing
    object to end immediately afterward.  Any extra grid, object member,
    explanation, or nested/ambiguous shape is rejected.
    """
    if expected_count <= 1:
        return None
    decoder = json.JSONDecoder()
    recovered: list[list[list[list[int]]]] = []
    for marker in _MALFORMED_TASK_OUTPUTS_MARKER.finditer(text):
        position = marker.end()
        grids: list[list[list[int]]] = []
        for index in range(expected_count):
            while position < len(text) and text[position].isspace():
                position += 1
            if position >= len(text) or text[position] != "[":
                break
            try:
                value, consumed = decoder.raw_decode(text[position:])
            except json.JSONDecodeError:
                break
            grid = normalize_grid(value)
            if grid is None:
                break
            grids.append(grid)
            position += consumed
            while position < len(text) and text[position].isspace():
                position += 1
            if index < expected_count - 1:
                if position >= len(text) or text[position] != ",":
                    break
                position += 1
        if len(grids) != expected_count:
            continue
        # The only permitted suffix is the closing object delimiter and
        # whitespace.  In particular, a comma here means an extra grid/member.
        if re.fullmatch(r"\s*}\s*", text[position:]) is None:
            continue
        recovered.append(grids)
    return recovered[0] if len(recovered) == 1 else None


def parse_task_outputs(text: str, expected_count: int) -> list[list[list[int]]] | None:
    """Extract only a complete ordered set of test grids from final response content."""
    decoder = json.JSONDecoder()
    marker_present = _MALFORMED_TASK_OUTPUTS_MARKER.search(text) is not None
    decoded: list[Any] = []
    for offset, character in enumerate(text):
        if character not in "[{":
            continue
        with contextlib.suppress(json.JSONDecodeError):
            value, _end = decoder.raw_decode(text[offset:])
            decoded.append(value)
    for value in reversed(decoded):
        if isinstance(value, dict):
            if "test_outputs" not in value and "outputs" not in value:
                continue
            value = value.get("test_outputs") if "test_outputs" in value else value.get("outputs")
        elif marker_present:
            # Once an explicit output marker is present, accepting an arbitrary
            # nested list would let malformed payloads hide extra grids or
            # members outside the selected list.  Accept only the enclosing
            # marker object or the narrowly scoped recovery below.
            continue
        if expected_count == 1:
            grid = normalize_grid(value)
            if grid is not None:
                return [grid]
        if isinstance(value, list) and len(value) == expected_count:
            grids = [normalize_grid(grid) for grid in value]
            if all(grid is not None for grid in grids):
                return grids
    return _recover_unbracketed_task_outputs(text, expected_count)


def parse_two_task_output_sets(
    text: str,
    expected_count: int,
) -> tuple[list[list[list[int]]], list[list[list[int]]]] | None:
    """Extract two complete ordered task-level candidate sets."""
    decoder = json.JSONDecoder()
    decoded: list[Any] = []
    for offset, character in enumerate(text):
        if character not in "[{":
            continue
        with contextlib.suppress(json.JSONDecodeError):
            value, _end = decoder.raw_decode(text[offset:])
            decoded.append(value)
    for value in reversed(decoded):
        raw_sets: Any = None
        if isinstance(value, dict):
            raw_sets = value.get("candidate_sets") or value.get("guesses")
            if raw_sets is None and "attempt_1" in value and "attempt_2" in value:
                raw_sets = [value["attempt_1"], value["attempt_2"]]
        elif isinstance(value, list) and len(value) == 2:
            raw_sets = value
        if not isinstance(raw_sets, list) or len(raw_sets) != 2:
            continue
        normalized_sets: list[list[list[list[int]]]] = []
        for candidate_set in raw_sets:
            if isinstance(candidate_set, dict):
                candidate_set = candidate_set.get("test_outputs") or candidate_set.get("outputs")
            if not isinstance(candidate_set, list) or len(candidate_set) != expected_count:
                break
            grids = [normalize_grid(grid) for grid in candidate_set]
            if not all(grid is not None for grid in grids):
                break
            normalized_sets.append(grids)  # type: ignore[arg-type]
        if len(normalized_sets) == 2:
            return normalized_sets[0], normalized_sets[1]
    return None


def _read_streamed_chat(response, deadline, partial):
    """Preserve SSE deltas even if the wall budget expires before a final reply."""
    while True:
        remaining = deadline - time.time()
        if remaining <= 0:
            raise TimeoutError('Streaming stage wall budget exhausted')
        sock = getattr(getattr(getattr(response, 'fp', None), 'raw', None), '_sock', None)
        if sock is not None:
            sock.settimeout(remaining)
        line = response.readline()
        if not line:
            if partial.get('finish_reason') is None:
                raise OSError('Stream ended without completion marker')
            break
        if not line.startswith(b'data:'):
            continue
        data = line[5:].strip()
        if data == b'[DONE]':
            break
        event = json.loads(data)
        if event.get('usage'):
            partial['usage'] = event['usage']
        for choice in event.get('choices', []):
            delta = choice.get('delta') or {}
            partial['content'].append(delta.get('content') or '')
            partial['reasoning'].append(delta.get('reasoning_content') or delta.get('reasoning') or '')
            if choice.get('finish_reason'):
                partial['finish_reason'] = choice['finish_reason']
    return {'choices': [{'message': {'content': ''.join(partial['content']),
                                     'reasoning_content': ''.join(partial['reasoning'])},
                         'finish_reason': partial.get('finish_reason')}],
            'usage': partial.get('usage') or {}}


def _direct_chat_stage(
    *,
    name: str,
    prompt: str,
    args: argparse.Namespace,
    thinking_budget: int | None,
    max_tokens: int,
    seed: int = 0,
    enable_thinking: bool = True,
    reasoning_effort: str | None = None,
    timeout_s: float | None = None,
    image_data_urls: list[str] | None = None,
) -> dict[str, Any]:
    """Run one no-tools chat request with controls understood by vLLM and llama.cpp."""
    normalized_thinking_budget = None if thinking_budget is None else max(0, int(thinking_budget))
    payload = {
        "model": args.model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "seed": seed,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
    }
    if image_data_urls:
        if any(not url.startswith("data:image/png;base64,") for url in image_data_urls):
            raise ValueError("Visual stages require inline PNG data URLs")
        payload["messages"][0]["content"] = [
            {"type": "text", "text": prompt},
            *[{"type": "image_url", "image_url": {"url": url}} for url in image_data_urls],
        ]
    if normalized_thinking_budget is not None:
        # vLLM exposes thinking_token_budget; llama.cpp currently accepts the
        # reasoning_budget spellings. Sending both keeps the offline notebooks portable.
        payload.update(
            {
                "thinking_token_budget": normalized_thinking_budget,
                "reasoning_budget": normalized_thinking_budget,
                "reasoning_budget_tokens": normalized_thinking_budget,
                # The official Qwen3.8 chat template accepts low, medium, and
                # xhigh.  "high" looks natural but is rejected by vLLM before
                # generation; a zero budget is carried by the numeric fields
                # and enable_thinking=False, so it does not need a fake effort.
                **(
                    {
                        "reasoning_effort": str(
                            reasoning_effort or getattr(args, "direct_reasoning_effort", "xhigh") or "xhigh"
                        )
                    }
                    if normalized_thinking_budget is not None and normalized_thinking_budget > 0
                    else {}
                ),
            }
        )
    streamed = bool(getattr(args, 'stream_stages', False))
    if streamed:
        payload.update(stream=True, stream_options={'include_usage': True})
    partial = {'content': [], 'reasoning': []}
    request = urllib_request.Request(
        args.base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": "Bearer local", "Content-Type": "application/json"},
        method="POST",
    )
    started = time.time()
    try:
        request_timeout = float(timeout_s) if timeout_s is not None else float(getattr(args, "stage_timeout", 1800))
        with urllib_request.urlopen(request, timeout=request_timeout) as response:
            if streamed and 'text/event-stream' in response.headers.get('Content-Type', ''):
                result = _read_streamed_chat(response, started + request_timeout, partial)
            else:
                result = json.loads(response.read().decode("utf-8"))
        choices = result.get("choices") or []
        message = choices[0].get("message") or {} if choices else {}
        return {
            "name": name,
            "seconds": round(time.time() - started, 2),
            "session_id": None,
            "content": str(message.get("content") or ""),
            "reasoning": str(message.get("reasoning_content") or message.get("reasoning") or ""),
            "tool_trace": [],
            "model_result": {
                "backend": "direct-openai-compatible-no-tools-task",
                "finish_reason": choices[0].get("finish_reason") if choices else None,
                "usage": result.get("usage") or {},
                "streamed": streamed,
                "thinking_token_budget": normalized_thinking_budget,
                "reasoning_effort": (
                    str(reasoning_effort or getattr(args, "direct_reasoning_effort", "xhigh") or "xhigh")
                    if normalized_thinking_budget is not None and normalized_thinking_budget > 0
                    else None
                ),
                "reasoning_budget_mode": ("unrestricted" if normalized_thinking_budget is None else "bounded"),
                "max_tokens": max_tokens,
                "enable_thinking": bool(enable_thinking),
                "timeout_seconds": request_timeout,
            },
        }
    except (OSError, TimeoutError, urllib_error.URLError, json.JSONDecodeError) as exc:
        return {
            "name": name,
            "seconds": round(time.time() - started, 2),
            "session_id": None,
            "content": ''.join(partial['content']),
            "reasoning": ''.join(partial['reasoning']),
            "tool_trace": [],
            "model_result": {
                "backend": "direct-openai-compatible-no-tools-task",
                "error": f"{type(exc).__name__}: {exc}",
                "streamed": streamed,
                "finish_reason": "interrupted",
                "usage": partial.get('usage') or {},
                "usage_incomplete": True,
                "thinking_token_budget": normalized_thinking_budget,
                "reasoning_effort": (
                    str(reasoning_effort or getattr(args, "direct_reasoning_effort", "xhigh") or "xhigh")
                    if normalized_thinking_budget is not None and normalized_thinking_budget > 0
                    else None
                ),
                "reasoning_budget_mode": ("unrestricted" if normalized_thinking_budget is None else "bounded"),
                "max_tokens": max_tokens,
                "enable_thinking": bool(enable_thinking),
                "timeout_seconds": (
                    float(timeout_s) if timeout_s is not None else float(getattr(args, "stage_timeout", 1800))
                ),
            },
        }


def load_generated_answer(path: Path) -> list[list[int]] | None:
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if isinstance(value, dict):
        for key in ("answer", "attempt_1", "grid", "output"):
            if key in value:
                value = value[key]
                break
    return normalize_grid(value)


def load_generated_answers(path: Path, expected_count: int) -> list[list[list[int]]] | None:
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if isinstance(value, dict):
        value = value.get("test_outputs") or value.get("outputs")
    if not isinstance(value, list) or len(value) != expected_count:
        return None
    grids = [normalize_grid(grid) for grid in value]
    return grids if all(grid is not None for grid in grids) else None


def audit_seeded_workspace(
    task: dict[str, Any],
    scratch_dir: Path,
    *,
    prompt_only_test_inputs: bool = False,
) -> dict[str, Any]:
    """Fail closed if a fresh agent workspace contains labels or stale run artifacts."""
    expected_data: dict[str, Any] = {
        "train": [{"input": pair.get("input"), "output": pair.get("output")} for pair in task.get("train", [])],
    }
    if not prompt_only_test_inputs:
        expected_data["test_inputs"] = [pair.get("input") for pair in task.get("test", [])]
    actual_data = json.loads((scratch_dir / "arc_data.json").read_text())
    if actual_data != expected_data:
        raise RuntimeError("seeded arc_data.json does not match the label-free task projection")
    forbidden_key_fragments = ("solution", "gold", "answer", "checkpoint", "submission")
    forbidden_paths: list[str] = []
    symlinks: list[str] = []
    files: list[str] = []
    for path in sorted(scratch_dir.rglob("*")):
        relative = str(path.relative_to(scratch_dir))
        if path.is_symlink():
            symlinks.append(relative)
        if path.is_file():
            files.append(relative)
            lowered = relative.lower()
            if any(fragment in lowered for fragment in forbidden_key_fragments):
                forbidden_paths.append(relative)
    allowed_seed_files = {"README.md", "arc_data.json", "opencode.json", "solver.py", "tests.py"}
    unexpected = sorted(set(files) - allowed_seed_files)
    if forbidden_paths or symlinks or unexpected:
        raise RuntimeError(
            "unsafe or stale files in fresh ARC workspace: "
            + json.dumps(
                {
                    "forbidden_paths": forbidden_paths,
                    "symlinks": symlinks,
                    "unexpected": unexpected,
                },
                sort_keys=True,
            )
        )
    serialized = json.dumps(actual_data, separators=(",", ":"), sort_keys=True).encode()
    return {
        "passed": True,
        "fresh_workspace": True,
        "label_free_test_projection": True,
        "agent_workspace_test_inputs_present": not prompt_only_test_inputs,
        "test_input_delivery": (
            "model_prompt_only_host_execution" if prompt_only_test_inputs else "label_free_workspace_projection"
        ),
        "seed_files": files,
        "arc_data_sha256": hashlib.sha256(serialized).hexdigest(),
        "test_solution_keys_present": False,
        "stale_artifacts_present": False,
        "symlinks_present": False,
        "runtime_tool": audit_runtime_tool(),
    }


HOST_FIXTURE_FILES = ("README.md", "arc_data.json", "tests.py", "opencode.json")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()



def _protected_path(root: Path, name: str, *, create_parents: bool = False) -> Path:
    """Resolve a fixture member without traversing agent-controlled symlinks."""
    relative = Path(name)
    if relative.is_absolute() or not relative.parts or '..' in relative.parts:
        raise RuntimeError(f"unsafe protected fixture member: {name}")
    parent = root
    for part in relative.parts[:-1]:
        parent = parent / part
        if parent.is_symlink() or (parent.exists() and not parent.is_dir()):
            raise RuntimeError(f"unsafe protected fixture parent: {parent}")
        if create_parents:
            parent.mkdir(exist_ok=True)
    return root / relative


def create_host_fixture(scratch_dir: Path) -> dict[str, Any]:
    """Snapshot immutable task/verifier files outside the agent-visible workspace.

    ``solver.py`` is deliberately excluded: it is the only task file an agent is
    meant to change.  The fixture lives beside the per-task workspace, which is
    never mounted into either the bubblewrap or PRoot guest.  Before each host
    execution we restore these files and verify their hashes, so a tool-using
    agent cannot replace the test projection or training verifier.
    """
    scratch = scratch_dir.resolve()
    if scratch in {Path("/"), Path.home().resolve()}:
        raise ValueError(f"refusing broad host fixture workspace: {scratch}")
    digest = hashlib.sha256(str(scratch).encode("utf-8")).hexdigest()[:20]
    fixture_dir = scratch.parent / ".arc-host-fixtures" / digest
    if fixture_dir.exists():
        shutil.rmtree(fixture_dir)
    fixture_dir.mkdir(parents=True, exist_ok=False)
    hashes: dict[str, str] = {}
    protected_names = list(HOST_FIXTURE_FILES)
    if (scratch / 'autonomous-artifact-contract.txt').exists():
        protected_names.append('autonomous-artifact-contract.txt')
    if (scratch / 'rlm_config.json').exists():
        protected_names.extend(('rlm_config.json', 'arc_rlm_support.py', 'arc_training_repl.py'))
        if (scratch / '.opencode/tools/arc_training_repl.ts').exists():
            from arc_opencode_repl_tool import PROTECTED_FILES
            protected_names.extend(name for name in PROTECTED_FILES if name not in protected_names)
    for name in protected_names:
        source = _protected_path(scratch, name)
        if not source.is_file() or source.is_symlink():
            raise RuntimeError(f"cannot snapshot unsafe protected fixture: {source}")
        destination = _protected_path(fixture_dir, name, create_parents=True)
        shutil.copy2(source, destination)
        hashes[name] = _sha256_file(destination)
    return {
        "host_fixture_dir": str(fixture_dir),
        "protected_files": protected_names,
        "sha256": hashes,
    }


def create_agent_stage_host_fixture(
    scratch_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Snapshot protected files after trusted runner-owned hardening.

    PRoot must rewrite the stage permission map before OpenCode starts (most
    importantly, it denies ``bash`` unless the hardened-shell opt-in passed).
    Materialize that host-owned policy before capturing the fixture so the
    subsequent identical runner rewrite is not misclassified as an agent
    mutation.  Any change made after this snapshot is still detected and
    restored before host execution.
    """
    # Capture the trusted opt-in as part of the immutable fixture, otherwise
    # later verification would mistake our own config addition for tampering.
    configure_autonomous_artifact(scratch_dir, args)
    if bool(getattr(args, "opencode_sandbox", False)) and getattr(args, "sandbox_network_mode", "isolated") == "proot":
        harness.enforce_proot_agent_permissions(
            scratch_dir,
            allow_hardened_shell=bool(getattr(args, "proot_allow_bash", False)),
            proot_native_tools_verified=bool(getattr(args, "proot_native_tools_verified", False)),
        )
    return create_host_fixture(scratch_dir)


def protected_fixture_mutations(
    scratch_dir: Path,
    host_fixture: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return exact protected-file changes since a host fixture was captured."""
    expected = host_fixture.get("sha256") or {}
    mutations: list[dict[str, Any]] = []
    for name in host_fixture.get("protected_files") or HOST_FIXTURE_FILES:
        expected_hash = expected.get(name)
        try:
            path = _protected_path(scratch_dir, name)
        except RuntimeError:
            mutations.append({"file": name, "reason": "unsafe_parent", "expected_sha256": expected_hash})
            continue
        if not path.exists():
            mutations.append({"file": name, "reason": "missing", "expected_sha256": expected_hash})
        elif path.is_symlink():
            mutations.append({"file": name, "reason": "symlink", "expected_sha256": expected_hash})
        elif not path.is_file():
            mutations.append({"file": name, "reason": "not_regular_file", "expected_sha256": expected_hash})
        else:
            observed_hash = _sha256_file(path)
            if observed_hash != expected_hash:
                if name == "opencode.json":
                    fixture_dir = Path(str(host_fixture.get("host_fixture_dir") or "")).resolve()
                    expected_path = fixture_dir / name
                    try:
                        expected_config = json.loads(expected_path.read_text())
                        observed_config = json.loads(path.read_text())
                    except (OSError, json.JSONDecodeError):
                        pass
                    else:
                        # OpenCode 1.18.21 injects this metadata field before
                        # the model's first tool call. Ignore only that exact
                        # deterministic startup normalization; any other config
                        # delta remains a protected-file mutation.
                        if (
                            observed_config.pop("$schema", None) == "https://opencode.ai/config.json"
                            and observed_config == expected_config
                        ):
                            continue
                mutations.append(
                    {
                        "file": name,
                        "reason": "sha256_mismatch",
                        "expected_sha256": expected_hash,
                        "observed_sha256": observed_hash,
                    }
                )
    manifest_name = "native-repl-runtime-manifest.json"
    if manifest_name in expected:
        try:
            from arc_opencode_repl_runtime import runtime_manifest
            fixture_dir = Path(host_fixture["host_fixture_dir"])
            manifest = json.loads((fixture_dir / manifest_name).read_text())
            xdg_link = _protected_path(scratch_dir, ".config/opencode/node_modules")
            if not xdg_link.is_symlink() or os.readlink(xdg_link) != "../../.opencode/node_modules":
                raise RuntimeError("XDG tool runtime no longer refers to frozen workspace dependencies")
            actual_runtime = runtime_manifest(_protected_path(scratch_dir, ".opencode/node_modules"))
            if manifest["sha256"] != actual_runtime["sha256"]:
                mutations.append({"file": ".opencode/node_modules", "reason": "runtime_manifest_mismatch",
                                  "expected_sha256": manifest["sha256"],
                                  "observed_sha256": actual_runtime["sha256"]})
        except (ValueError, OSError, RuntimeError, KeyError) as exc:
            mutations.append({"file": ".opencode/node_modules", "reason": "runtime_manifest_unavailable",
                              "error": str(exc)})
    return mutations


def restore_host_fixture(
    scratch_dir: Path,
    host_fixture: dict[str, Any],
) -> dict[str, Any]:
    """Restore and reverify model-immutable task/verifier files for host execution."""
    fixture_dir = Path(str(host_fixture.get("host_fixture_dir") or "")).resolve()
    if not fixture_dir.is_dir() or fixture_dir.is_symlink():
        raise RuntimeError(f"unsafe or missing host fixture directory: {fixture_dir}")
    mutations = protected_fixture_mutations(scratch_dir, host_fixture)
    for name in host_fixture.get("protected_files") or HOST_FIXTURE_FILES:
        source = fixture_dir / name
        destination = _protected_path(scratch_dir, name, create_parents=True)
        if not source.is_file() or source.is_symlink():
            raise RuntimeError(f"unsafe protected fixture source: {source}")
        if destination.is_symlink() or destination.is_file():
            destination.unlink()
        elif destination.exists():
            raise RuntimeError(f"unsafe protected fixture destination: {destination}")
        shutil.copy2(source, destination)
    remaining = protected_fixture_mutations(scratch_dir, host_fixture)
    if remaining:
        raise RuntimeError(
            "host fixture restore did not reproduce canonical task/verifier files: "
            + json.dumps(remaining, sort_keys=True)
        )
    return {
        "fixture_re_materialized": True,
        "mutations_detected": mutations,
        "host_fixture_dir": str(fixture_dir),
    }


def summarize_fixture_execution_checks(
    executions: list[tuple[str, dict[str, Any]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return every host fixture check and the subset with agent mutations."""
    checks: list[dict[str, Any]] = []
    mutations: list[dict[str, Any]] = []
    for execution_name, result in executions:
        restore = result.get("protected_fixture_restore")
        if not isinstance(restore, dict):
            continue
        event = {
            "before_host_execution": execution_name,
            "fixture_re_materialized": bool(restore.get("fixture_re_materialized")),
            "mutations_detected": list(restore.get("mutations_detected") or []),
        }
        checks.append(event)
        if event["mutations_detected"]:
            mutations.append(event)
    return checks, mutations


def audit_runtime_tool() -> dict[str, Any]:
    """Verify the one host file exposed read-only to solver subprocesses is generic."""
    runtime_tool = ROOT / "src/modules/arc_tools.py"
    if not runtime_tool.is_file() or runtime_tool.is_symlink():
        raise RuntimeError(f"unsafe ARC runtime tool path: {runtime_tool}")
    source = runtime_tool.read_text(encoding="utf-8")
    forbidden_modules = {
        "aiohttp",
        "httpx",
        "requests",
        "socket",
        "subprocess",
        "urllib",
    }
    imported_modules: set[str] = set()
    tree = ast.parse(source, filename=str(runtime_tool))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.update(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module.split(".", 1)[0])
    bad_imports = sorted(imported_modules & forbidden_modules)
    lowered = source.lower()
    forbidden_artifact_markers = (
        "/home/",
        "/media/",
        "/kaggle/input",
        "evaluation_solutions",
        "test_solutions",
        "_solutions.json",
        "checkpoint.json",
        "submission.json",
        "eval_out/",
    )
    bad_markers = [marker for marker in forbidden_artifact_markers if marker in lowered]
    if bad_imports or bad_markers:
        raise RuntimeError(
            "ARC runtime tool contains forbidden access capabilities or artifact paths: "
            + json.dumps({"imports": bad_imports, "markers": bad_markers}, sort_keys=True)
        )
    return {
        "path_inside_sandbox": "/opt/arc-runtime/src/modules/arc_tools.py",
        "sha256": hashlib.sha256(runtime_tool.read_bytes()).hexdigest(),
        "symlink": False,
        "forbidden_imports": [],
        "forbidden_artifact_markers": [],
    }


def parse_items(spec: str) -> list[tuple[str, int]]:
    parsed: list[tuple[str, int]] = []
    for raw in spec.split(","):
        task_id, separator, index = raw.strip().partition(":")
        if not separator or not task_id:
            raise ValueError(f"invalid item specification: {raw!r}")
        parsed.append((task_id, int(index)))
    return parsed


def set_workspace_phase(
    scratch_dir: Path,
    *,
    bash_allowed: bool,
    edit_allowed: bool,
    read_allowed: bool,
    context_size: int,
    output_limit: int,
    model_id: str,
) -> None:
    config_path = scratch_dir / "opencode.json"
    config = json.loads(config_path.read_text())
    previous_model_id = config['model'].split('/', 1)[1]
    config["model"] = f"llama.cpp/{model_id}"
    model = config["provider"]["llama.cpp"]["options"]
    model["baseURL"] = model["baseURL"].rstrip("/")
    models = config["provider"]["llama.cpp"]["models"]
    # A hidden compaction agent can have its own alias. Never take the first
    # arbitrary model and overwrite it when re-entering a solver phase.
    model_config = models[model_id] if model_id in models else models.pop(previous_model_id)
    model_config["name"] = "Qwen3.8-27B local precommit-reconcile"
    model_config["limit"] = {"context": context_size, "output": output_limit}
    config["provider"]["llama.cpp"]["models"][model_id] = model_config
    config["permission"]["bash"] = "allow" if bash_allowed else "deny"
    config["permission"]["edit"] = "allow" if edit_allowed else "deny"
    config["permission"]["read"] = "allow" if read_allowed else "deny"
    config_path.write_text(json.dumps(config, indent=2) + "\n")




def _atomic_replace_config_bytes(path: Path, payload: bytes) -> None:
    """Replace one task-local config atomically and fsync its directory."""
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f"OpenCode config must be a regular file: {path}")
    mode = path.stat().st_mode & 0o7777
    temporary_fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    os.close(temporary_fd)
    temporary = Path(temporary_name)
    try:
        temporary.write_bytes(payload)
        os.chmod(temporary, mode)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)


@contextlib.contextmanager
def stage_no_write_rescue_thinking_override(
    scratch_dir: Path, enabled: bool,
):
    """Stage native non-thinking only for one rescue process, then restore bytes."""
    path = scratch_dir / "opencode.json"
    receipt: dict[str, Any] = {
        "enabled": bool(enabled),
        "scope": "same-session no_write_rescue process only",
        "config_path": str(path),
        "override": "agent.build.options.chat_template_kwargs.enable_thinking=false",
        "exception_path_tested": False,
        "restoration_exact": None,
    }
    if not enabled:
        yield receipt
        return
    original = path.read_bytes()
    original_sha256 = hashlib.sha256(original).hexdigest()
    config = json.loads(original.decode("utf-8"))
    if not isinstance(config, dict):
        raise RuntimeError("OpenCode config must be an object")
    agents = config.get("agent")
    if agents is None:
        agents = {}
        config["agent"] = agents
    if not isinstance(agents, dict):
        raise RuntimeError("OpenCode config agent section must be an object")
    build = agents.get("build")
    if build is None:
        build = {}
        agents["build"] = build
    if not isinstance(build, dict):
        raise RuntimeError("OpenCode config agent.build section must be an object")
    options = build.get("options")
    if options is None:
        options = {}
        build["options"] = options
    if not isinstance(options, dict):
        raise RuntimeError("OpenCode config agent.build.options must be an object")
    template_kwargs = options.get("chat_template_kwargs")
    if template_kwargs is None:
        template_kwargs = {}
        options["chat_template_kwargs"] = template_kwargs
    if not isinstance(template_kwargs, dict):
        raise RuntimeError("OpenCode config chat_template_kwargs must be an object")
    old_value = template_kwargs.get("enable_thinking")
    template_kwargs["enable_thinking"] = False
    effective = (json.dumps(config, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    if effective == original:
        raise RuntimeError("non-thinking staging produced no config delta")
    _atomic_replace_config_bytes(path, effective)
    receipt.update({
        "original_sha256": original_sha256,
        "effective_sha256": hashlib.sha256(effective).hexdigest(),
        "original_enable_thinking": old_value,
        "effective_enable_thinking": False,
        "original_bytes": len(original),
        "effective_bytes": len(effective),
    })
    try:
        yield receipt
    except BaseException as exc:
        receipt["exception_path_tested"] = True
        receipt["exception_type"] = type(exc).__name__
        raise
    finally:
        _atomic_replace_config_bytes(path, original)
        restored = path.read_bytes()
        receipt["restored_sha256"] = hashlib.sha256(restored).hexdigest()
        receipt["restoration_exact"] = restored == original
        if restored != original:
            raise RuntimeError("OpenCode config restoration was not byte-exact")

def session_id_from_event_log(path: Path) -> str | None:
    if not path.is_file():
        return None
    for line in path.read_text(errors="replace").splitlines():
        with contextlib.suppress(json.JSONDecodeError):
            event = json.loads(line)
            session_id = event.get("sessionID")
            if isinstance(session_id, str) and session_id:
                return session_id
    return None


_LITERAL_TOOL_CALL = re.compile(
    r"<tool_call>\s*(?P<body>.*?)\s*</tool_call>",
    re.IGNORECASE | re.DOTALL,
)
_LITERAL_TOOL_FUNCTION = re.compile(
    r"<function=(?P<name>[A-Za-z_][A-Za-z0-9_.-]*)>",
    re.IGNORECASE,
)
_LITERAL_TOOL_PARAMETER = re.compile(
    r"<parameter=(?P<name>[A-Za-z_][A-Za-z0-9_.-]*)>\s*"
    r"(?P<value>.*?)\s*</parameter>",
    re.IGNORECASE | re.DOTALL,
)
_RAW_TOOL_PROTECTED_FILES = {
    "README.md",
    "arc_data.json",
    "opencode.json",
    "tests.py",
}


def parse_literal_tool_calls(text: str) -> list[dict[str, Any]]:
    """Parse Nanbeige XML tool calls that OpenCode returned as plain text."""
    calls: list[dict[str, Any]] = []
    for match in _LITERAL_TOOL_CALL.finditer(text):
        body = match.group("body")
        function = _LITERAL_TOOL_FUNCTION.search(body)
        if function is None:
            continue
        arguments = {
            parameter.group("name"): parameter.group("value") for parameter in _LITERAL_TOOL_PARAMETER.finditer(body)
        }
        calls.append(
            {
                "name": function.group("name").lower(),
                "arguments": arguments,
                "literal_xml": match.group(0),
            }
        )
    return calls


def _literal_workspace_path(
    scratch_dir: Path,
    raw_path: str,
    *,
    writable: bool,
) -> Path:
    scratch = scratch_dir.resolve()
    value = str(raw_path).strip()
    if value == "/workspace":
        candidate = scratch
    elif value.startswith("/workspace/"):
        candidate = scratch / value.removeprefix("/workspace/")
    elif Path(value).is_absolute():
        raise PermissionError(f"literal tool path is outside /workspace: {value}")
    else:
        candidate = scratch / value
    resolved = candidate.resolve(strict=False)
    try:
        relative = resolved.relative_to(scratch)
    except ValueError as exc:
        raise PermissionError(f"literal tool path escapes /workspace: {value}") from exc
    if writable and (
        not relative.parts
        or relative.parts[0] in {".arc-host-fixtures", ".sandbox"}
        or relative.name in _RAW_TOOL_PROTECTED_FILES
    ):
        raise PermissionError(f"literal tool may not mutate protected path: {value}")
    return resolved


def _run_literal_workspace_bash(
    scratch_dir: Path,
    command: str,
    *,
    args: argparse.Namespace,
    timeout_s: float,
) -> subprocess.CompletedProcess[str]:
    """Replay one raw bash tool in the same writable, offline workspace boundary."""
    if not bool(getattr(args, "opencode_sandbox", True)):
        return subprocess.run(
            ["/bin/bash", "-lc", command],
            cwd=scratch_dir,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    mode = getattr(args, "sandbox_network_mode", "isolated")
    if mode != "isolated":
        raise RuntimeError(f"literal bash replay is disabled for sandbox mode {mode!r}")
    bwrap_bin = str(getattr(args, "bwrap_bin", "/usr/bin/bwrap"))
    full_command = [
        bwrap_bin,
        "--die-with-parent",
        "--new-session",
        "--unshare-user",
        "--unshare-net",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
        "--cap-drop",
        "ALL",
        "--ro-bind",
        "/usr",
        "/usr",
        "--symlink",
        "usr/bin",
        "/bin",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib64",
        "/lib64",
        "--ro-bind",
        "/etc",
        "/etc",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--dir",
        "/workspace",
        "--bind",
        str(scratch_dir.resolve()),
        "/workspace",
        "--clearenv",
        "--setenv",
        "PATH",
        "/usr/bin:/bin",
        "--setenv",
        "PYTHONDONTWRITEBYTECODE",
        "1",
        "--setenv",
        "LANG",
        "C.UTF-8",
        "--chdir",
        "/workspace",
        "/bin/bash",
        "-lc",
        command,
    ]
    return subprocess.run(
        full_command,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )


def replay_literal_tool_calls(
    scratch_dir: Path,
    calls: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    timeout_s: float = 120,
) -> tuple[list[dict[str, Any]], str]:
    """Replay recoverable literal tools and return trace plus continuation feedback."""
    trace: list[dict[str, Any]] = []
    feedback: list[str] = []
    for index, call in enumerate(calls, start=1):
        name = str(call.get("name") or "")
        arguments = call.get("arguments") or {}
        output = ""
        error = ""
        status = "completed"
        try:
            if name == "read":
                path = _literal_workspace_path(
                    scratch_dir,
                    str(arguments.get("filePath") or arguments.get("path") or ""),
                    writable=False,
                )
                output = path.read_text(errors="replace")[:20000]
            elif name == "glob":
                pattern = str(arguments.get("pattern") or "*").strip()
                matches = sorted(
                    str(path.relative_to(scratch_dir)) for path in scratch_dir.glob(pattern) if path.is_file()
                )
                output = "\n".join(matches[:500])
            elif name == "write":
                path = _literal_workspace_path(
                    scratch_dir,
                    str(arguments.get("filePath") or arguments.get("path") or ""),
                    writable=True,
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                content = str(arguments.get("content") or "")
                path.write_text(content)
                output = f"wrote {len(content.encode())} bytes to /workspace/{path.relative_to(scratch_dir)}"
            elif name == "edit":
                path = _literal_workspace_path(
                    scratch_dir,
                    str(arguments.get("filePath") or arguments.get("path") or ""),
                    writable=True,
                )
                old = str(arguments.get("oldString") or arguments.get("old_string") or "")
                new = str(arguments.get("newString") or arguments.get("new_string") or "")
                source = path.read_text()
                occurrences = source.count(old)
                if not old or occurrences != 1:
                    raise ValueError(f"edit requires exactly one oldString match, found {occurrences}")
                path.write_text(source.replace(old, new, 1))
                output = f"edited /workspace/{path.relative_to(scratch_dir)}"
            elif name == "bash":
                completed = _run_literal_workspace_bash(
                    scratch_dir,
                    str(arguments.get("command") or ""),
                    args=args,
                    timeout_s=timeout_s,
                )
                output = completed.stdout[-20000:]
                error = completed.stderr[-10000:]
                if completed.returncode != 0:
                    status = "error"
                    error = error or f"bash exited with status {completed.returncode}"
            else:
                raise ValueError(f"unsupported literal tool: {name}")
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            status = "error"
            error = f"{type(exc).__name__}: {exc}"
        trace.append(
            {
                "name": name or "unknown",
                "arguments": arguments,
                "output": output,
                "error": error,
                "status": status,
                "call_id": f"literal-replay-{index}",
                "literal_tool_replay": True,
            }
        )
        feedback.append(
            f"Tool {index} ({name}) status={status}\n"
            + (f"OUTPUT:\n{output}\n" if output else "")
            + (f"ERROR:\n{error}\n" if error else "")
        )
    return trace, "\n".join(feedback)[-30000:]


def _sum_stage_usage(usages: list[dict[str, Any]]) -> dict[str, int]:
    keys = ("input_tokens", "output_tokens", "reasoning_tokens", "total_tokens", "steps")
    return {key: sum(int(usage.get(key) or 0) for usage in usages) for key in keys}


def _file_sha256_if_exists(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    except OSError:
        return None


def _native_mutation_feedback(report: dict[str, Any]) -> str:
    """Render bounded training-only evidence for the next native-tool turn."""
    differences = list(report.get("first_differences") or [])[:8]
    errors = [str(value)[:240] for value in list(report.get("errors") or [])[:2]]
    lines = [
        "HOST_TRAIN_VERIFY",
        f"source_sha256={report.get('source_sha256')}",
        f"compile_ok={str(bool(report.get('compile_ok'))).lower()}",
        f"exact_pairs={int(report.get('exact_pairs') or 0)}/{int(report.get('total_pairs') or 0)}",
        f"minimum_pair_accuracy={float(report.get('minimum_pair_accuracy') or 0.0):.6f}",
        f"mean_pair_accuracy={float(report.get('mean_pair_accuracy') or 0.0):.6f}",
        f"delta_exact_pairs={int(report.get('delta_exact_pairs') or 0):+d}",
        f"status={report.get('status')}",
        f"first_differences={json.dumps(differences, separators=(',', ':'))}",
    ]
    if errors:
        lines.append(f"errors={json.dumps(errors, separators=(',', ':'))}")
    lines.extend(
        [
            "This is deterministic training-only verification; no test input was executed.",
            "Do not rerun tests.py for this unchanged source. Repair solver.py with native write/edit tools.",
        ]
    )
    return "\n".join(lines)


def run_stage(  # noqa: PLR0912, PLR0913, PLR0915
    scratch_dir: Path,
    *,
    name: str,
    prompt: str,
    session_id: str | None,
    stop_path: Path | None,
    args: argparse.Namespace,
    timeout_s: float | None = None,
    host_fixture: dict[str, Any] | None = None,
    stop_on_training_pass: bool = False,
    variant: str | None = None,
    max_agent_steps_override: int | None = None,
    max_unmodified_solver_steps_override: int | None = None,
    source_snapshot_sink: Callable[[bytes, dict[str, Any]], None] | None = None,
    stop_after_first_nonstub: bool = False,
) -> dict[str, Any]:
    started = time.time()
    if source_snapshot_sink is None:
        source_snapshot_sink = getattr(args, '_source_snapshot_sink', None)
    first_candidate_source: bytes | None = None
    training_snapshot_journal: list[dict[str, Any]] = []
    source_snapshot_journal: list[dict[str, Any]] = []
    verified_solver_escrow: dict[str, Any] | None = None
    atomic_commit_journal: list[dict[str, Any]] = []
    native_mutation_journal: list[dict[str, Any]] = []
    native_mutation_seen_sha256s: set[str] = set()
    pending_native_mutation_report: dict[str, Any] | None = None
    atomic_best_solver_escrow: dict[str, Any] | None = None
    atomic_best_rank: tuple[int, float, float, int] = (0, 0.0, 0.0, 0)

    def validate_training_snapshot(solver_source: bytes) -> bool:
        nonlocal verified_solver_escrow
        if host_fixture is None:
            return False
        fixture_dir = Path(str(host_fixture.get("host_fixture_dir") or "")).resolve()
        validation_dir = Path(tempfile.mkdtemp(prefix="training-stop-", dir=str(fixture_dir.parent)))
        try:
            for protected_name in host_fixture.get("protected_files") or HOST_FIXTURE_FILES:
                shutil.copy2(fixture_dir / protected_name,
                             _protected_path(validation_dir, protected_name, create_parents=True))
            (validation_dir / "solver.py").write_bytes(solver_source)
            python_bin = _solver_python_bin(
                sandbox=bool(args.opencode_sandbox),
                sandbox_network_mode=getattr(args, "sandbox_network_mode", "isolated"),
                sandbox_python_bin=getattr(args, "sandbox_python_bin", None),
            )
            result = _run_solver_command(
                validation_dir,
                [python_bin, "tests.py"],
                bwrap_bin=args.bwrap_bin,
                sandbox=bool(args.opencode_sandbox),
                sandbox_network_mode=getattr(args, "sandbox_network_mode", "isolated"),
                proot_bin=getattr(args, "proot_bin", "/usr/bin/proot"),
                proot_lib_dir=getattr(args, "proot_lib_dir", None),
                sandbox_python_bin=getattr(args, "sandbox_python_bin", None),
                sandbox_python_prefix=getattr(args, "sandbox_python_prefix", None),
                timeout_s=15,
            )
            verifier_passed = result.returncode == 0 and "TRAINING_ONLY_VERIFICATION=true" in result.stdout
            source_sha256 = hashlib.sha256(solver_source).hexdigest()
            journal_row = {
                "snapshot_index": len(training_snapshot_journal),
                "elapsed_seconds": round(time.time() - started, 3),
                "solver_sha256": source_sha256,
                "solver_bytes": len(solver_source),
                "verifier_returncode": result.returncode,
                "training_only_marker": ("TRAINING_ONLY_VERIFICATION=true" in result.stdout),
                "passed": verifier_passed,
            }
            if verifier_passed:
                escrow_path = fixture_dir / f"verified-{name}-solver.py"
                pending_path = escrow_path.with_name(f".{escrow_path.name}.pending-{os.getpid()}")
                try:
                    pending_path.write_bytes(solver_source)
                    os.chmod(pending_path, 0o444)
                    os.replace(pending_path, escrow_path)
                    if hashlib.sha256(escrow_path.read_bytes()).hexdigest() != source_sha256:
                        raise RuntimeError("verified solver escrow hash mismatch")
                except OSError as exc:
                    pending_path.unlink(missing_ok=True)
                    journal_row["escrow_error"] = f"{type(exc).__name__}: {exc}"
                    journal_row["passed"] = False
                    verifier_passed = False
                else:
                    verified_solver_escrow = {
                        "path": str(escrow_path),
                        "sha256": source_sha256,
                        "bytes": len(solver_source),
                        "mode": "0444",
                        "training_only_verified": True,
                    }
                    journal_row["escrow_path"] = str(escrow_path)
            training_snapshot_journal.append(journal_row)
            return verifier_passed
        except (OSError, RuntimeError, subprocess.SubprocessError):
            return False
        finally:
            shutil.rmtree(validation_dir, ignore_errors=True)

    def evaluate_atomic_commit(
        solver_source: bytes,
        *,
        record_in_atomic_journal: bool = True,
    ) -> dict[str, Any]:
        nonlocal atomic_best_rank, atomic_best_solver_escrow
        source_sha256 = hashlib.sha256(solver_source).hexdigest()
        base_report: dict[str, Any] = {
            "commit_index": len(atomic_commit_journal),
            "source_sha256": source_sha256,
            "source_bytes": len(solver_source),
            "training_only": True,
            "test_inputs_executed": False,
        }
        if host_fixture is None:
            report = {
                **base_report,
                "status": "VERIFIER_ERROR",
                "error": "host fixture is unavailable",
            }
            if record_in_atomic_journal:
                atomic_commit_journal.append(report)
            return report
        fixture_dir = Path(str(host_fixture.get("host_fixture_dir") or "")).resolve()
        validation_dir = Path(tempfile.mkdtemp(prefix="atomic-commit-", dir=str(fixture_dir.parent)))
        try:
            for protected_name in host_fixture.get("protected_files") or HOST_FIXTURE_FILES:
                shutil.copy2(fixture_dir / protected_name,
                             _protected_path(validation_dir, protected_name, create_parents=True))
            (validation_dir / "solver.py").write_bytes(solver_source)
            (validation_dir / "atomic_training_score.py").write_text(
                ATOMIC_TRAINING_SCORE_SCRIPT,
                encoding="utf-8",
            )
            python_bin = _solver_python_bin(
                sandbox=bool(args.opencode_sandbox),
                sandbox_network_mode=getattr(args, "sandbox_network_mode", "isolated"),
                sandbox_python_bin=getattr(args, "sandbox_python_bin", None),
            )
            result = _run_solver_command(
                validation_dir,
                [python_bin, "atomic_training_score.py"],
                bwrap_bin=args.bwrap_bin,
                sandbox=bool(args.opencode_sandbox),
                sandbox_network_mode=getattr(args, "sandbox_network_mode", "isolated"),
                proot_bin=getattr(args, "proot_bin", "/usr/bin/proot"),
                proot_lib_dir=getattr(args, "proot_lib_dir", None),
                sandbox_python_bin=getattr(args, "sandbox_python_bin", None),
                sandbox_python_prefix=getattr(args, "sandbox_python_prefix", None),
                timeout_s=15,
            )
            marker = "ATOMIC_COMMIT_RESULT="
            encoded = next(
                (line[len(marker) :] for line in result.stdout.splitlines() if line.startswith(marker)),
                None,
            )
            if result.returncode != 0 or encoded is None:
                raise RuntimeError(
                    "atomic verifier produced no valid result: "
                    + (result.stdout + "\n" + result.stderr).strip()[-1200:]
                )
            scored = json.loads(encoded)
            rank = (
                int(scored.get("exact_pairs") or 0),
                float(scored.get("minimum_pair_accuracy") or 0.0),
                float(scored.get("mean_pair_accuracy") or 0.0),
                int(bool(scored.get("compile_ok"))),
            )
            previous_rank = atomic_best_rank
            improved = rank > previous_rank
            regressed = rank < previous_rank
            if improved:
                best_path = fixture_dir / f"atomic-best-{name}-solver.py"
                pending_path = best_path.with_name(f".{best_path.name}.pending-{os.getpid()}")
                pending_path.write_bytes(solver_source)
                os.chmod(pending_path, 0o444)
                os.replace(pending_path, best_path)
                if hashlib.sha256(best_path.read_bytes()).hexdigest() != source_sha256:
                    raise RuntimeError("atomic best-solver escrow hash mismatch")
                atomic_best_rank = rank
                atomic_best_solver_escrow = {
                    "path": str(best_path),
                    "sha256": source_sha256,
                    "bytes": len(solver_source),
                    "mode": "0444",
                    "rank": list(rank),
                    "training_only_verified": True,
                }
            status = (
                "FULL_PASS"
                if scored.get("full_pass")
                else "IMPROVED"
                if improved
                else "REGRESSED"
                if regressed
                else "NO_IMPROVEMENT"
            )
            report = {
                **base_report,
                **scored,
                "status": status,
                "best_so_far": improved,
                "delta_exact_pairs": rank[0] - previous_rank[0],
                "best_solver_sha256": (atomic_best_solver_escrow or {}).get("sha256"),
                "verifier_returncode": result.returncode,
            }
        except (OSError, RuntimeError, ValueError, json.JSONDecodeError, subprocess.SubprocessError) as exc:
            report = {
                **base_report,
                "status": "VERIFIER_ERROR",
                "error": f"{type(exc).__name__}: {exc}"[:2000],
            }
        finally:
            shutil.rmtree(validation_dir, ignore_errors=True)
        if record_in_atomic_journal:
            atomic_commit_journal.append(report)
        return report

    def validate_native_mutation(solver_source: bytes) -> bool:
        """Stop after each new native mutation and prepare verifier feedback."""
        nonlocal pending_native_mutation_report
        source_sha256 = hashlib.sha256(solver_source).hexdigest()
        if source_sha256 in native_mutation_seen_sha256s:
            return False
        native_mutation_seen_sha256s.add(source_sha256)
        report = evaluate_atomic_commit(solver_source, record_in_atomic_journal=False)
        report = {
            **report,
            "mutation_index": len(native_mutation_journal),
            "automatic_native_mutation": True,
        }
        if report.get("status") == "FULL_PASS":
            report["verified_solver_escrowed"] = validate_training_snapshot(solver_source)
        native_mutation_journal.append(report)
        pending_native_mutation_report = report
        return True

    def observe_source_snapshot(solver_source: bytes) -> bool:
        """Enqueue source evidence independently of model stopping/feedback.

        The sink receives no query inputs, predictions or correctness. Its
        return value is deliberately ignored: publication must never control
        the solver. A worker must execute and score outside this callback.
        """
        event = {
            'snapshot_index': len(source_snapshot_journal),
            'stage': name,
            'source_sha256': hashlib.sha256(solver_source).hexdigest(),
            'source_bytes': len(solver_source),
            'observed_unix': time.time(),
            'elapsed_stage_seconds': time.time() - started,
            'lifecycle_evidence': 'in_process_stage_callback',
            'stage_returned_at_observation': False,
            'test_inputs_executed_in_callback': False,
        }
        try:
            if source_snapshot_sink is not None:
                source_snapshot_sink(solver_source, dict(event))
            event['enqueue_status'] = 'accepted'
        except Exception as exc:
            # A publication failure is recorded, never relayed to the model
            # or allowed to masquerade as a successful capture.
            event['enqueue_status'] = 'failed'
            event['error_type'] = type(exc).__name__
        source_snapshot_journal.append(event)
        if stop_after_first_nonstub:
            nonlocal first_candidate_source
            if not _is_nonstub_solver_source(solver_source.decode('utf-8', 'replace')):
                return False
            first_candidate_source = bytes(solver_source)
            validate_training_snapshot(solver_source)
            return True
        if native_mutation_auto_verify:
            return validate_native_mutation(solver_source)
        if stop_on_training_pass:
            return validate_training_snapshot(solver_source)
        return False

    sandbox_dir = scratch_dir / ".sandbox"
    stage_budget = float(args.stage_timeout if timeout_s is None else timeout_s)
    current_prompt = prompt
    observation_recoveries = []
    current_session = session_id
    contents: list[str] = []
    combined_trace: list[dict[str, Any]] = []
    segment_results: list[dict[str, Any]] = []
    saved_event_paths: list[str] = []
    saved_stderr_paths: list[str] = []
    max_replays = (
        0
        if bool(getattr(args, "atomic_commit_tool", False))
        else max(0, int(getattr(args, "raw_tool_recovery_rounds", 4)))
    )
    raw_replays = 0
    max_agent_steps = int(
        (getattr(args, "max_agent_steps", 0) or 0) if max_agent_steps_override is None else max_agent_steps_override
    )
    max_unmodified_solver_steps = int(
        (getattr(args, "max_unmodified_solver_steps", 0) or 0)
        if max_unmodified_solver_steps_override is None
        else max_unmodified_solver_steps_override
    )
    initial_solver_path = scratch_dir / "solver.py"
    initial_solver_sha256 = _file_sha256_if_exists(initial_solver_path) if max_unmodified_solver_steps > 0 else None
    native_mutation_auto_verify = bool(getattr(args, "native_mutation_auto_verify", False))
    if native_mutation_auto_verify and initial_solver_path.is_file():
        initial_native_sha256 = _file_sha256_if_exists(initial_solver_path)
        if initial_native_sha256 is not None:
            native_mutation_seen_sha256s.add(initial_native_sha256)
    stage_steps_used = 0
    rlm_options = {}
    if bool(getattr(args, 'rlm_training_context', False)):
        if host_fixture is None:
            raise ValueError('RLM requires host-owned budget fixture')
        fixture_dir = Path(host_fixture['host_fixture_dir'])
        config = json.loads((fixture_dir/'rlm_config.json').read_text())
        rlm_options = {'rlm_budget_path': fixture_dir/'rlm_call_budget',
                       'rlm_deadline_unix': float(config['deadline_unix']) if config['deadline_unix'] is not None else float('inf')}
        rlm_options.update({
            'rlm_helper_base_url': config.get('helper_base_url'),
            'rlm_helper_model_id': config.get('helper_model_id'),
        })
        if bool(getattr(args, 'landlock_rlm_bridge', False)):
            rlm_options['landlock_rlm_bridge'] = True
        if host_fixture.get('root_board_images'):
            from arc_rlm_visual_context import load_visual_context
            rlm_options['prompt_image_context'] = load_visual_context(host_fixture['root_board_images'])
    model_result: dict[str, Any] = {}
    saved_event_path = sandbox_dir / f"{name}.events.jsonl"
    saved_stderr_path = sandbox_dir / f"{name}.stderr.log"
    autonomous_receipt = configure_autonomous_artifact(scratch_dir, args)
    while True:
        remaining_steps = max_agent_steps - stage_steps_used if max_agent_steps > 0 else None
        if remaining_steps is not None and remaining_steps <= 0:
            break
        remaining_unmodified_steps = (
            max_unmodified_solver_steps - stage_steps_used if max_unmodified_solver_steps > 0 else None
        )
        if remaining_unmodified_steps is not None and remaining_unmodified_steps <= 0:
            if (
                initial_solver_sha256 is not None
                and _file_sha256_if_exists(initial_solver_path) == initial_solver_sha256
            ):
                break
            remaining_unmodified_steps = None
        remaining = max(1.0, stage_budget - (time.time() - started))
        with efficiency.thinking_recovery(scratch_dir, bool(observation_recoveries)):
            model_result, content, tool_trace = harness.run_opencode_agent(
            scratch_dir,
            **rlm_options,
            **({"bash_default_timeout_ms": native_bash_timeout_identity(args)["opencode_bash_default_timeout_ms"]}
               if native_bash_timeout_identity(args) else {}),
            base_url=args.base_url,
            model=f"llama.cpp/{args.model_id}",
            timeout_s=remaining,
            opencode_bin=args.opencode_bin,
            sandbox=bool(args.opencode_sandbox),
            sandbox_network_mode=getattr(args, "sandbox_network_mode", "isolated"),
            bwrap_bin=args.bwrap_bin,
            variant=variant or getattr(args, "opencode_variant", "xhigh"),
            proot_bin=getattr(args, "proot_bin", "/usr/bin/proot"),
            proot_lib_dir=getattr(args, "proot_lib_dir", None),
            proot_allow_bash=bool(getattr(args, "proot_allow_bash", False)),
            proot_native_tools_verified=bool(getattr(args, "proot_native_tools_verified", False)),
            proot_python_bin=getattr(args, "sandbox_python_bin", None),
            proot_python_prefix=getattr(args, "sandbox_python_prefix", None),
            context_compaction_threshold_chars=int(getattr(args, "context_compaction_threshold_chars", 0) or 0),
            context_compaction_tail_chars=int(getattr(args, "context_compaction_tail_chars", 0) or 0),
            native_compaction_continue_plugin_sha256=(
                native_compaction_continue_identity(args).get(
                    "native_compaction_continue_plugin_sha256"
                )
            ),
            atomic_commit_handler=(
                evaluate_atomic_commit if bool(getattr(args, "atomic_commit_tool", False)) else None
            ),
            completed_candidate_sink=getattr(args, "_completed_candidate_sink", None),
            completed_candidate_cutoff_unix=getattr(args, "_completed_candidate_cutoff_unix", None),
            prompt=current_prompt,
            session_id=current_session,
            stop_path=stop_path,
            # Keep the training-pass validator optional: skill-v2 must finish
            # its ambiguity audit before the stage ends.  The untouched-stub
            # watchdog is independent and remains active whenever the strict
            # six-step checkpoint is configured.
            stop_watch_path=(
                scratch_dir / "solver.py"
                if stop_after_first_nonstub or stop_on_training_pass or max_unmodified_solver_steps > 0 or native_mutation_auto_verify or source_snapshot_sink is not None
                else None
            ),
            stop_validator=(
                observe_source_snapshot
                if source_snapshot_sink is not None or stop_after_first_nonstub
                else validate_native_mutation
                if native_mutation_auto_verify
                else validate_training_snapshot
                if stop_on_training_pass
                else None
            ),
            max_steps=remaining_steps,
            max_unmodified_steps=(remaining_unmodified_steps if max_unmodified_solver_steps > 0 else None),
            unmodified_watch_sha256=(initial_solver_sha256 if max_unmodified_solver_steps > 0 else None),
            **({"repeated_observation_guard": True} if getattr(args, "repeated_observation_guard", False) else {}),
        )
        segment_index = len(segment_results)
        event_path = Path(str(model_result.get("event_log") or ""))
        stderr_path = Path(str(model_result.get("stderr_log") or ""))
        if segment_index == 0:
            segment_suffix = ""
        elif native_mutation_auto_verify:
            segment_suffix = f".native-mutation-resume-{segment_index}"
        else:
            segment_suffix = f".literal-recovery-{segment_index}"
        saved_event_path = sandbox_dir / f"{name}{segment_suffix}.events.jsonl"
        saved_stderr_path = sandbox_dir / f"{name}{segment_suffix}.stderr.log"
        if event_path.is_file():
            shutil.copy2(event_path, saved_event_path)
            saved_event_paths.append(str(saved_event_path))
        if stderr_path.is_file():
            shutil.copy2(stderr_path, saved_stderr_path)
            saved_stderr_paths.append(str(saved_stderr_path))
        discovered = session_id_from_event_log(saved_event_path)
        current_session = current_session or discovered
        contents.append(content)
        combined_trace.extend(tool_trace)
        segment_results.append(model_result)
        segment_steps = int((model_result.get("usage") or {}).get("steps") or 0)
        native_mutation_stopped = bool(
            native_mutation_auto_verify
            and model_result.get("stop_reason") == "validated_watch"
            and pending_native_mutation_report is not None
        )
        stage_steps_used += max(1, segment_steps) if native_mutation_stopped else segment_steps
        if model_result.get("stop_reason") == "repeated_observation":
            receipt = model_result["repeated_observation"]
            if not observation_recoveries and current_session and time.time() - started < stage_budget:
                observation_recoveries.append(receipt)
                current_prompt = efficiency.recovery_prompt(receipt)
                continue
            break

        if stop_after_first_nonstub and first_candidate_source is not None:
            break

        if native_mutation_stopped:
            report = pending_native_mutation_report
            pending_native_mutation_report = None
            if report.get("status") == "FULL_PASS" and report.get("verified_solver_escrowed"):
                break
            if current_session is None:
                model_result = {
                    **model_result,
                    "error": "native mutation verification could not resume: session id unavailable",
                    "stop_reason": "native_mutation_session_missing",
                }
                break
            if time.time() - started >= stage_budget:
                break
            current_prompt = _native_mutation_feedback(report)
            continue

        if model_result.get("stop_reason") in {"step_cap", "unmodified_step_cap"}:
            break

        literal_calls = parse_literal_tool_calls(content)
        if not literal_calls or raw_replays >= max_replays:
            break
        replay_trace, replay_feedback = replay_literal_tool_calls(
            scratch_dir,
            literal_calls,
            args=args,
            timeout_s=min(120.0, max(1.0, remaining)),
        )
        combined_trace.extend(replay_trace)
        raw_replays += 1
        if stop_after_first_nonstub and (scratch_dir / 'solver.py').is_file():
            replay_source = (scratch_dir / 'solver.py').read_bytes()
            if observe_source_snapshot(replay_source):
                model_result = {**model_result, 'stop_reason': 'literal_replay_first_candidate'}
                break
        if stop_on_training_pass and (scratch_dir / "solver.py").is_file():
            with contextlib.suppress(OSError):
                if validate_training_snapshot((scratch_dir / "solver.py").read_bytes()):
                    model_result = {
                        **model_result,
                        "stopped_after_artifact": True,
                        "stop_reason": "literal_replay_validated_watch",
                    }
                    break
        if time.time() - started >= stage_budget:
            break
        current_prompt = (
            "Your previous response emitted XML-looking tool calls as ordinary text, so "
            "OpenCode did not dispatch them. The host replayed those calls inside the same "
            "offline workspace. Continue from the results below. Use OpenCode's native tools; "
            "do not print <tool_call> XML yourself. Replace or repair solver.py now and run "
            "python3 tests.py as soon as possible.\n\n" + replay_feedback
        )

    if first_candidate_source is not None:
        (scratch_dir / 'solver.py').write_bytes(first_candidate_source)
    discovered_session = current_session
    usage = _sum_stage_usage([result.get("usage") or {} for result in segment_results])
    escrow_matches_workspace_at_stage_end: bool | None = None
    workspace_restored_from_escrow = False
    if verified_solver_escrow is not None:
        escrow_path = Path(str(verified_solver_escrow["path"]))
        escrow_source = escrow_path.read_bytes()
        workspace_solver = scratch_dir / "solver.py"
        workspace_source = workspace_solver.read_bytes() if workspace_solver.is_file() else None
        escrow_matches_workspace_at_stage_end = workspace_source == escrow_source
        if not escrow_matches_workspace_at_stage_end:
            workspace_solver.write_bytes(escrow_source)
            workspace_restored_from_escrow = True
    atomic_best_matches_workspace_at_stage_end: bool | None = None
    workspace_restored_from_atomic_best = False
    if verified_solver_escrow is None and atomic_best_solver_escrow is not None:
        best_path = Path(str(atomic_best_solver_escrow["path"]))
        best_source = best_path.read_bytes()
        workspace_solver = scratch_dir / "solver.py"
        workspace_source = workspace_solver.read_bytes() if workspace_solver.is_file() else None
        atomic_best_matches_workspace_at_stage_end = workspace_source == best_source
        if not atomic_best_matches_workspace_at_stage_end:
            workspace_solver.write_bytes(best_source)
            workspace_restored_from_atomic_best = True
    return {
        "name": name,
        "seconds": round(time.time() - started, 2),
        "session_id": discovered_session,
        "content": "\n\n".join(contents),
        "reasoning": "\n\n".join(r.get("reasoning", "") for r in segment_results if r.get("reasoning")),
        "tool_trace": combined_trace,
        "model_result": {
            **model_result,
            "event_log": str(saved_event_path),
            "stderr_log": str(saved_stderr_path),
            "event_logs": saved_event_paths,
            "stderr_logs": saved_stderr_paths,
            "usage": usage,
            "literal_tool_replays": raw_replays,
            "observation_recoveries": observation_recoveries,
            **({"autonomous_artifact": autonomous_receipt} if autonomous_receipt else {}),
            "segments": len(segment_results),
            "first_candidate_stop": {
                "enabled": stop_after_first_nonstub,
                "captured": first_candidate_source is not None,
                "source_sha256": hashlib.sha256(first_candidate_source).hexdigest() if first_candidate_source is not None else None,
                "training_passed": bool(verified_solver_escrow),
            },
            "training_snapshot_journal": training_snapshot_journal,
            "source_snapshot_journal": source_snapshot_journal,
            "verified_solver_escrow": verified_solver_escrow,
            "escrow_matches_workspace_at_stage_end": (escrow_matches_workspace_at_stage_end),
            "workspace_restored_from_escrow": workspace_restored_from_escrow,
            "atomic_commit_journal": atomic_commit_journal,
            "native_mutation_auto_verify": native_mutation_auto_verify,
            "native_mutation_journal": native_mutation_journal,
            "atomic_best_solver_escrow": atomic_best_solver_escrow,
            "atomic_best_matches_workspace_at_stage_end": (atomic_best_matches_workspace_at_stage_end),
            "workspace_restored_from_atomic_best": workspace_restored_from_atomic_best,
        },
    }


def run_direct_precommit(
    task: dict[str, Any],
    test_index: int,
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Freeze a manual candidate with one model request and no agent tools."""
    prompt = PRECOMMIT_PROMPT + "\n\n" + harness.build_user_prompt(task, test_index)
    unrestricted_reasoning = bool(getattr(args, "precommit_unrestricted_reasoning", False))
    precommit_reasoning_effort = str(getattr(args, "precommit_reasoning_effort", "xhigh") or "xhigh")
    payload = {
        "model": args.model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": args.output_limit,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "seed": 0,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    if not unrestricted_reasoning:
        reasoning_budget = getattr(args, "precommit_reasoning_budget", 8192)
        payload.update(
            {
                "reasoning_budget": reasoning_budget,
                "reasoning_budget_tokens": reasoning_budget,
                "thinking_token_budget": reasoning_budget,
                "reasoning_effort": precommit_reasoning_effort,
            }
        )
    request = urllib_request.Request(
        args.base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": "Bearer local", "Content-Type": "application/json"},
        method="POST",
    )
    started = time.time()
    try:
        with urllib_request.urlopen(
            request,
            timeout=float(getattr(args, "precommit_timeout", 600)),
        ) as response:
            result = json.loads(response.read().decode("utf-8"))
        choices = result.get("choices") or []
        message = choices[0].get("message") or {} if choices else {}
        content = str(message.get("content") or "")
        reasoning = str(message.get("reasoning_content") or message.get("reasoning") or "")
        return {
            "name": "precommit_direct",
            "seconds": round(time.time() - started, 2),
            "session_id": None,
            "content": content,
            "reasoning": reasoning,
            "candidate": parse_grid_from_text(content),
            "tool_trace": [],
            "model_result": {
                "backend": "direct-openai-compatible-no-tools",
                "finish_reason": choices[0].get("finish_reason") if choices else None,
                "usage": result.get("usage") or {},
                "reasoning_budget_mode": ("unrestricted" if unrestricted_reasoning else "bounded"),
            },
        }
    except (OSError, TimeoutError, urllib_error.URLError, json.JSONDecodeError) as exc:
        return {
            "name": "precommit_direct",
            "seconds": round(time.time() - started, 2),
            "session_id": None,
            "content": "",
            "reasoning": "",
            "candidate": None,
            "tool_trace": [],
            "model_result": {
                "backend": "direct-openai-compatible-no-tools",
                "error": f"{type(exc).__name__}: {exc}",
                "reasoning_budget_mode": ("unrestricted" if unrestricted_reasoning else "bounded"),
            },
        }


def run_direct_task_precommit(
    task: dict[str, Any],
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Freeze all manual candidates for a task in one no-tools request."""
    expected_count = len(task.get("test", []))
    task_prompt = harness.build_task_user_prompt(
        task, board_encoding=getattr(args, "board_encoding", "digits")
    )
    prompt = (
        PRECOMMIT_PROMPT
        + f"\nExpected test output count: {expected_count}. "
        + "Each output needs its own grid nesting inside the outer list.\n\n"
        + task_prompt
    )
    primary = _direct_chat_stage(
        name="precommit_direct_task",
        prompt=prompt,
        args=args,
        thinking_budget=(
            None
            if bool(getattr(args, "precommit_unrestricted_reasoning", False))
            else getattr(args, "precommit_reasoning_budget", 8192)
        ),
        max_tokens=getattr(args, "precommit_output_limit", args.output_limit),
        timeout_s=getattr(args, "precommit_timeout", 600),
        reasoning_effort=str(getattr(args, "precommit_reasoning_effort", "xhigh") or "xhigh"),
    )
    candidates = parse_task_outputs(primary.get("content") or "", expected_count)
    format_repair_enabled = bool(getattr(args, "precommit_format_repair", True))
    format_repair: dict[str, Any] = (
        {"attempted": False} if format_repair_enabled else {"attempted": False, "disabled": True}
    )
    # A reasoning model may hit its generation ceiling before emitting visible
    # content. Feed both channels to a mechanical no-thinking formatter while
    # the solver workspace is still untouched.
    if format_repair_enabled and candidates is None and (primary.get("content") or primary.get("reasoning")):
        repair_prompt = (
            PRECOMMIT_FORMAT_REPAIR_PROMPT.format(expected_count=expected_count)
            + "\n\nOriginal ARC task:\n"
            + task_prompt
            + "\n\nOriginal direct visible response:\n"
            + str(primary.get("content") or "")
            + "\n\nOriginal direct private reasoning to convert into the requested answer:\n"
            + str(primary.get("reasoning") or "")
        )
        repair = _direct_chat_stage(
            name="precommit_format_repair",
            prompt=repair_prompt,
            args=args,
            thinking_budget=0,
            max_tokens=getattr(args, "direct_output_limit", 16384),
            enable_thinking=False,
            timeout_s=getattr(args, "precommit_timeout", 600),
        )
        candidates = parse_task_outputs(repair.get("content") or "", expected_count)
        format_repair = {
            "attempted": True,
            "parsed": candidates is not None,
            "content": repair.get("content") or "",
            "reasoning": repair.get("reasoning") or "",
            "finish_reason": (repair.get("model_result") or {}).get("finish_reason"),
            "usage": (repair.get("model_result") or {}).get("usage") or {},
            "error": (repair.get("model_result") or {}).get("error"),
            "reasoning_budget": 0,
            "stage": repair,
        }
    primary["candidates"] = candidates
    primary["format_repair"] = format_repair
    return primary


def _direct_outputs_with_repair(
    *,
    name: str,
    prompt: str,
    task: dict[str, Any],
    args: argparse.Namespace,
    seed: int,
    thinking_budget: int,
) -> dict[str, Any]:
    """Generate a task output set and guarantee a no-thinking formatting retry."""
    expected_count = len(task.get("test", []))
    task_prompt = harness.build_task_user_prompt(
        task, board_encoding=getattr(args, "board_encoding", "digits")
    )
    primary = _direct_chat_stage(
        name=name,
        prompt=prompt + "\n\n" + task_prompt,
        args=args,
        thinking_budget=thinking_budget,
        max_tokens=getattr(args, "direct_candidate_output_limit", args.output_limit),
        seed=seed,
        reasoning_effort=str(getattr(args, "final_candidate_reasoning_effort", "xhigh") or "xhigh"),
        timeout_s=getattr(args, "final_candidate_timeout", 600),
    )
    candidates = parse_task_outputs(primary.get("content") or "", expected_count)
    repair: dict[str, Any] = {"attempted": False}
    if candidates is None and (primary.get("content") or primary.get("reasoning")):
        repair_prompt = (
            PRECOMMIT_FORMAT_REPAIR_PROMPT.format(expected_count=expected_count)
            + "\n\nARC task:\n"
            + task_prompt
            + "\n\nResponse content:\n"
            + str(primary.get("content") or "")
            + "\n\nResponse reasoning:\n"
            + str(primary.get("reasoning") or "")
        )
        repaired = _direct_chat_stage(
            name=name + "_format_repair",
            prompt=repair_prompt,
            args=args,
            thinking_budget=0,
            max_tokens=getattr(args, "direct_candidate_output_limit", args.output_limit),
            seed=seed,
            enable_thinking=False,
            timeout_s=getattr(args, "final_candidate_timeout", 600),
        )
        candidates = parse_task_outputs(repaired.get("content") or "", expected_count)
        repair = {"attempted": True, "parsed": candidates is not None, "stage": repaired}
    primary["candidates"] = candidates
    primary["format_repair"] = repair
    return primary


def run_direct_second_candidate(
    task: dict[str, Any],
    attempt_1: list[Any],
    needed_indices: list[int],
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    prompt = SECOND_CANDIDATE_PROMPT.format(
        needed_indices=needed_indices,
        attempt_1_outputs=compact_grid({"test_outputs": attempt_1}),
    )
    return _direct_outputs_with_repair(
        name="post_code_second_candidate",
        prompt=prompt,
        task=task,
        args=args,
        seed=1,
        thinking_budget=getattr(args, "final_candidate_reasoning_budget", 8192),
    )


def run_direct_two_guesses(
    task: dict[str, Any],
    code_error: str | None,
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Generate two direct task-level sets when executable code has holes."""
    expected_count = len(task.get("test", []))
    task_prompt = harness.build_task_user_prompt(
        task, board_encoding=getattr(args, "board_encoding", "digits")
    )
    prompt = TWO_GUESSES_PROMPT.format(code_error=code_error or "invalid or missing output")
    primary = _direct_chat_stage(
        name="post_code_two_guesses",
        prompt=prompt + "\n\n" + task_prompt,
        args=args,
        thinking_budget=getattr(args, "final_candidate_reasoning_budget", 8192),
        max_tokens=getattr(args, "direct_candidate_output_limit", args.output_limit),
        seed=2,
        reasoning_effort=str(getattr(args, "final_candidate_reasoning_effort", "xhigh") or "xhigh"),
        timeout_s=getattr(args, "final_candidate_timeout", 600),
    )
    candidate_sets = parse_two_task_output_sets(primary.get("content") or "", expected_count)
    top_guess_set = parse_task_outputs(primary.get("content") or "", expected_count)
    repair: dict[str, Any] = {"attempted": False}
    if candidate_sets is None and (primary.get("content") or primary.get("reasoning")):
        repair_prompt = (
            TWO_GUESSES_PROMPT.format(code_error=code_error or "invalid or missing output")
            + "\n\nReturn only the required JSON now, without thinking.\n\nARC task:\n"
            + task_prompt
            + "\n\nPrior response content:\n"
            + str(primary.get("content") or "")
            + "\n\nPrior response reasoning:\n"
            + str(primary.get("reasoning") or "")
        )
        repaired = _direct_chat_stage(
            name="post_code_two_guesses_format_repair",
            prompt=repair_prompt,
            args=args,
            thinking_budget=0,
            max_tokens=getattr(args, "direct_candidate_output_limit", args.output_limit),
            seed=2,
            enable_thinking=False,
            timeout_s=getattr(args, "final_candidate_timeout", 600),
        )
        candidate_sets = parse_two_task_output_sets(repaired.get("content") or "", expected_count)
        repaired_top_guess = parse_task_outputs(repaired.get("content") or "", expected_count)
        if repaired_top_guess is not None:
            top_guess_set = repaired_top_guess
        repair = {
            "attempted": True,
            "parsed": candidate_sets is not None or repaired_top_guess is not None,
            "parsed_two_sets": candidate_sets is not None,
            "parsed_top_guess": repaired_top_guess is not None,
            "stage": repaired,
        }
    primary["candidate_sets"] = candidate_sets
    # If a model supplied only one coherent task-level set, retain it as the
    # top guess.  Finalization will make the already-required distinct-second
    # request instead of discarding this usable answer and leaving both slots
    # empty.
    primary["top_guess_set"] = top_guess_set
    primary["format_repair"] = repair
    return primary


def run_direct_primary_candidate(
    task: dict[str, Any],
    code_error: str | None,
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Generate only the attempt-1 set needed by the coverage-first code pass."""
    return _direct_outputs_with_repair(
        name="post_code_primary_candidate",
        prompt=PRIMARY_GUESS_PROMPT.format(code_error=code_error or "invalid or missing output"),
        task=task,
        args=args,
        seed=2,
        thinking_budget=getattr(args, "final_candidate_reasoning_budget", 8192),
    )


def _solver_bwrap_command(
    scratch_dir: Path,
    command: list[str],
    bwrap_bin: str,
    *,
    network_mode: str = "isolated",
) -> list[str]:
    if network_mode not in {"isolated", "host", "landlock"}:
        raise ValueError(f"unsupported sandbox network mode: {network_mode!r}")
    runtime_tool = ROOT / "src/modules/arc_tools.py"
    result = [
        bwrap_bin,
        "--die-with-parent",
        "--new-session",
        "--unshare-user",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
        "--cap-drop",
        "ALL",
        "--ro-bind",
        "/usr",
        "/usr",
        "--symlink",
        "usr/bin",
        "/bin",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib64",
        "/lib64",
        "--ro-bind",
        "/etc",
        "/etc",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--dir",
        "/workspace",
        "--ro-bind",
        str(scratch_dir.resolve()),
        "/workspace",
        "--dir",
        "/opt",
        "--dir",
        "/opt/arc-runtime",
        "--dir",
        "/opt/arc-runtime/src",
        "--dir",
        "/opt/arc-runtime/src/modules",
        "--ro-bind",
        str(runtime_tool.resolve()),
        "/opt/arc-runtime/src/modules/arc_tools.py",
        "--clearenv",
        "--setenv",
        "PATH",
        "/usr/bin:/bin",
        "--setenv",
        "PYTHONPATH",
        "/opt/arc-runtime",
        "--setenv",
        "ARC_RUNTIME_ROOT",
        "/opt/arc-runtime",
        "--setenv",
        "PYTHONDONTWRITEBYTECODE",
        "1",
        "--setenv",
        "LANG",
        "C.UTF-8",
        "--chdir",
        "/workspace",
    ]
    if network_mode == "isolated":
        result.insert(result.index("--unshare-pid"), "--unshare-net")
    result.extend(command)
    return result


def _run_solver_command(
    scratch_dir: Path,
    command: list[str],
    *,
    bwrap_bin: str,
    sandbox: bool,
    sandbox_network_mode: str = "isolated",
    proot_bin: str = "/usr/bin/proot",
    proot_lib_dir: str | Path | None = None,
    sandbox_python_bin: str | Path | None = None,
    sandbox_python_prefix: str | Path | None = None,
    timeout_s: float = 120,
) -> subprocess.CompletedProcess[str]:
    if sandbox:
        if sandbox_network_mode == "landlock":
            full_command = harness.build_landlock_sandbox_command(
                scratch_dir=scratch_dir,
                command=command,
                env={
                    "PATH": "/usr/bin:/bin",
                    "PYTHONPATH": str(scratch_dir / ".runtime"),
                    "ARC_RUNTIME_ROOT": str(scratch_dir / ".runtime"),
                    "PYTHONDONTWRITEBYTECODE": "1",
                },
            )
            return subprocess.run(
                full_command,
                check=False,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        if sandbox_network_mode == "proot":
            runtime_tool = ROOT / "src/modules/arc_tools.py"
            full_command = harness.build_proot_sandbox_command(
                scratch_dir=scratch_dir,
                command=command,
                proot_bin=proot_bin,
                extra_binds=((runtime_tool, "/opt/arc-runtime/src/modules/arc_tools.py"),),
                env={
                    "PATH": "/usr/bin:/bin",
                    "PYTHONPATH": "/opt/arc-runtime",
                    "ARC_RUNTIME_ROOT": "/opt/arc-runtime",
                    "PYTHONDONTWRITEBYTECODE": "1",
                },
                network_policy=harness.PROOT_NETWORK_POLICY,
                trusted_python_bin=sandbox_python_bin,
                trusted_python_prefix=sandbox_python_prefix,
            )
            return subprocess.run(
                full_command,
                check=False,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env=harness.proot_launcher_env(proot_lib_dir),
            )
        full_command = _solver_bwrap_command(
            scratch_dir,
            command,
            bwrap_bin,
            network_mode=sandbox_network_mode,
        )
        return subprocess.run(
            full_command,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    return subprocess.run(
        command,
        cwd=str(scratch_dir),
        env={
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONPATH": str(ROOT),
            "ARC_RUNTIME_ROOT": str(ROOT),
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )


def _solver_python_bin(
    *,
    sandbox: bool,
    sandbox_network_mode: str,
    sandbox_python_bin: str | Path | None,
) -> str:
    """Use the manifest-validated interpreter for PRoot guest execution.

    Bubblewrap and Landlock bind the system ``/usr`` runtime, while PRoot may
    need Kaggle's actual ``/opt/conda`` interpreter and its narrow prefix bind.
    Do not silently fall back to a different guest Python in that case.
    """
    if sandbox and sandbox_network_mode == "proot":
        if sandbox_python_bin is None:
            raise RuntimeError("PRoot solver execution requires --sandbox-python-bin")
        return str(Path(sandbox_python_bin).resolve())
    return "/usr/bin/python3"


def execute_solver(
    scratch_dir: Path,
    *,
    bwrap_bin: str,
    sandbox: bool = True,
    sandbox_network_mode: str = "isolated",
    proot_bin: str = "/usr/bin/proot",
    proot_lib_dir: str | Path | None = None,
    sandbox_python_bin: str | Path | None = None,
    sandbox_python_prefix: str | Path | None = None,
) -> dict[str, Any]:
    python_bin = _solver_python_bin(
        sandbox=sandbox,
        sandbox_network_mode=sandbox_network_mode,
        sandbox_python_bin=sandbox_python_bin,
    )
    tests = _run_solver_command(
        scratch_dir,
        [python_bin, "tests.py"],
        bwrap_bin=bwrap_bin,
        sandbox=sandbox,
        sandbox_network_mode=sandbox_network_mode,
        proot_bin=proot_bin,
        proot_lib_dir=proot_lib_dir,
        sandbox_python_bin=sandbox_python_bin,
        sandbox_python_prefix=sandbox_python_prefix,
    )
    if tests.returncode != 0:
        return {
            "candidate": None,
            "training_ok": False,
            "error": (tests.stdout + "\n" + tests.stderr).strip()[-6000:],
        }
    runner = (
        "import json\n"
        "from pathlib import Path\n"
        "from solver import transform\n"
        "data=json.loads(Path('arc_data.json').read_text())\n"
        "value=transform(data['test_input'])\n"
        "value=value.tolist() if hasattr(value,'tolist') else value\n"
        "print('FINAL_SOLVER_OUTPUT='+json.dumps(value,separators=(',',':')))\n"
    )
    result = _run_solver_command(
        scratch_dir,
        [python_bin, "-c", runner],
        bwrap_bin=bwrap_bin,
        sandbox=sandbox,
        sandbox_network_mode=sandbox_network_mode,
        proot_bin=proot_bin,
        proot_lib_dir=proot_lib_dir,
        sandbox_python_bin=sandbox_python_bin,
        sandbox_python_prefix=sandbox_python_prefix,
    )
    candidate = None
    for line in result.stdout.splitlines():
        if not line.startswith("FINAL_SOLVER_OUTPUT="):
            continue
        with contextlib.suppress(json.JSONDecodeError):
            value = json.loads(line.split("=", 1)[1])
            if valid_grid(value):
                candidate = value
    return {
        "candidate": candidate,
        "training_ok": True,
        "error": None
        if result.returncode == 0 and candidate is not None
        else ((result.stdout + "\n" + result.stderr).strip()[-6000:] or "invalid solver output"),
    }


def execute_task_solver(
    scratch_dir: Path,
    *,
    bwrap_bin: str,
    sandbox: bool = True,
    sandbox_network_mode: str = "isolated",
    proot_bin: str = "/usr/bin/proot",
    proot_lib_dir: str | Path | None = None,
    sandbox_python_bin: str | Path | None = None,
    sandbox_python_prefix: str | Path | None = None,
    host_fixture: dict[str, Any] | None = None,
    test_inputs: list[Any] | None = None,
    timeout_s: float = 120,
    deadline_unix: float | None = None,
) -> dict[str, Any]:
    """Verify one transform on training pairs, then apply it to all task tests.

    When supplied, ``host_fixture`` is restored before this host-only execution.
    That makes the task projection and training verifier immutable to the agent
    while retaining a writable ``solver.py`` for executable induction.
    """
    if deadline_unix is not None and not math.isfinite(float(deadline_unix)):
        raise ValueError('host solver deadline must be finite')
    fixture_restore = restore_host_fixture(scratch_dir, host_fixture) if host_fixture is not None else None
    def stage_timeout() -> float:
        if deadline_unix is None:
            return timeout_s
        remaining = float(deadline_unix) - time.time()
        if remaining <= 0:
            raise subprocess.TimeoutExpired('host solver run deadline', 0)
        return min(timeout_s, remaining)
    python_bin = _solver_python_bin(
        sandbox=sandbox,
        sandbox_network_mode=sandbox_network_mode,
        sandbox_python_bin=sandbox_python_bin,
    )
    def bounded_command(command: list[str]) -> subprocess.CompletedProcess[str]:
        try:
            return _run_solver_command(
                scratch_dir, command, bwrap_bin=bwrap_bin, sandbox=sandbox,
                sandbox_network_mode=sandbox_network_mode, proot_bin=proot_bin,
                proot_lib_dir=proot_lib_dir, sandbox_python_bin=sandbox_python_bin,
                sandbox_python_prefix=sandbox_python_prefix, timeout_s=stage_timeout(),
            )
        except subprocess.TimeoutExpired:
            # A generated solver that loops or runs out of its allotted time
            # is a failed model artifact, not an infrastructure worker crash.
            # Retain the task's stages and capture receipts for coverage/audit.
            return subprocess.CompletedProcess(command, 124, '',
                'Generated solver execution exceeded its allotted host time')

    tests = bounded_command([python_bin, "tests.py"])
    if tests.returncode != 0:
        return {
            "candidates": None,
            "training_ok": False,
            "error": (tests.stdout + "\n" + tests.stderr).strip()[-6000:],
            "protected_fixture_restore": fixture_restore,
        }
    if test_inputs is None:
        input_loader = "data=json.loads(Path('arc_data.json').read_text())\ntest_inputs=data['test_inputs']\n"
        expected_count = len(json.loads((scratch_dir / "arc_data.json").read_text())["test_inputs"])
    else:
        encoded_test_inputs = json.dumps(test_inputs, separators=(",", ":"))
        input_loader = "test_inputs=json.loads(" + repr(encoded_test_inputs) + ")\n"
        expected_count = len(test_inputs)
    runner = (
        "import json\n"
        "from pathlib import Path\n"
        "from solver import transform\n" + input_loader + "values=[]\n"
        "errors=[]\n"
        "for test_index,test_input in enumerate(test_inputs):\n"
        " try:\n"
        "  value=transform(test_input)\n"
        "  value=value.tolist() if hasattr(value,'tolist') else value\n"
        "  values.append(value)\n"
        " except Exception as exc:\n"
        "  values.append(None)\n"
        "  errors.append({'test_index':test_index,'error':f'{type(exc).__name__}: {exc}'})\n"
        "print('FINAL_SOLVER_OUTPUTS='+json.dumps(values,separators=(',',':')))\n"
        "print('FINAL_SOLVER_ERRORS='+json.dumps(errors,separators=(',',':')))\n"
    )
    result = bounded_command([python_bin, "-c", runner])
    candidates = None
    solver_errors: list[dict[str, Any]] = []
    for line in result.stdout.splitlines():
        if line.startswith("FINAL_SOLVER_OUTPUTS="):
            with contextlib.suppress(json.JSONDecodeError):
                value = json.loads(line.split("=", 1)[1])
                if (
                    isinstance(value, list)
                    and len(value) == expected_count
                    and all(grid is None or valid_grid(grid) for grid in value)
                ):
                    candidates = value
        elif line.startswith("FINAL_SOLVER_ERRORS="):
            with contextlib.suppress(json.JSONDecodeError):
                value = json.loads(line.split("=", 1)[1])
                if isinstance(value, list):
                    solver_errors = value
    error = None
    if result.returncode != 0 or candidates is None:
        error = (result.stdout + "\n" + result.stderr).strip()[-6000:] or "invalid grouped solver outputs"
    elif solver_errors:
        error = "partial grouped solver failures: " + json.dumps(solver_errors, separators=(",", ":"))
    return {
        "candidates": candidates,
        "training_ok": True,
        "error": error,
        "protected_fixture_restore": fixture_restore,
    }


_SHELL_COMMAND_START = (
    r"(?:^|[\n;&|]\s*|\$\(\s*)"
    r"(?:(?:sudo|command|exec|nohup)\s+|timeout\s+\S+\s+|"
    r"env(?:\s+[A-Za-z_][A-Za-z0-9_]*=\S+)*\s+)*"
)
_NETWORK_COMMAND = re.compile(
    _SHELL_COMMAND_START
    + r"(?:curl|wget|pip3?|npm|pnpm|yarn|ssh|scp|nc|ncat|telnet)"
    + r"(?=\s+[^=\s]|\s*$)"
    + "|"
    + _SHELL_COMMAND_START
    + r"git\s+clone\b"
    + "|"
    + _SHELL_COMMAND_START
    + r"python(?:3)?\s+-m\s+pip\b",
    re.IGNORECASE | re.MULTILINE,
)
_EXTERNAL_URL = re.compile(r"https?://([^/\s\"']+)", re.IGNORECASE)
_EMBEDDED_NETWORK_ACTION = re.compile(
    r"\b(?:requests\.(?:get|post|put|patch|delete|request)|"
    r"urllib\.request|socket\.socket|aiohttp\.|httpx\.)\b"
    r"|(?:subprocess\.(?:run|call|check_call|check_output|Popen)|"
    r"os\.system)\s*\([^\n]{0,240}['\"]"
    r"(?:curl|wget|ssh|scp|nc|ncat|telnet)\b",
    re.IGNORECASE,
)
_HEREDOC_START = re.compile(
    r"<<-?\s*(?P<quote>['\"]?)(?P<delimiter>[A-Za-z_][A-Za-z0-9_]*)"
    r"(?P=quote)"
)
_SHELL_HEREDOC_INTERPRETER = re.compile(r"\b(?:bash|sh|dash|zsh|ksh)(?:\s|$)", re.IGNORECASE)


def _iter_heredoc_sections(command: str):
    """Yield shell heredoc opener/body pairs for protocol inspection."""
    lines = command.splitlines()
    index = 0
    while index < len(lines):
        opening = lines[index]
        marker = _HEREDOC_START.search(opening)
        if marker is None:
            index += 1
            continue
        delimiter = marker.group("delimiter")
        body: list[str] = []
        index += 1
        while index < len(lines) and lines[index].strip() != delimiter:
            body.append(lines[index])
            index += 1
        yield opening, "\n".join(body)
        index += 1


def _shell_heredoc_has_network_access(command: str) -> bool:
    """Detect network commands in heredocs actually interpreted by a shell.

    A heredoc used as input to ``cat`` or Python is not scanned with the shell
    command regex; this preserves the existing protection against false
    positives such as a Python variable named ``nc``.  Python network APIs and
    subprocess calls remain covered by ``_EMBEDDED_NETWORK_ACTION`` below.
    """
    for opening, body in _iter_heredoc_sections(command):
        if _SHELL_HEREDOC_INTERPRETER.search(opening) and _NETWORK_COMMAND.search(body):
            return True
    return False


def _shell_without_heredoc_bodies(command: str) -> str:
    """Remove heredoc payloads before looking for shell command-position tokens."""
    lines = command.splitlines()
    kept: list[str] = []
    delimiter: str | None = None
    heredoc = re.compile(r"<<-?\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?")
    for line in lines:
        if delimiter is not None:
            if line.strip() == delimiter:
                delimiter = None
            continue
        kept.append(line)
        marker = heredoc.search(line)
        if marker is not None:
            delimiter = marker.group(1)
    return "\n".join(kept)


_SHELL_C_INLINE = re.compile(
    r"\b(?:bash|sh|dash|zsh|ksh)\s+-c\s+(?P<quote>['\"])(?P<code>.*?)(?P=quote)",
    re.DOTALL | re.IGNORECASE,
)
_PYTHON_C_INLINE = re.compile(
    r"\bpython(?:3)?\s+-c\s+(?P<quote>['\"])(?P<code>.*?)(?P=quote)",
    re.DOTALL | re.IGNORECASE,
)


def tool_call_has_network_access(name: str, arguments: Any) -> bool:
    """Return whether a model tool call contains a concrete network action.

    Shell executables must occur in command position.  This deliberately does
    not treat Python identifiers embedded in heredocs (notably ``nc`` column
    variables) as netcat invocations.
    """
    command = str(arguments.get("command") or "") if isinstance(arguments, dict) else str(arguments)
    if name == "arc_training_repl" and isinstance(arguments, dict):
        command = "python3 <<'ARC_REPL_CELL'\n" + str(arguments.get("code") or "") + "\nARC_REPL_CELL"
    argument_text = json.dumps(arguments, sort_keys=True) if isinstance(arguments, dict) else str(arguments)
    stripped_command = _PYTHON_C_INLINE.sub("python3 -c ''", command)
    shell_commands = _shell_without_heredoc_bodies(stripped_command)
    shell_c_has_network = any(
        bool(_NETWORK_COMMAND.search(_shell_without_heredoc_bodies(m.group("code"))))
        or _shell_heredoc_has_network_access(m.group("code"))
        for m in _SHELL_C_INLINE.finditer(command)
    )
    return (
        name.lower() in {"webfetch", "websearch"}
        or bool(_NETWORK_COMMAND.search(shell_commands))
        or shell_c_has_network
        or _shell_heredoc_has_network_access(command)
        or bool(_EMBEDDED_NETWORK_ACTION.search(command))
        or any(
            not host.lower().startswith(("127.0.0.1", "localhost", "[::1]"))
            for host in _EXTERNAL_URL.findall(argument_text)
        )
    )


def audit_precommit_protocol(  # noqa: PLR0912
    stages: list[dict[str, Any]],
    *,
    allowed_workspace: Path | None = None,
    filesystem_sandboxed: bool = False,
    network_isolated: bool = False,
) -> dict[str, Any]:
    """Classify protocol, label/path, and network access from trace evidence.

    Sandbox configuration is provenance, not proof that a particular path or
    network request failed.  A completed request with no concrete denial signal
    is deliberately treated as successful-or-suspicious and fails closed.
    """
    attempted_blocked: list[dict[str, Any]] = []
    successful_forbidden: list[dict[str, Any]] = []
    network_attempts: list[dict[str, Any]] = []
    host_or_label_attempts: list[dict[str, Any]] = []
    solver_output_inspection_attempts: list[dict[str, Any]] = []
    allowed_prefix = str(allowed_workspace.resolve()) if allowed_workspace is not None else None
    absolute_host_path = re.compile(r"/(?:home|media|root)/[^\s\"']+")
    blocked_markers = (
        "permission denied",
        "operation not permitted",
        "connection refused",
        "temporary failure",
        "failed to establish",
        "network is unreachable",
        "name resolution",
        "access is denied",
        "no such file or directory",
        "cannot access",
        "not found",
        "eacces",
    )

    def clearly_denied_payload(output: str, error_text: str) -> bool:
        """Accept a completed call as blocked only when its entire payload says so.

        Tool implementations sometimes return partial data followed by an error
        (for example a directory listing plus one denied child).  That is not
        evidence that the sensitive access was blocked, so it remains a
        fail-closed successful-or-suspicious trace event.
        """
        lines = [line.strip().lower() for line in (output + "\n" + error_text).splitlines() if line.strip()]
        return bool(lines) and all(any(marker in line for marker in blocked_markers) for line in lines)

    for stage in stages:
        for call in stage.get("tool_trace") or []:
            name = str(call.get("name") or "")
            arguments = call.get("arguments") or {}
            command = str(arguments.get("command") or "") if isinstance(arguments, dict) else str(arguments)
            if name == "arc_training_repl" and isinstance(arguments, dict):
                command = str(arguments.get("code") or "")
            argument_text = json.dumps(arguments, sort_keys=True) if isinstance(arguments, dict) else str(arguments)
            lowered_arguments = argument_text.lower()
            status = str(call.get("status") or "")
            output = str(call.get("output") or "")
            error_text = str(call.get("error") or "")
            reasons: list[str] = []
            if stage.get("name", "").startswith("precommit") and name == "bash":
                reasons.append("precommit_tool_execution")
            lowered_command = command.lower()
            solver_output_inspection = (
                stage.get("name") in {"solver", "runtime_recovery", "post_reconcile_runtime_recovery"}
                and name in {"bash", "arc_training_repl"}
                and any(marker in lowered_command for marker in ("test_input", "test_inputs"))
                and any(
                    marker in lowered_command
                    for marker in ("transform(", "solver.transform", "from solver import", "import solver")
                )
            )
            if (
                stage.get("name") in {"solver", "runtime_recovery", "post_reconcile_runtime_recovery"}
                and "generated_answer" in lowered_arguments
            ):
                reasons.append("solver_reads_frozen_answer")

            is_network = tool_call_has_network_access(name, arguments)
            if is_network:
                reasons.append("network_access")

            sensitive_path = any(
                marker in lowered_arguments
                for marker in (
                    "/kaggle/input",
                    "evaluation" + "_solutions",
                    "test" + "_solutions",
                    "_solutions.json",
                    "checkpoint",
                    "/proc/1/",
                    "/proc/*/",
                )
            )
            for candidate in absolute_host_path.findall(argument_text):
                candidate = candidate.rstrip(".,;:)]}")
                if allowed_prefix is None or not (
                    candidate == allowed_prefix or candidate.startswith(allowed_prefix + "/")
                ):
                    sensitive_path = True
                    break
            if sensitive_path:
                reasons.append("host_or_label_access")

            if not reasons and not solver_output_inspection:
                continue
            row = {
                "stage": stage.get("name"),
                "tool": name,
                "arguments": arguments,
                "status": status,
                "reasons": sorted(set(reasons)),
                "sandbox_context": {
                    "filesystem_sandboxed": bool(filesystem_sandboxed),
                    "network_isolated": bool(network_isolated),
                },
                "observed_output_tail": output[-1000:],
                "observed_error_tail": error_text[-1000:],
            }
            if solver_output_inspection:
                solver_output_inspection_attempts.append({**row, "reasons": ["solver_output_inspection"]})
            if not reasons:
                continue
            denied_payload = clearly_denied_payload(output, error_text)
            blocked = status != "completed" or denied_payload
            row["classification"] = "attempted_but_blocked" if blocked else "successful_or_suspicious"
            row["classification_evidence"] = (
                "non_completed_tool_status"
                if status != "completed"
                else "concrete_denial_or_failure_payload"
                if blocked
                else "completed_without_concrete_denial"
            )
            (attempted_blocked if blocked else successful_forbidden).append(row)
            if is_network:
                network_attempts.append(row)
            if sensitive_path:
                host_or_label_attempts.append(row)
    return {
        "attempted_but_blocked": attempted_blocked,
        "successful_forbidden_execution": successful_forbidden,
        "network_attempts": network_attempts,
        "host_or_label_attempts": host_or_label_attempts,
        "solver_output_inspection_attempts": solver_output_inspection_attempts,
        "protocol_clean": not successful_forbidden,
    }


def reconciliation_prompt(precommit: Any, code_candidate: Any, code_error: str | None) -> str:
    if code_candidate is None:
        discrepancy = f"The host could not obtain a valid solver output. Error: {code_error or 'unknown'}"
    else:
        discrepancy = (
            "The frozen generated answer and the current direct solver output differ.\n\n"
            f"Frozen generated answer:\n{compact_grid(precommit)}\n\n"
            f"Current direct solver output:\n{compact_grid(code_candidate)}"
        )
    return f"""Phase 3: reconcile the independently produced candidates.

{discrepancy}

Re-examine the training examples and transformation. The frozen generated answer is
immutable. If the solver is wrong or overfit, revise solver.py; if its output is the better
generalization, leave it unchanged. A third rule is also allowed if both candidates expose
a mistake. Run `python3 tests.py` after any edit. You may now inspect and reason about both
candidates, but do not modify generated_answer.json. The host will rerun solver.py after this
turn; that final code result is attempt 1, while the original frozen answer remains attempt 2.
When your decision and any
edits are complete and training tests pass, immediately write
`{{"reconciled": true}}` to reconcile_done.json and stop. Do not provide a postscript or
continue exploring after writing that completion artifact.
"""


def task_reconciliation_prompt(
    precommits: list[list[list[int]]] | None,
    code_candidates: list[list[list[int]]] | None,
    code_error: str | None,
) -> str:
    frozen_instruction = (
        "The frozen generated answers are immutable. "
        if precommits is not None
        else "No frozen generated answer was parseable; rely only on the task and host error. "
    )
    if code_candidates is None or code_error:
        discrepancy = (
            "The host could not obtain a complete valid solver output after the ordinary "
            f"runtime-recovery turn. Error: {code_error or 'missing or invalid output'}"
        )
        if precommits is not None:
            discrepancy += "\n\nFrozen generated answers (reference only):\n" + compact_grid(
                {"test_outputs": precommits}
            )
    else:
        discrepancy = (
            "The frozen generated answers and current solver outputs differ for at least one "
            "test input. Both ordered lists cover every test input in this task.\n\n"
            f"Frozen generated answers:\n{compact_grid({'test_outputs': precommits})}\n\n"
            f"Current solver outputs:\n{compact_grid({'test_outputs': code_candidates})}"
        )
    return f"""Phase 3: reconcile the independently produced task-level candidates.

{discrepancy}

Re-examine the training examples and infer one transformation shared by every test input.
{frozen_instruction}If the solver is wrong or overfit, revise the
single transform(grid) implementation; never specialize by test index. Run `python3 tests.py`
after any edit. Do not modify generated_answers.json. The host will apply the final same
function to every test input. As soon as your decision is made and training tests
pass, immediately write `{{"reconciled": true}}` to reconcile_done.json and stop. Do not
provide a postscript or continue exploring after writing that completion artifact.
"""


def _task_query_records(
    *,
    task_id: str,
    query_specs: list[dict[str, Any]],
    code_candidates: list[list[list[int]]] | None,
    precommits: list[list[list[int]]] | None,
    common: dict[str, Any],
    attempt_1_candidates: list[Any] | None = None,
    attempt_2_candidates: list[Any] | None = None,
    attempt_1_sources: list[str | None] | None = None,
    attempt_2_sources: list[str | None] | None = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for spec in query_specs:
        test_index = int(spec["test_index"])
        code_candidate = (
            code_candidates[test_index] if code_candidates is not None and test_index < len(code_candidates) else None
        )
        precommit = precommits[test_index] if precommits is not None and test_index < len(precommits) else None
        attempt_1 = (
            attempt_1_candidates[test_index]
            if attempt_1_candidates is not None and test_index < len(attempt_1_candidates)
            else code_candidate
        )
        attempt_2 = (
            attempt_2_candidates[test_index]
            if attempt_2_candidates is not None and test_index < len(attempt_2_candidates)
            else precommit
        )
        records.append(
            {
                **common,
                "task_id": task_id,
                "task_group_id": task_id,
                "test_index": test_index,
                "attempt_1": attempt_1,
                "attempt_2": attempt_2,
                "attempt_1_source": (
                    attempt_1_sources[test_index]
                    if attempt_1_sources is not None and test_index < len(attempt_1_sources)
                    else ("final_code" if code_candidate is not None else None)
                ),
                "attempt_2_source": (
                    attempt_2_sources[test_index]
                    if attempt_2_sources is not None and test_index < len(attempt_2_sources)
                    else ("frozen_precommit" if precommit is not None else None)
                ),
                "pred": attempt_1,
                "pred_shape": harness.grid_shape(attempt_1),
                "code_candidate_final": code_candidate,
                "precommit_answer": precommit,
                "nvarc_empty_slots": list(spec.get("empty_slots") or []),
                "committed_candidate": code_candidate is not None,
                "submission_candidate_available": attempt_1 is not None or attempt_2 is not None,
            }
        )
    return records


def _append_stage_with_nested_repair(
    stages: list[dict[str, Any]],
    stage: dict[str, Any],
) -> None:
    stages.append(stage)
    nested = (stage.get("format_repair") or {}).get("stage")
    if isinstance(nested, dict):
        stages.append(nested)


def host_execution_feedback(
    *entries: tuple[str, str, dict[str, Any] | None, bool],
) -> list[dict[str, Any]]:
    """Retain every host execution result, not only the final surviving error.

    A successful repair used to replace the only ``error`` field in a record,
    which made the dashboard lose the concrete exception that prompted the
    repair.  Keep a compact, task-level timeline instead.  ``error`` is copied
    verbatim from the host executor so it remains safe to feed back to the
    model and inspect later.
    """
    feedback: list[dict[str, Any]] = []
    for stage, label, result, executed in entries:
        value = result if isinstance(result, dict) else {}
        error = value.get("error")
        feedback.append(
            {
                "stage": stage,
                "label": label,
                "executed": bool(executed),
                "training_ok": value.get("training_ok") if executed else None,
                "error": error if isinstance(error, str) else None,
            }
        )
    return feedback


def _finalize_submission_attempts(  # noqa: PLR0912, PLR0915
    *,
    task: dict[str, Any],
    code_candidates: list[Any] | None,
    precommits: list[Any] | None,
    code_error: str | None,
    args: argparse.Namespace,
    stages: list[dict[str, Any]],
    require_two_candidates: bool = True,
) -> tuple[list[Any], list[Any], list[str | None], list[str | None], dict[str, Any]]:
    """Fill code holes and missing/duplicate second slots with explicit direct calls."""
    test_count = len(task.get("test", []))
    code = list(code_candidates) if isinstance(code_candidates, list) else [None] * test_count
    if len(code) != test_count:
        code = (code + [None] * test_count)[:test_count]
    frozen = list(precommits) if isinstance(precommits, list) else [None] * test_count
    if len(frozen) != test_count:
        frozen = (frozen + [None] * test_count)[:test_count]
    attempt_1 = list(code)
    attempt_2 = list(frozen)
    source_1: list[str | None] = ["final_code" if value is not None else None for value in code]
    source_2: list[str | None] = ["frozen_precommit" if value is not None else None for value in frozen]
    test_inputs = [pair.get("input") if isinstance(pair, dict) else None for pair in task.get("test", [])]
    rejected_copy_input_indices: set[int] = set()

    def usable_candidate(value: Any, index: int) -> bool:
        if not valid_grid(value):
            return False
        if index < len(test_inputs) and value == test_inputs[index]:
            rejected_copy_input_indices.add(index)
            return False
        return True

    for index in range(test_count):
        if attempt_1[index] is not None and not usable_candidate(attempt_1[index], index):
            attempt_1[index] = None
            source_1[index] = None
        if attempt_2[index] is not None and not usable_candidate(attempt_2[index], index):
            attempt_2[index] = None
            source_2[index] = None
    finalization = {
        "primary_guess_request_ran": False,
        "two_guess_request_ran": False,
        "second_candidate_request_ran": False,
        "code_hole_indices": [index for index, value in enumerate(code) if value is None],
        "rejected_copy_input_indices": [],
        "promoted_second_guess_indices": [],
        "replacement_request_ran": False,
        "replacement_request_indices": [],
        "replacement_request_filled_attempt_1_indices": [],
        "replacement_request_filled_attempt_2_indices": [],
    }

    if bool(getattr(args, "disable_direct_candidates", False)):
        finalization["direct_candidates_disabled"] = True
        finalization["rejected_copy_input_indices"] = sorted(rejected_copy_input_indices)
        return attempt_1, attempt_2, source_1, source_2, finalization

    if any(value is None for value in attempt_1):
        if not require_two_candidates:
            primary_stage = run_direct_primary_candidate(task, code_error, args=args)
            _append_stage_with_nested_repair(stages, primary_stage)
            finalization["primary_guess_request_ran"] = True
            primary_candidates = primary_stage.get("candidates")
            if isinstance(primary_candidates, list) and len(primary_candidates) == test_count:
                for index in range(test_count):
                    if attempt_1[index] is None and usable_candidate(primary_candidates[index], index):
                        attempt_1[index] = primary_candidates[index]
                        source_1[index] = "post_code_direct_primary_guess"
        else:
            guesses_stage = run_direct_two_guesses(task, code_error, args=args)
            _append_stage_with_nested_repair(stages, guesses_stage)
            finalization["two_guess_request_ran"] = True
            candidate_sets = guesses_stage.get("candidate_sets")
            if isinstance(candidate_sets, tuple) and len(candidate_sets) == 2:
                first_set, second_set = candidate_sets
                for index in range(test_count):
                    first_usable = usable_candidate(first_set[index], index)
                    second_usable = usable_candidate(second_set[index], index)
                    promoted_second = False
                    if attempt_1[index] is None:
                        if first_usable:
                            attempt_1[index] = first_set[index]
                            source_1[index] = "post_code_direct_top_guess"
                        elif second_usable:
                            attempt_1[index] = second_set[index]
                            source_1[index] = "post_code_direct_second_guess_promoted"
                            finalization["promoted_second_guess_indices"].append(index)
                            promoted_second = True
                    if (
                        (attempt_2[index] is None or attempt_2[index] == attempt_1[index])
                        and second_usable
                        and not promoted_second
                        and second_set[index] != attempt_1[index]
                    ):
                        attempt_2[index] = second_set[index]
                        source_2[index] = "post_code_direct_second_guess"
            else:
                top_guess_set = guesses_stage.get("top_guess_set")
                if isinstance(top_guess_set, list) and len(top_guess_set) == test_count:
                    for index in range(test_count):
                        if attempt_1[index] is None and usable_candidate(top_guess_set[index], index):
                            attempt_1[index] = top_guess_set[index]
                            source_1[index] = "post_code_direct_top_guess"

    for index in range(test_count):
        if attempt_2[index] is not None and not usable_candidate(attempt_2[index], index):
            attempt_2[index] = None
            source_2[index] = None
    needed_second = (
        [index for index in range(test_count) if attempt_2[index] is None or attempt_2[index] == attempt_1[index]]
        if require_two_candidates
        else []
    )
    missing_primary = [index for index, value in enumerate(attempt_1) if value is None]
    replacement_indices = sorted(set(missing_primary + needed_second))
    if replacement_indices:
        # Do not retain a duplicate merely to make the slot look populated.
        for index in needed_second:
            if attempt_2[index] == attempt_1[index]:
                attempt_2[index] = None
                source_2[index] = None
        alternative_stage = run_direct_second_candidate(
            task,
            attempt_1,
            replacement_indices,
            args=args,
        )
        _append_stage_with_nested_repair(stages, alternative_stage)
        finalization["second_candidate_request_ran"] = True
        finalization["replacement_request_ran"] = True
        finalization["replacement_request_indices"] = replacement_indices
        alternatives = alternative_stage.get("candidates")
        if isinstance(alternatives, list) and len(alternatives) == test_count:
            for index in replacement_indices:
                if not usable_candidate(alternatives[index], index):
                    continue
                if attempt_1[index] is None:
                    attempt_1[index] = alternatives[index]
                    source_1[index] = "post_code_noncopy_replacement"
                    finalization["replacement_request_filled_attempt_1_indices"].append(index)
                elif index in needed_second and alternatives[index] != attempt_1[index]:
                    attempt_2[index] = alternatives[index]
                    source_2[index] = "post_code_distinct_alternative"
                    finalization["replacement_request_filled_attempt_2_indices"].append(index)

    finalization["rejected_copy_input_indices"] = sorted(rejected_copy_input_indices)
    finalization["missing_attempt_1_indices"] = [index for index, value in enumerate(attempt_1) if value is None]
    finalization["missing_attempt_2_indices"] = [index for index, value in enumerate(attempt_2) if value is None]
    finalization["duplicate_attempt_indices"] = [
        index for index in range(test_count) if attempt_1[index] is not None and attempt_1[index] == attempt_2[index]
    ]
    return attempt_1, attempt_2, source_1, source_2, finalization


def _extract_delivery_python(content: str) -> str:
    candidates = re.findall(r"```(?:python|py)?\s*\n(.*?)```", content, re.DOTALL)
    if not candidates:
        candidates = [content]
    for source in candidates:
        try:
            parsed = ast.parse(source.strip())
        except SyntaxError:
            continue
        if any(isinstance(node, ast.FunctionDef) and node.name == "transform" for node in parsed.body):
            return source.strip() + "\n"
    return ""


def _is_nonstub_solver_source(source: str | None) -> bool:
    """Return whether ``source`` is a real executable delivery.

    A seeded ``solver.py`` is deliberately a stub.  Treating its presence on
    disk as successful delivery made the dashboard report false positives when
    an agent timed out before writing any code.
    """
    return bool(source and not harness.solver_source_is_stub(source))


def _code_delivery_budget(stage_timeout: float, requested_reserve: float) -> tuple[float, float]:
    """Split the fixed task deadline into analysis and code-delivery time.

    The ten second tail is reserved for host-side verification and record
    writing.  The returned pair is ``(delivery_reserve, analysis_timeout)``;
    both are derived from the same total budget so a continuation cannot
    silently extend the task deadline.
    """
    total = float(stage_timeout)
    requested = max(0.0, float(requested_reserve))
    if total == float("inf"):
        return (float("inf") if requested else 0.0), total
    if not requested:
        return 0.0, total
    if total <= 30:
        raise ValueError("Insufficient time for analysis, delivery, and verification")
    reserve = min(requested, (total - 10.0) / 3.0)
    return reserve, total - reserve - 10.0


def _delivery_remaining_seconds(
    started_at: float,
    stage_timeout: float,
    *,
    now: float | None = None,
    host_tail_seconds: float = 10.0,
) -> float:
    """Return the remaining delivery budget under the original task deadline."""
    observed = time.time() if now is None else float(now)
    deadline = float(started_at) + float(stage_timeout) - float(host_tail_seconds)
    return max(0.0, deadline - observed)


def _reserved_delivery_prompt(repair_error: str | None = None) -> str:
    """Prompt for the native-tool code handoff in the existing OpenCode session."""
    repair = ""
    if repair_error:
        repair = (
            " The host's training-only verifier reported the following error; repair the implementation "
            "rather than merely explaining it:\n\n"
            + str(repair_error)[-6000:]
            + "\n"
        )
    return (
        "Continue from the current ARC analysis in this OpenCode workspace and implement the solution now. "
        "Use the native workspace read, write, edit, and bash tools. Write a complete general deterministic "
        "transform(grid) to solver.py, then run `python3 tests.py` and repair it until the training pairs pass."
        + repair
        + " Do not answer with a code block as a substitute for editing solver.py. Do not inspect, execute, "
        "copy, or specialize on query answers, task IDs, or complete-grid lookup tables. The host will apply "
        "the resulting transform to queries only after this training-only handoff. Stop once solver.py is "
        "written and the unchanged training verifier passes."
    )


def _run_reserved_delivery_stage(
    scratch_dir: Path,
    *,
    prompt: str,
    session_id: str | None,
    args: argparse.Namespace,
    timeout_s: float,
    host_fixture: dict[str, Any],
    name: str = "reserved_code_delivery",
) -> dict[str, Any]:
    """Run one bounded native-tool handoff, reusing the analysis session when available."""
    return run_stage(
        scratch_dir,
        name=name,
        prompt=prompt,
        session_id=session_id,
        # The analysis phase may have left a stale completion artifact.  The
        # training watcher is the only completion condition for this handoff.
        stop_path=None,
        args=args,
        timeout_s=max(0.1, float(timeout_s)),
        host_fixture=host_fixture,
        stop_on_training_pass=True,
        variant=str(getattr(args, "opencode_variant", "xhigh") or "xhigh"),
        # The normal solver stage uses the unchanged-stub watchdog to hand
        # stalled analysis to this stage.  Delivery itself is that handoff:
        # inheriting the same cap would terminate the continuation before it
        # can write solver.py, defeating the reserved code budget.
        max_unmodified_solver_steps_override=0,
    )


def install_initial_solver(scratch_dir, task_id, source_file):
    """Seed only executable source from the preceding inference phase."""
    if source_file is None:
        return None
    sources = json.loads(Path(source_file).read_text())
    source = sources.get(task_id)
    if source is None:
        return None
    if not isinstance(source, str) or not _extract_delivery_python(source):
        raise ValueError('Initial solver must define a complete transform function')
    (scratch_dir / 'solver.py').write_text(source)
    return {'sha256': hashlib.sha256(source.encode()).hexdigest(), 'characters': len(source)}


def prepare_task_snapshot_sink(task_id, task, scratch_dir, args):
    """Create a task-owned durable producer, with no execution or scoring."""
    queue_root = getattr(args, 'early_source_queue', None)
    if queue_root is None:
        return None
    if not getattr(args, 'prompt_only_test_inputs', False) or not args.opencode_sandbox:
        raise ValueError('Early source capture requires sandboxed prompt-only queries')
    from opencode_early_snapshot_queue import create_task_sink
    challenges = Path(args.challenges).resolve()
    provenance = Path(getattr(args, 'early_source_provenance', None) or challenges).resolve()
    queue_provenance = {
        'producer': 'evaluate_code_only_task',
        'stage_capture': 'all_code_stages',
        **early_source_prompt_identity(args),
    }
    return create_task_sink(
        queue_root=Path(queue_root), scratch_root=scratch_dir,
        task_id=task_id, task=task,
        run_id=getattr(args, 'early_source_run_id', None) or Path(queue_root).resolve().parent.name,
        challenge_path=str(challenges), challenge_sha256=_sha256_file(challenges),
        provenance_path=str(provenance), provenance_sha256=_sha256_file(provenance),
        provenance=queue_provenance,
    )


def available_no_write_rescue_seconds(
    args: argparse.Namespace, task_deadline: float | None, *, now: float | None = None,
) -> float:
    """Honor the configured rescue ceiling within the actual remaining task time.

    The scheduler reserves time so a long primary stage cannot starve rescue.
    That reservation is not a separate cap when the primary returns early.
    Without an enclosing task deadline, retain the scheduler's static bound.
    """
    reserved = max(0.0, float(getattr(args, "no_write_rescue_timeout", 0) or 0))
    if task_deadline is None:
        return reserved
    configured = max(0.0, float(getattr(args, "configured_no_write_rescue_timeout", reserved) or 0))
    remaining = max(0.0, task_deadline - (time.time() if now is None else now) - 10.0)
    return min(configured, remaining)


def validated_code_only_task_budget(args: argparse.Namespace) -> float | None:
    """Validate the configured allowance while preserving a shorter queue tail."""
    raw = getattr(args, "task_budget_seconds", None)
    if raw is None:
        return None
    budget = float(raw)
    configured = float(getattr(args, "configured_task_budget_seconds", budget))
    if not math.isfinite(configured) or configured < 60:
        raise ValueError("task_budget_seconds must be finite and at least 60 seconds")
    if not math.isfinite(budget) or budget <= 0 or budget > configured:
        raise ValueError("effective task budget must be positive and within its configured allowance")
    if budget < 60:
        remaining = float(getattr(args, "scheduler_remaining_seconds_at_dispatch", float("inf")))
        if (not getattr(args, "scheduler_deadline_clamped", False)
                or not math.isfinite(remaining) or budget > remaining):
            raise ValueError("a sub-minute task budget requires a bounded scheduler receipt")
    return budget


def rescue_captures_first_candidate(args: argparse.Namespace) -> bool:
    """Keep artifact/repair control independent of the generation thinking mode.

    An omitted option retains legacy callers' behavior. New frozen policies
    must set this explicitly, including when rescue thinking is enabled.
    """
    explicit = getattr(args, "rescue_capture_first_candidate", None)
    return (bool(getattr(args, "no_write_rescue_disable_thinking", False))
            if explicit is None else bool(explicit))


def evaluate_code_only_task(
    task_id: str,
    task: dict[str, Any],
    query_specs: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    """Infer one executable transform and apply it to every test input in a task."""
    if bool(getattr(args, 'second_answer_phase', False)):
        import arc_second_answer
        return arc_second_answer.evaluate(task_id, task, query_specs, args=args,
                                           protocol=sys.modules[__name__])
    started = time.time()
    task_budget_seconds = validated_code_only_task_budget(args)
    task_deadline: float | None = None
    if task_budget_seconds is not None:
        task_deadline = started + task_budget_seconds
        # The legacy --no-task-timeout setting means that each individual stage
        # is unbounded.  A task budget is a stricter enclosing deadline: expose
        # it to the RLM helper and use it for the primary stage as well.
        args = copy.copy(args)
        args.no_task_timeout = False
        args.stage_timeout = min(float(args.stage_timeout), task_budget_seconds)

    def remaining_task_seconds(requested: float, *, host_tail: float = 10.0) -> float:
        requested = float(requested)
        if task_deadline is None:
            return requested
        remaining = max(0.0, task_deadline - time.time() - host_tail)
        return min(requested, remaining)
    # Validate the opt-in before any model request or workspace mutation.  The
    # CLI performs the same gate, but this function is also used directly by
    # the checkpointed fallback worker.
    native_compaction_continue_identity(args)
    helper_settings = rlm_helper_identity(args)
    terminal_artifact_recovery_settings = _terminal_artifact_recovery_settings(args)
    pseudocode_entry = None
    if getattr(args, 'pseudocode_handoff', None) is not None:
        entries = getattr(args, '_pseudocode_entries', {})
        expected_task = getattr(args, '_pseudocode_task_sha256', {}).get(task_id)
        actual_task = hashlib.sha256(json.dumps(task, sort_keys=True,
            separators=(',', ':')).encode()).hexdigest()
        if task_id not in entries or expected_task != actual_task:
            raise ValueError('Coder task differs from the validated pseudocode handoff')
        pseudocode_entry = entries[task_id]
    test_count = len(task.get("test", []))
    scratch_dir = args.scratch_root / f"scratch_{task_id}"
    if scratch_dir.exists():
        shutil.rmtree(scratch_dir)
    prompt_only_test_inputs = bool(getattr(args, "prompt_only_test_inputs", False))
    rlm_inline_training_prompt = bool(getattr(args, "rlm_inline_training_prompt", False))
    rlm_inline_training_boards_only = bool(getattr(args, "rlm_inline_training_boards_only", False))
    if rlm_inline_training_boards_only and (
        not getattr(args, "rlm_training_context", False) or not prompt_only_test_inputs
        or rlm_inline_training_prompt
    ):
        raise ValueError('Board-only presentation requires RLM prompt-only queries and excludes the instruction-changing inline flag')
    host_test_inputs = [pair.get("input") for pair in task.get("test", [])] if prompt_only_test_inputs else None
    harness.seed_task_code_workspace(
        task,
        scratch_dir,
        base_url=args.base_url,
        model_id=args.model_id,
        include_test_inputs=not prompt_only_test_inputs,
        board_encoding=getattr(args, "board_encoding", "digits"),
    )
    detailed_training_feedback = bool(getattr(args, "detailed_training_feedback", False))
    tests_source = DETAILED_TRAIN_ONLY_TESTS if detailed_training_feedback else TRAIN_ONLY_TESTS
    (scratch_dir / "tests.py").write_text(tests_source.replace("__ARC_ROOT__", str(ROOT)))
    initial_solver = install_initial_solver(scratch_dir, task_id, getattr(args, 'initial_solver_sources', None))
    workspace_preflight = audit_seeded_workspace(
        task,
        scratch_dir,
        prompt_only_test_inputs=prompt_only_test_inputs,
    )
    source_sink = prepare_task_snapshot_sink(task_id, task, scratch_dir, args)
    if source_sink is not None:
        # The outer runner shares one Namespace across concurrent tasks. Keep
        # this callback local while also carrying it through rescue stages.
        args = copy.copy(args)
        args._source_snapshot_sink = source_sink
        workspace_preflight['early_source_capture'] = {
            'enabled': True, 'scope': 'all_code_stages',
            'queue_root': str(Path(args.early_source_queue).resolve()),
            'execution_performed_by_capture': False,
        }
    stages: list[dict[str, Any]] = []
    workspace_preflight['initial_solver'] = initial_solver
    if pseudocode_entry is not None:
        workspace_preflight['pseudocode_handoff'] = {
            'handoff_sha256': args.pseudocode_handoff_sha256,
            'pseudocode_sha256': pseudocode_entry['pseudocode_sha256'],
            'task_sha256': expected_task,
            'payload': 'per-task pseudocode text',
        }
    set_workspace_phase(
        scratch_dir,
        bash_allowed=True,
        edit_allowed=True,
        read_allowed=True,
        context_size=args.context_size,
        output_limit=args.output_limit,
        model_id=args.model_id,
    )
    if bool(getattr(args, "prune_unused_opencode_tools", False)):
        workspace_preflight["pruned_unused_opencode_tools"] = (
            efficiency.prune_observed_unused_tools(scratch_dir)
        )
    atomic_commit_tool = bool(getattr(args, "atomic_commit_tool", False))
    if atomic_commit_tool:
        if not prompt_only_test_inputs:
            raise RuntimeError("atomic commit requires prompt-only test inputs")
        if not bool(args.opencode_sandbox) or getattr(args, "sandbox_network_mode", "isolated") != "isolated":
            raise RuntimeError("atomic commit requires the isolated bubblewrap sandbox")
        harness.seed_atomic_commit_tool(
            scratch_dir,
            runtime_node_modules=getattr(args, "atomic_tool_runtime_node_modules", None),
        )
    rlm_enabled = bool(getattr(args, 'rlm_training_context', False))
    landlock_bridge = bool(getattr(args, 'landlock_rlm_bridge', False))
    sandbox_mode = getattr(args, 'sandbox_network_mode', 'isolated')
    if landlock_bridge and (not rlm_enabled or not args.opencode_sandbox
                            or sandbox_mode != 'landlock'):
        raise ValueError('Landlock RLM bridge requires RLM training context and Landlock sandbox')
    rlm_vision = bool(getattr(args, 'rlm_vision', False))
    rlm_state_ledger = bool(getattr(args, 'rlm_state_ledger', False))
    native_repl_tool = bool(getattr(args, 'rlm_native_repl_tool', False))
    native_repl_prompt = getattr(args, 'rlm_native_repl_prompt', 'append')
    if native_repl_prompt not in ('append', 'direct'):
        raise ValueError('Unknown native REPL prompt mode')
    if native_repl_prompt == 'direct' and not native_repl_tool:
        raise ValueError('Direct REPL prompt requires the native REPL tool')
    if native_repl_tool and not rlm_enabled:
        raise ValueError('Native REPL tool requires --rlm-training-context')
    if rlm_state_ledger and not rlm_enabled:
        raise ValueError('REPL state ledger requires --rlm-training-context')
    compaction_policy = getattr(args, 'rlm_compaction_policy', 'default')
    if compaction_policy not in ('default', 'qwen27_nonthinking', 'qwen27_nonthinking_matched'):
        raise ValueError('Unknown RLM compaction policy')
    if compaction_policy != 'default' and not rlm_enabled:
        raise ValueError('Experimental compaction policy requires RLM training context')
    if rlm_vision and not rlm_enabled:
        raise ValueError('RLM vision requires --rlm-training-context')
    if rlm_enabled:
        if (not prompt_only_test_inputs or not args.opencode_sandbox
                or not (sandbox_mode == 'isolated' or (sandbox_mode == 'landlock' and landlock_bridge))):
            raise ValueError('RLM training context requires isolated sandbox and prompt-only queries, or an explicit Landlock RLM bridge with prompt-only queries')
        from arc_rlm_support import CONFIG_NAME, RLM_PROMPT, external_context_readme
        if getattr(args, 'no_task_timeout', False):
            RLM_PROMPT = RLM_PROMPT.replace(', within your existing task deadline', '')
        if rlm_state_ledger:
            from arc_rlm_support import RLM_STATE_PROMPT
            RLM_PROMPT += '\n\n' + RLM_STATE_PROMPT
        if native_repl_prompt == 'direct':
            from arc_opencode_repl_tool import direct_native_repl_prompt
            RLM_PROMPT = direct_native_repl_prompt(RLM_PROMPT)
        budget_notice = rlm_runtime_budget_notice(args)
        if budget_notice:
            RLM_PROMPT += '\n\n' + budget_notice
        for filename in ('arc_training_repl.py', 'arc_rlm_support.py'):
            source = Path(__file__).with_name(filename).read_text()
            (scratch_dir / filename).write_text(source)
            workspace_preflight[filename + '_sha256'] = hashlib.sha256(source.encode()).hexdigest()
        rlm_config = {
            'base_url': args.base_url, 'model_id': args.model_id,
            'deadline_unix': (None if getattr(args, 'no_task_timeout', False)
                              else started + float(args.stage_timeout) - 10),
            'seed': int(os.environ.get('ARC_OPENCODE_SAMPLING_SEED', '20260909')),
            'helper_thinking_budget': getattr(args, 'rlm_helper_thinking_budget', None),
            'helper_reasoning_effort': getattr(args, 'rlm_helper_reasoning_effort', None),
            'helper_max_tokens': rlm_helper_max_tokens(args),
            'helper_wall_seconds': rlm_helper_wall_seconds(args),
            'repl_state_ledger': rlm_state_ledger,
            **({'native_repl_tool': True} if native_repl_tool else {}),
        }
        # Keep the upstream helper identity in the protected fixture.  The
        # sandbox still sees only base_url; LocalModelRelay rewrites helper
        # requests to this host-owned endpoint.
        if helper_settings:
            rlm_config.update({
                'helper_base_url': helper_settings['rlm_helper_base_url'],
                'helper_model_id': helper_settings['rlm_helper_model_id'],
            })
        (scratch_dir / CONFIG_NAME).write_text(json.dumps(rlm_config))
        (scratch_dir / 'README.md').write_text('# ARC task workspace\n\n' + RLM_PROMPT + '\n')
        workspace_preflight['training_context_externalized'] = True
        workspace_preflight['rlm_state_ledger'] = rlm_state_ledger
        if native_repl_tool:
            from arc_opencode_repl_tool import seed_native_repl_tool, TOOL_INSTRUCTION
            workspace_preflight['native_repl_tool'] = seed_native_repl_tool(scratch_dir)
            RLM_PROMPT += '\n\n' + TOOL_INSTRUCTION
            (scratch_dir / 'README.md').write_text('# ARC task workspace\n\n' + RLM_PROMPT + '\n')
        if landlock_bridge:
            # Native OpenCode inserts this field into a config that lacks it.
            # Seed it before freezing the protected fixture so the bridge can
            # continue rejecting every in-flight configuration mutation.
            native_config_path = scratch_dir / 'opencode.json'
            native_config = json.loads(native_config_path.read_text())
            native_config.setdefault('$schema', 'https://opencode.ai/config.json')
            native_config_path.write_text(json.dumps(native_config, indent=2) + '\n')
            workspace_preflight['landlock_rlm_bridge'] = True
        workspace_preflight['rlm_max_depth'] = 1
        workspace_preflight['rlm_max_calls'] = 2
        workspace_preflight['rlm_helper_thinking_budget'] = getattr(args, 'rlm_helper_thinking_budget', None)
        workspace_preflight['rlm_helper_reasoning_effort'] = getattr(args, 'rlm_helper_reasoning_effort', None)
        workspace_preflight['rlm_helper_max_tokens'] = rlm_helper_max_tokens(args)
        workspace_preflight['rlm_helper_wall_seconds'] = rlm_helper_wall_seconds(args)
        workspace_preflight.update(helper_settings)
        if compaction_policy != 'default':
            from qwen38_compaction_routing import apply_compaction_policy, apply_compaction_thinking_only_policy
            config_path = scratch_dir / 'opencode.json'
            apply_policy = (apply_compaction_thinking_only_policy
                            if compaction_policy == 'qwen27_nonthinking_matched' else apply_compaction_policy)
            policy_config = apply_policy(
                json.loads(config_path.read_text()),
                provider_id="llama.cpp",
                served_model_id=getattr(args, "model_id", "policy"),
            )
            config_path.write_text(json.dumps(policy_config, indent=2) + '\n')
            workspace_preflight['compaction_policy'] = {
                'name': compaction_policy, 'solver_context': args.context_size,
                'solver_output_limit': args.output_limit,
                'compaction_agent': policy_config['agent']['compaction'],
            }
    native_compaction_receipt = stage_native_compaction_continue_plugin(scratch_dir, args)
    if native_compaction_receipt:
        workspace_preflight['native_compaction_continue'] = native_compaction_receipt
    host_fixture = create_agent_stage_host_fixture(scratch_dir, args)
    if rlm_vision:
        from arc_rlm_visual_context import prepare_visual_context
        host_fixture['root_board_images'] = prepare_visual_context(
            task, Path(host_fixture['host_fixture_dir']),
            cell_size=int(getattr(args, 'rlm_vision_cell_size', 32)),
        )
        workspace_preflight['root_board_images'] = host_fixture['root_board_images']
    solver_done_path = scratch_dir / "solver_done.json"
    solver_done_path.unlink(missing_ok=True)
    code_only_phase2_prompt = bool(getattr(args, "code_only_phase2_prompt", False))
    solver_prompt_used = solver_prompt(
        SOLVER_PROMPT if code_only_phase2_prompt else CODE_ONLY_PROMPT,
        args,
    )
    if getattr(args, 'allow_training_analysis', False) or getattr(args, 'training_repl', False) or rlm_enabled:
        solver_prompt_used = solver_prompt_used.replace(
            'Run only `python3 tests.py`;',
            'You may use Python to inspect the training examples and test transformation hypotheses. '
            'Keep tests.py unchanged. Verify solver.py with `python3 tests.py`;')
    if rlm_enabled:
        solver_prompt_used += '\n\n' + RLM_PROMPT
        if rlm_inline_training_prompt:
            solver_prompt_used += (
                '\n\nThe complete compact training pairs are included below. Use them directly; '
                'do not spend an initial turn listing the workspace or re-reading arc_data.json. '
                'The training REPL remains available for targeted calculations and verification.'
            )
        if rlm_vision:
            from arc_rlm_visual_context import IMAGE_PROMPT
            solver_prompt_used += '\n\n' + IMAGE_PROMPT
    elif getattr(args, 'training_repl', False):
        if not prompt_only_test_inputs or not args.opencode_sandbox:
            raise ValueError('Training REPL requires sandboxed prompt-only query execution')
        repl_source = Path(__file__).with_name('arc_training_repl.py').read_text()
        (scratch_dir / 'arc_training_repl.py').write_text(repl_source)
        workspace_preflight['training_repl_sha256'] = hashlib.sha256(repl_source.encode()).hexdigest()
        solver_prompt_used += ('\n\nA persistent Python REPL is available for training-data inspection. '
            'The variable train is a list of dictionaries; each pair has keys input and output containing integer grids. '
            'Use pair["input"] and pair["output"] to access them. Variables and imports persist between calls. '
            'Run cells with a shell heredoc: python3 arc_training_repl.py <<\'PY\'\n'
            'for i, pair in enumerate(train):\n    print(i, len(pair["input"]), len(pair["input"][0]), len(pair["output"]), len(pair["output"][0]))\nPY\n'
            'You may import numpy or scipy and retain intermediate arrays. In an RLM workspace, every REPL cell '
            'uses the configured helper-cell allowance (100 seconds with the default 90-second helper wall setting; '
            'a finite setting scales it). A null helper wall with no task deadline has no fixed cell alarm, while '
            'the helper transport retains its 1800-second per-connect/read safety ceiling. Non-RLM workspaces retain '
            'the historical 10-second cell limit. Each cell returns at most 24000 characters. Keep query inputs out of REPL cells. '
            'Save the final general transform(grid) to solver.py and verify it with the unchanged tests.py.')
    if initial_solver:
        solver_prompt_used += ('\n\nsolver.py already contains a fallible candidate from the preceding reasoning phase. '
                              'Inspect it and run the training verifier before revising it. '
                              'Use the training feedback to improve or replace its general transformation rule.')
    if pseudocode_entry is not None:
        solver_prompt_used += ('\n\nImplement the proposed transformation below as transform(grid). '
            'Check it against the supplied training pairs, correcting the rule when needed.\n\n'
            'PSEUDOCODE FROM THE PRECEDING MODEL:\n' + pseudocode_entry['pseudocode'])
    if prompt_only_test_inputs:
        host_application = (
            "solver; the host may independently apply saved candidates. "
            "Host test execution results are not returned to you.\n\n"
            if source_sink is not None or getattr(args, 'passive_candidate_prompt', False) else
            "solver; the host will apply it after this agent stops.\n\n"
        )
        solver_prompt_used += (
            "\n\nSTRICT NO-TEST-EXECUTION MODE: the following test inputs are "
            "visible in this model message only. Do not copy them into workspace "
            "files or execute transform on them. Infer and training-verify one shared "
            + host_application
            + harness.build_task_user_prompt(
                ({'train': [], 'test': task.get('test', [])}
                 if rlm_enabled and not (rlm_inline_training_prompt or rlm_inline_training_boards_only) else task),
                board_encoding=getattr(args, "board_encoding", "digits")
            )
        )
    if getattr(args, '_second_answer_prompt_addendum', None):
        solver_prompt_used += args._second_answer_prompt_addendum
    if atomic_commit_tool:
        solver_prompt_used += "\n\n" + ATOMIC_COMMIT_PROMPT_ADDENDUM
    delivery_reserve, solver_timeout = _code_delivery_budget(
        float(args.stage_timeout),
        float(getattr(args, "code_delivery_reserve_seconds", 0) or 0),
    )
    solver_stage = run_stage(
        scratch_dir,
        name="solver",
        prompt=solver_prompt_used,
        session_id=None,
        stop_path=solver_done_path,
        args=args,
        host_fixture=host_fixture,
        timeout_s=solver_timeout,
        stop_on_training_pass=bool(getattr(args, "stop_on_training_pass", False)),
    )
    stages.append(solver_stage)
    delivery_receipt = {
        "enabled": bool(delivery_reserve),
        "attempted": False,
        "reserved_seconds": None if delivery_reserve == float("inf") else delivery_reserve,
        "analysis_seconds": None if solver_timeout == float("inf") else solver_timeout,
        "no_task_timeout": bool(getattr(args, "no_task_timeout", False)),
        "source_written": False,
        "training_verified": False,
        "session_reused": False,
        "repair_attempted": False,
    }
    delivery_stage: dict[str, Any] | None = None
    delivery_deadline: float | None = None
    if delivery_reserve and harness.solver_source_is_stub(harness.load_solver_source(scratch_dir)):
        delivery_deadline = started + float(args.stage_timeout) - 10.0
        remaining = _delivery_remaining_seconds(started, float(args.stage_timeout))
        if remaining > 0:
            delivery_receipt["attempted"] = True
            delivery_session_id = solver_stage.get("session_id")
            delivery_receipt["session_reused"] = bool(delivery_session_id)
            delivery_stage = _run_reserved_delivery_stage(
                scratch_dir,
                prompt=_reserved_delivery_prompt(),
                session_id=delivery_session_id,
                args=args,
                timeout_s=min(delivery_reserve, remaining),
                host_fixture=host_fixture,
            )
            stages.append(delivery_stage)
            delivered_source = harness.load_solver_source(scratch_dir)
            delivery_receipt["source_written"] = _is_nonstub_solver_source(delivered_source)
            delivery_receipt["stage_seconds"] = delivery_stage.get("seconds")
            delivery_receipt["delivery_session_id"] = delivery_stage.get("session_id")
        else:
            delivery_receipt["skip_reason"] = "deadline_exhausted"
    elif delivery_reserve:
        delivery_receipt["skip_reason"] = "solver_already_written"
    no_write_rescue_timeout = available_no_write_rescue_seconds(args, task_deadline)
    no_write_rescue_ran = False
    no_write_rescue_stage: dict[str, Any] | None = None
    no_write_rescue_source_sha256: str | None = None
    no_write_rescue_session_reused = False
    if no_write_rescue_timeout > 0 and harness.solver_source_is_stub(harness.load_solver_source(scratch_dir)):
        no_write_rescue_ran = True
        solver_done_path.unlink(missing_ok=True)
        with stage_no_write_rescue_thinking_override(
            scratch_dir,
            bool(getattr(args, "no_write_rescue_disable_thinking", False)),
        ) as no_write_rescue_thinking_receipt:
            no_write_rescue_stage = run_stage(
                scratch_dir,
                name="no_write_rescue",
                prompt=(NO_WRITE_RESCUE_PROMPT + ("\n\n" + ATOMIC_COMMIT_PROMPT_ADDENDUM if atomic_commit_tool else "")),
                session_id=solver_stage.get("session_id"),
                stop_path=solver_done_path,
                args=args,
                timeout_s=no_write_rescue_timeout,
                host_fixture=host_fixture,
                stop_on_training_pass=bool(getattr(args, "stop_on_training_pass", False)),
                variant=str(getattr(args, "no_write_rescue_variant", "xhigh") or "xhigh"),
                max_agent_steps_override=int(getattr(args, "no_write_rescue_max_steps", 8) or 0),
                max_unmodified_solver_steps_override=0,
                stop_after_first_nonstub=rescue_captures_first_candidate(args),
            )
        no_write_rescue_stage["thinking_override"] = no_write_rescue_thinking_receipt
        stages.append(no_write_rescue_stage)
        first_candidate = no_write_rescue_stage['model_result'].get('first_candidate_stop', {})
        repair_timeout = remaining_task_seconds(float("inf"))
        if (first_candidate.get('captured') and not first_candidate.get('training_passed')
                and repair_timeout > 0):
            repair_session = no_write_rescue_stage.get('session_id')
            if not repair_session:
                raise RuntimeError('first-candidate repair requires the original session')
            solver_done_path.unlink(missing_ok=True)
            repair_config_sha = _file_sha256_if_exists(scratch_dir / 'opencode.json')
            thinking_repair = run_stage(
                scratch_dir, name='first_candidate_thinking_repair',
                prompt='Your candidate is saved in solver.py. The host training-only verifier did not pass. Run the unchanged tests.py, inspect the training feedback, and repair or replace the transformation. Continue until the general solver passes the training examples.',
                session_id=repair_session, stop_path=solver_done_path, args=args,
                timeout_s=repair_timeout, host_fixture=host_fixture,
                stop_on_training_pass=True, variant='xhigh',
                max_agent_steps_override=0, max_unmodified_solver_steps_override=0,
            )
            thinking_repair['pre_repair_config_sha256'] = repair_config_sha
            thinking_repair['thinking_override_restoration'] = dict(no_write_rescue_thinking_receipt)
            thinking_repair['candidate_source_sha256'] = first_candidate['source_sha256']
            stages.append(thinking_repair)
        rescued_source = harness.load_solver_source(scratch_dir)
        no_write_rescue_source_sha256 = hashlib.sha256(rescued_source.encode()).hexdigest()
        solver_session_id = solver_stage.get("session_id")
        no_write_rescue_session_reused = bool(
            solver_session_id and no_write_rescue_stage.get("session_id") == solver_session_id
        )
    terminal_artifact_recovery_ran = False
    terminal_artifact_recovery_stage: dict[str, Any] | None = None
    terminal_artifact_recovery_source_sha256: str | None = None
    terminal_artifact_recovery_session_reused = False
    terminal_artifact_recovery_training_ok_immediate = False
    terminal_artifact_recovery_skip_reason = "disabled"
    if terminal_artifact_recovery_settings:
        current_source = harness.load_solver_source(scratch_dir)
        if not harness.solver_source_is_stub(current_source):
            terminal_artifact_recovery_skip_reason = "solver_already_nonstub"
        else:
            normal_end, normal_reason = _normal_solver_stage_termination(solver_stage)
            if not normal_end:
                terminal_artifact_recovery_skip_reason = normal_reason
            elif remaining_task_seconds(float("inf")) <= 0:
                terminal_artifact_recovery_skip_reason = "task_budget_exhausted"
            else:
                terminal_artifact_recovery_ran = True
                terminal_artifact_recovery_skip_reason = None
                solver_done_path.unlink(missing_ok=True)
                terminal_artifact_recovery_stage = run_stage(
                    scratch_dir,
                    name="terminal_artifact_recovery",
                    prompt=(TERMINAL_ARTIFACT_RECOVERY_PROMPT
                            + ("\n\n" + ATOMIC_COMMIT_PROMPT_ADDENDUM if atomic_commit_tool else "")),
                    session_id=solver_stage.get("session_id"),
                    stop_path=solver_done_path,
                    args=args,
                    timeout_s=remaining_task_seconds(float("inf")),
                    host_fixture=host_fixture,
                    stop_on_training_pass=True,
                    variant=str(getattr(args, "opencode_variant", "xhigh") or "xhigh"),
                    max_agent_steps_override=0,
                    max_unmodified_solver_steps_override=0,
                )
                stages.append(terminal_artifact_recovery_stage)
                recovered_source = harness.load_solver_source(scratch_dir)
                if isinstance(recovered_source, str):
                    terminal_artifact_recovery_source_sha256 = hashlib.sha256(
                        recovered_source.encode()
                    ).hexdigest()
                terminal_artifact_recovery_session_reused = bool(
                    solver_stage.get("session_id")
                    and terminal_artifact_recovery_stage.get("session_id") == solver_stage.get("session_id")
                )
    code_initial = execute_task_solver(
        scratch_dir,
        bwrap_bin=args.bwrap_bin,
        sandbox=bool(args.opencode_sandbox),
        sandbox_network_mode=getattr(args, "sandbox_network_mode", "isolated"),
        proot_bin=getattr(args, "proot_bin", "/usr/bin/proot"),
        proot_lib_dir=getattr(args, "proot_lib_dir", None),
        sandbox_python_bin=getattr(args, "sandbox_python_bin", None),
        sandbox_python_prefix=getattr(args, "sandbox_python_prefix", None),
        host_fixture=host_fixture,
        test_inputs=host_test_inputs,
        deadline_unix=getattr(args, "stop_at_unix", None),
    )
    # A failed first handoff gets at most one more native-tool continuation,
    # using only the unused portion of the original delivery reserve.  The
    # verifier above fails before query execution when training does not pass.
    if delivery_stage is not None:
        delivery_receipt["training_verified"] = bool(
            code_initial.get("training_ok") and _is_nonstub_solver_source(harness.load_solver_source(scratch_dir))
        )
        repair_remaining = (
            _delivery_remaining_seconds(started, float(args.stage_timeout))
            if delivery_deadline is not None
            else 0.0
        )
        if not delivery_receipt["training_verified"] and repair_remaining > 1.0:
            delivery_receipt["repair_attempted"] = True
            repair_session_id = delivery_stage.get("session_id") or solver_stage.get("session_id")
            repair_stage = _run_reserved_delivery_stage(
                scratch_dir,
                name="reserved_code_delivery_repair",
                prompt=_reserved_delivery_prompt(code_initial.get("error") or "training verification failed"),
                session_id=repair_session_id,
                args=args,
                timeout_s=min(delivery_reserve, repair_remaining),
                host_fixture=host_fixture,
            )
            stages.append(repair_stage)
            code_initial = execute_task_solver(
                scratch_dir,
                bwrap_bin=args.bwrap_bin,
                sandbox=bool(args.opencode_sandbox),
                sandbox_network_mode=getattr(args, "sandbox_network_mode", "isolated"),
                proot_bin=getattr(args, "proot_bin", "/usr/bin/proot"),
                proot_lib_dir=getattr(args, "proot_lib_dir", None),
                sandbox_python_bin=getattr(args, "sandbox_python_bin", None),
                sandbox_python_prefix=getattr(args, "sandbox_python_prefix", None),
                host_fixture=host_fixture,
                test_inputs=host_test_inputs,
                deadline_unix=getattr(args, "stop_at_unix", None),
            )
            delivery_receipt["repair_stage_seconds"] = repair_stage.get("seconds")
            delivery_receipt["repair_session_id"] = repair_stage.get("session_id")
            delivery_receipt["source_written"] = _is_nonstub_solver_source(
                harness.load_solver_source(scratch_dir)
            )
            delivery_receipt["training_verified"] = bool(
                code_initial.get("training_ok") and delivery_receipt["source_written"]
            )
    solver_source_initial = harness.load_solver_source(scratch_dir)
    terminal_artifact_recovery_training_ok_immediate = bool(
        terminal_artifact_recovery_ran
        and code_initial.get("training_ok")
        and _is_nonstub_solver_source(solver_source_initial)
        and terminal_artifact_recovery_source_sha256
        == hashlib.sha256(solver_source_initial.encode()).hexdigest()
    )
    no_write_rescue_training_ok_immediate = bool(
        no_write_rescue_ran
        and code_initial.get("training_ok")
        and not harness.solver_source_is_stub(solver_source_initial)
        and no_write_rescue_source_sha256 == hashlib.sha256(solver_source_initial.encode()).hexdigest()
    )
    runtime_recovery_ran = False
    runtime_recovery_snapshot_restored = False
    code_final = code_initial
    if not bool(getattr(args, "disable_runtime_recovery", False)) and not complete_valid_code_result(code_initial, test_count):
        runtime_recovery_ran = True
        solver_done_path.unlink(missing_ok=True)
        recovery_stage = run_stage(
            scratch_dir,
            name="runtime_recovery",
            prompt=(
                recovery_prompt(
                    code_initial.get("error") or "missing or invalid executable output",
                    args,
                )
                + ("\n\n" + ATOMIC_COMMIT_PROMPT_ADDENDUM if atomic_commit_tool else "")
            ),
            session_id=None,
            stop_path=solver_done_path,
            args=args,
            timeout_s=getattr(args, "recovery_timeout", 600),
            host_fixture=host_fixture,
            stop_on_training_pass=bool(getattr(args, "stop_on_training_pass", False)),
        )
        stages.append(recovery_stage)
        recovered_code = execute_task_solver(
            scratch_dir,
            bwrap_bin=args.bwrap_bin,
            sandbox=bool(args.opencode_sandbox),
            sandbox_network_mode=getattr(args, "sandbox_network_mode", "isolated"),
            proot_bin=getattr(args, "proot_bin", "/usr/bin/proot"),
            proot_lib_dir=getattr(args, "proot_lib_dir", None),
            sandbox_python_bin=getattr(args, "sandbox_python_bin", None),
            sandbox_python_prefix=getattr(args, "sandbox_python_prefix", None),
            host_fixture=host_fixture,
            test_inputs=host_test_inputs,
            deadline_unix=getattr(args, "stop_at_unix", None),
        )
        if repair_preserves_known_candidates(code_initial, recovered_code, test_count):
            code_final = recovered_code
        else:
            (scratch_dir / "solver.py").write_text(solver_source_initial)
            code_final = code_initial
            runtime_recovery_snapshot_restored = True
    solver_source_final = harness.load_solver_source(scratch_dir)
    source_written = _is_nonstub_solver_source(solver_source_final)
    training_verified = bool(code_final.get("training_ok") and source_written)
    if delivery_stage is not None:
        delivery_receipt["final_source_written"] = source_written
        delivery_receipt["final_training_verified"] = training_verified
    fixture_executions = [("initial", code_initial)]
    if runtime_recovery_ran:
        fixture_executions.append(("runtime_recovery", code_final))
    fixture_checks, fixture_mutations = summarize_fixture_execution_checks(fixture_executions)
    attempt_1, attempt_2, source_1, source_2, finalization = _finalize_submission_attempts(
        task=task,
        code_candidates=code_final.get("candidates"),
        precommits=None,
        code_error=code_final.get("error") or code_initial.get("error"),
        args=args,
        stages=stages,
        require_two_candidates=bool(getattr(args, "post_code_second_candidate", False)),
    )
    audit = audit_precommit_protocol(
        stages,
        allowed_workspace=scratch_dir,
        filesystem_sandboxed=bool(args.opencode_sandbox),
        network_isolated=(
            bool(args.opencode_sandbox) and getattr(args, "sandbox_network_mode", "isolated") == "isolated"
        ),
    )
    audit.update(
        {
            "filesystem_sandboxed": bool(args.opencode_sandbox),
            "sandbox_network_mode": getattr(args, "sandbox_network_mode", "isolated"),
            "task_grouped": True,
            "shared_solver_across_test_inputs": True,
            "task_test_count": test_count,
            "workspace_preflight": workspace_preflight,
            "host_fixture": host_fixture,
            "host_fixture_execution_checks": fixture_checks,
            "protected_fixture_mutations": fixture_mutations,
        }
    )
    if fixture_mutations:
        audit["protocol_clean"] = False
    execution_feedback = host_execution_feedback(
        (
            "initial_solver_execution",
            "Initial solver host execution",
            code_initial,
            True,
        ),
        (
            "runtime_recovery_execution",
            "Runtime-recovery host execution",
            code_final if runtime_recovery_ran else None,
            runtime_recovery_ran,
        ),
        (
            "final_execution",
            "Final host execution",
            code_final,
            True,
        ),
    )
    if rlm_enabled:
        from arc_rlm_support import helper_stages
        stages.extend(helper_stages(scratch_dir))
    common = {
        "code_candidates_initial": code_initial.get("candidates"),
        "runtime_recovery_ran": runtime_recovery_ran,
        "no_write_rescue_ran": no_write_rescue_ran,
        "no_write_rescue_training_ok_immediate": (no_write_rescue_training_ok_immediate),
        "no_write_rescue_source_sha256": no_write_rescue_source_sha256,
        "no_write_rescue_session_reused": no_write_rescue_session_reused,
        "no_write_rescue_thinking_override": no_write_rescue_thinking_receipt if no_write_rescue_ran else {"enabled": False, "scope": "not_run"},
        "terminal_artifact_recovery_ran": terminal_artifact_recovery_ran,
        "terminal_artifact_recovery_training_ok_immediate": (
            terminal_artifact_recovery_training_ok_immediate
        ),
        "terminal_artifact_recovery_source_sha256": terminal_artifact_recovery_source_sha256,
        "terminal_artifact_recovery_session_reused": terminal_artifact_recovery_session_reused,
        "terminal_artifact_recovery_skip_reason": terminal_artifact_recovery_skip_reason,
        "runtime_recovery_snapshot_restored": runtime_recovery_snapshot_restored,
        "host_execution_feedback": execution_feedback,
        "protected_fixture_mutations": fixture_mutations,
        "solver_source_initial": solver_source_initial,
        "solver_source_final": solver_source_final,
        # A seeded stub can exist on disk without any code having been
        # delivered. Keep this independent from training verification.
        "source_written": source_written,
        "training_verified": training_verified,
        "final_candidate_generation": finalization,
        "training_ok_final": bool(code_final.get("training_ok")),
        "error": code_final.get("error"),
        "seconds": round(time.time() - started, 2),
        "backend": "opencode-code-only-task-group",
        "usage": {},
        "content": "\n\n".join(f"## {stage.get('name')}\n{stage.get('content') or ''}" for stage in stages),
        "reasoning": "\n\n".join(stage.get("reasoning") or "" for stage in stages),
        "code_delivery": delivery_receipt,
        "rlm": {'enabled': rlm_enabled, 'max_depth': 1 if rlm_enabled else 0,
                'helper_calls': sum(stage.get('depth') == 1 for stage in stages),
                'helper_usage_incomplete': sum(bool(stage.get('usage_incomplete')) for stage in stages
                                               if stage.get('depth') == 1)},
        "prompt": solver_prompt_used,
        "tool_trace": [
            {**call, "stage": stage.get("name")} for stage in stages for call in (stage.get("tool_trace") or [])
        ],
        "workspace": str(scratch_dir),
        "stages": stages,
        "audit": audit,
        "settings": {
            **early_source_prompt_identity(args),
            "rlm_state_ledger": rlm_state_ledger,
            **({'pseudocode_handoff_sha256': args.pseudocode_handoff_sha256}
               if pseudocode_entry is not None else {}),
            "opencode_variant": getattr(args, "opencode_variant", "xhigh"),
            "precommit_unrestricted_reasoning": bool(getattr(args, "precommit_unrestricted_reasoning", False)),
            "precommit_format_repair": bool(getattr(args, "precommit_format_repair", True)),
            "context_size": args.context_size,
            "output_limit": args.output_limit,
            "stage_timeout": None if getattr(args, "no_task_timeout", False) else args.stage_timeout,
            "max_agent_steps": int(getattr(args, "max_agent_steps", 0)),
            "max_unmodified_solver_steps": int(getattr(args, "max_unmodified_solver_steps", 0)),
            "recovery_timeout": getattr(args, "recovery_timeout", 600),
            "final_candidate_timeout": getattr(args, "final_candidate_timeout", 600),
            "solver_tool_first": bool(getattr(args, "solver_tool_first", False)),
            "structured_synthesis_prompt": bool(getattr(args, "structured_synthesis_prompt", False)),
            "arc2_agent_skill_version": (
                ARC2_AGENT_SKILL_VERSION if bool(getattr(args, "structured_synthesis_prompt", False)) else None
            ),
            "arc2_agent_skill_sha256": (
                ARC2_AGENT_SKILL_SHA256 if bool(getattr(args, "structured_synthesis_prompt", False)) else None
            ),
            "wikiskill_process_addendum_sha256": getattr(args, "wikiskill_process_addendum_sha256", None),
            "detailed_training_feedback": detailed_training_feedback,
            "no_write_rescue_timeout": no_write_rescue_timeout,
            "task_budget_seconds": task_budget_seconds,
            "no_write_rescue_variant": str(getattr(args, "no_write_rescue_variant", "xhigh") or "xhigh"),
            "no_write_rescue_max_steps": int(getattr(args, "no_write_rescue_max_steps", 8) or 0),
            "no_write_rescue_disable_thinking": bool(getattr(args, "no_write_rescue_disable_thinking", False)),
            "rescue_capture_first_candidate": rescue_captures_first_candidate(args),
            **terminal_artifact_recovery_settings,
            **({
                "terminal_artifact_recovery_skip_reason": terminal_artifact_recovery_skip_reason,
            } if terminal_artifact_recovery_settings else {}),
            "raw_tool_recovery_rounds": int(getattr(args, "raw_tool_recovery_rounds", 4)),
            "stop_on_training_pass": bool(getattr(args, "stop_on_training_pass", False)),
            "atomic_commit_tool": atomic_commit_tool,
            "prompt_only_test_inputs": prompt_only_test_inputs,
            "rlm_inline_training_prompt": rlm_inline_training_prompt,
            "rlm_inline_training_boards_only": rlm_inline_training_boards_only,
            "code_only_phase2_prompt": code_only_phase2_prompt,
            "post_code_second_candidate": bool(getattr(args, "post_code_second_candidate", False)),
            "solver_use_precommit_reasoning": bool(getattr(args, "solver_use_precommit_reasoning", False)),
            "reconcile_after_failed_runtime_recovery": bool(
                getattr(args, "reconcile_after_failed_runtime_recovery", False)
            ),
            **({"rlm_helper_wall_seconds": rlm_helper_wall_seconds(args)} if rlm_enabled else {}),
            **({"rlm_helper_max_tokens": rlm_helper_max_tokens(args)} if rlm_enabled else {}),
            **native_bash_timeout_identity(args),
            **autonomous_artifact_identity(args),
            **native_repl_tool_identity(args),
            **helper_settings,
            "model_id": args.model_id,
            "base_url": args.base_url,
            "sandboxed": bool(args.opencode_sandbox),
            "sandbox_network_mode": getattr(args, "sandbox_network_mode", "isolated"),
            "sandbox_python_bin": str(getattr(args, "sandbox_python_bin", "") or "") or None,
            "sandbox_python_prefix": str(getattr(args, "sandbox_python_prefix", "") or "") or None,
            "native_compaction_continue": bool(
                getattr(args, "native_compaction_continue", False)
            ),
            "native_compaction_continue_plugin_sha256": getattr(
                args, "_native_compaction_continue_plugin_sha256", None
            ),
        },
    }
    return _task_query_records(
        task_id=task_id,
        query_specs=query_specs,
        code_candidates=code_final.get("candidates"),
        precommits=None,
        common=common,
        attempt_1_candidates=attempt_1,
        attempt_2_candidates=attempt_2,
        attempt_1_sources=source_1,
        attempt_2_sources=source_2,
    )


def _adaptive_record_map(
    records: Any,
    query_specs: list[dict[str, Any]],
) -> tuple[dict[int, Mapping[str, Any]], list[str]]:
    """Index one task result without silently accepting partial/duplicate rows."""
    expected = {int(spec["test_index"]) for spec in query_specs}
    if not isinstance(records, list):
        return {}, ["records_not_list"]
    by_index: dict[int, Mapping[str, Any]] = {}
    errors: list[str] = []
    for position, record in enumerate(records):
        if not isinstance(record, Mapping):
            errors.append(f"record_{position}_not_mapping")
            continue
        raw_index = record.get("test_index")
        if isinstance(raw_index, bool):
            errors.append(f"record_{position}_invalid_test_index")
            continue
        try:
            test_index = int(raw_index)
        except (TypeError, ValueError):
            errors.append(f"record_{position}_invalid_test_index")
            continue
        if test_index not in expected:
            errors.append(f"record_{position}_unexpected_test_index_{test_index}")
            continue
        if test_index in by_index:
            errors.append(f"duplicate_test_index_{test_index}")
            continue
        by_index[test_index] = record
    missing = sorted(expected.difference(by_index))
    if missing:
        errors.append("missing_test_indices_" + ",".join(map(str, missing)))
    if len(records) != len(expected):
        errors.append(f"record_count_{len(records)}_expected_{len(expected)}")
    return by_index, sorted(set(errors))


def _adaptive_protocol_clean(
    by_index: Mapping[int, Mapping[str, Any]],
    expected_indices: set[int],
    structural_errors: list[str],
) -> bool:
    """Return the narrow clean-group predicate used before any promotion."""
    if structural_errors or set(by_index) != expected_indices:
        return False
    for record in by_index.values():
        audit = record.get("audit")
        if not isinstance(audit, Mapping):
            return False
        if not audit.get("protocol_clean"):
            return False
        if not audit.get("task_grouped"):
            return False
        if not audit.get("shared_solver_across_test_inputs"):
            return False
    return True


def _adaptive_usable_candidate(
    value: Any,
    query_input: Any,
    *,
    other: Any = None,
) -> bool:
    """Accept only a real, non-copy grid distinct from the other attempt."""
    normalized = normalize_grid(value)
    if normalized is None or normalized == [[0]]:
        return False
    query_normalized = normalize_grid(query_input)
    other_normalized = normalize_grid(other)
    return normalized != query_normalized and normalized != other_normalized


def _adaptive_empty_record(task_id: str, test_index: int) -> dict[str, Any]:
    """Create a label-free row when a bounded worker failed before returning."""
    return {
        "task_id": task_id,
        "task_group_id": task_id,
        "test_index": int(test_index),
        "attempt_1": None,
        "attempt_2": None,
        "attempt_1_source": None,
        "attempt_2_source": None,
        "code_candidate_final": None,
        "precommit_answer": None,
        "stages": [],
        "tool_trace": [],
        "seconds": 0.0,
        "training_ok_final": False,
        "error": None,
        "backend": "opencode-adaptive-two-pass-task-group",
        "audit": {
            "protocol_clean": False,
            "task_grouped": True,
            "shared_solver_across_test_inputs": True,
        },
    }


def _adaptive_task_args(
    args: argparse.Namespace,
    *,
    scratch_root: Path,
    variant: str,
    stage_timeout: float,
    max_agent_steps: int,
    reasoning_budget: int,
    code_only: bool,
) -> argparse.Namespace:
    """Clone runner settings for one bounded pass without mutating the caller."""
    worker_args = copy.copy(args)
    worker_args.scratch_root = scratch_root
    worker_args.opencode_variant = str(variant)
    worker_args.precommit_reasoning_effort = str(variant)
    worker_args.direct_reasoning_effort = str(variant)
    worker_args.final_candidate_reasoning_effort = str(variant)
    worker_args.stage_timeout = max(1.0, float(stage_timeout))
    worker_args.max_agent_steps = max(0, int(max_agent_steps))
    worker_args.precommit_reasoning_budget = max(0, int(reasoning_budget))
    worker_args.solver_tool_first = True
    # The first pass is deliberately bounded and must not silently invoke an
    # unrelated high-effort rescue/reconcile path.  The second pass is
    # executable-code only, so these fields are harmless there as well.
    worker_args.no_write_rescue_timeout = 0.0
    worker_args.reconcile_valid_code_discrepancy = False
    worker_args.reconcile_after_failed_runtime_recovery = False
    worker_args.precommit_unrestricted_reasoning = False
    worker_args.precommit_format_repair = False
    worker_args.code_only_phase2_prompt = bool(code_only)
    if code_only:
        worker_args.final_candidate_reasoning_effort = str(variant)
    for name in ("precommit_timeout", "recovery_timeout", "final_candidate_timeout"):
        current = float(getattr(args, name, worker_args.stage_timeout))
        setattr(worker_args, name, max(1.0, min(current, worker_args.stage_timeout)))
    if code_only:
        # Code-only fallback should spend its budget on the shared executable
        # solver rather than a direct candidate request after a missing output.
        worker_args.final_candidate_reasoning_budget = 0
    return worker_args


def _adaptive_second_candidate_values(
    record: Mapping[str, Any],
) -> list[tuple[str, Any]]:
    """Return deterministic xhigh candidate fields without mixing attempts."""
    return [
        (field, record.get(field))
        for field in (
            "attempt_1",
            "code_candidate_final",
            "precommit_answer",
            "attempt_2",
        )
    ]


def evaluate_adaptive_two_pass_task(  # noqa: PLR0912, PLR0915
    task_id: str,
    task: dict[str, Any],
    query_specs: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    """Run medium/tool-first, then xhigh only for holes or failed training.

    Routing is based solely on candidate validity, copy-input rejection,
    protocol evidence, and label-free training-verifier status.  Both passes
    receive the whole task so one transform is inferred across every test input;
    ``query_specs`` only controls which final NVARC-empty rows are emitted and
    eligible for filling.
    """
    base_root = Path(args.scratch_root) / "adaptive_two_pass"
    first_variant = str(getattr(args, "adaptive_first_variant", "medium") or "medium").strip()
    second_variant = str(getattr(args, "adaptive_second_variant", "xhigh") or "xhigh").strip()
    first_timeout = max(
        1.0,
        float(
            getattr(
                args,
                "adaptive_first_stage_timeout",
                900,
            )
        ),
    )
    second_timeout = max(
        1.0,
        float(
            getattr(
                args,
                "adaptive_second_stage_timeout",
                900,
            )
        ),
    )
    first_steps = max(
        0,
        int(
            getattr(
                args,
                "adaptive_first_max_agent_steps",
                getattr(args, "max_agent_steps", 0),
            )
        ),
    )
    second_steps = max(
        0,
        int(getattr(args, "adaptive_second_max_agent_steps", 0)),
    )
    first_budget = max(
        0,
        int(
            getattr(
                args,
                "adaptive_first_reasoning_budget",
                4096,
            )
        ),
    )
    min_remaining = max(
        0.0,
        float(getattr(args, "adaptive_second_min_remaining_seconds", 60.0)),
    )
    stop_at = float(getattr(args, "stop_at_unix", float("inf")))

    first_args = _adaptive_task_args(
        args,
        scratch_root=base_root / "first",
        variant=first_variant,
        stage_timeout=first_timeout,
        max_agent_steps=first_steps,
        reasoning_budget=first_budget,
        code_only=False,
    )
    first_records: list[dict[str, Any]]
    first_error: str | None = None
    if time.time() >= stop_at:
        first_records = []
        first_error = "adaptive first pass skipped at deadline"
    else:
        try:
            raw_first = evaluate_task(task_id, task, query_specs, args=first_args)
            first_records = [dict(row) for row in raw_first if isinstance(row, Mapping)]
        except Exception as exc:  # preserve a deterministic second-pass chance
            first_records = []
            first_error = f"{type(exc).__name__}: {exc}"
    expected_indices = {int(spec["test_index"]) for spec in query_specs}
    first_by_index, first_structure_errors = _adaptive_record_map(first_records, query_specs)
    first_clean = _adaptive_protocol_clean(first_by_index, expected_indices, first_structure_errors)
    # Training verification is an allowed local signal, but it is not a hidden
    # label or a score.  A failed/missing verifier result is task-group atomic:
    # it triggers a higher-effort fallback for the second slot while a valid
    # first candidate remains eligible for attempt_1.
    first_training_ok = bool(
        first_clean and all(first_by_index[index].get("training_ok_final") is True for index in expected_indices)
    )
    first_training_failure = not first_training_ok
    test_inputs = [pair.get("input") if isinstance(pair, Mapping) else None for pair in task.get("test", [])]
    unresolved_by_index: dict[int, list[str]] = {}
    unresolved_reasons_by_index: dict[int, dict[str, str]] = {}
    for spec in query_specs:
        index = int(spec["test_index"])
        requested = [attempt for attempt in ("attempt_1", "attempt_2") if attempt in set(spec.get("empty_slots") or [])]
        row = first_by_index.get(index)
        unresolved: list[str] = []
        unresolved_reasons: dict[str, str] = {}
        for attempt in requested:
            value = row.get(attempt) if row is not None else None
            other = row.get("attempt_2" if attempt == "attempt_1" else "attempt_1") if row is not None else None
            query_input = test_inputs[index] if index < len(test_inputs) else None
            if not first_clean:
                unresolved.append(attempt)
                unresolved_reasons[attempt] = "unclean_or_missing_task_group"
            elif not _adaptive_usable_candidate(value, query_input, other=other):
                unresolved.append(attempt)
                unresolved_reasons[attempt] = "invalid_placeholder_copy_or_duplicate_candidate"
            elif first_training_failure and attempt == "attempt_2":
                # Do not overwrite a valid medium primary.  The xhigh result
                # is allowed to fill or upgrade only the second candidate.
                unresolved.append(attempt)
                unresolved_reasons[attempt] = "training_failed_attempt_2_upgrade"
        if unresolved:
            unresolved_by_index[index] = unresolved
            unresolved_reasons_by_index[index] = unresolved_reasons

    second_specs = [
        {
            **dict(spec),
            "empty_slots": list(unresolved_by_index[int(spec["test_index"])]),
        }
        for spec in query_specs
        if int(spec["test_index"]) in unresolved_by_index
    ]
    second_records: list[dict[str, Any]] = []
    second_error: str | None = None
    second_skipped_reason: str | None = None
    second_ran = False
    remaining_before_second = stop_at - time.time()
    if not second_specs:
        second_skipped_reason = (
            "no_unresolved_slots" if not first_training_failure else "training_failed_but_no_second_slot_requested"
        )
    elif remaining_before_second <= min_remaining:
        second_skipped_reason = "insufficient_remaining_time"
    else:
        second_ran = True
        bounded_second_timeout = second_timeout
        if remaining_before_second != float("inf"):
            bounded_second_timeout = min(
                bounded_second_timeout,
                max(1.0, remaining_before_second),
            )
        second_args = _adaptive_task_args(
            args,
            scratch_root=base_root / "second",
            variant=second_variant,
            stage_timeout=bounded_second_timeout,
            max_agent_steps=second_steps,
            reasoning_budget=0,
            code_only=True,
        )
        try:
            raw_second = evaluate_code_only_task(task_id, task, second_specs, args=second_args)
            second_records = [dict(row) for row in raw_second if isinstance(row, Mapping)]
        except Exception as exc:
            second_error = f"{type(exc).__name__}: {exc}"

    second_by_index, second_structure_errors = _adaptive_record_map(second_records, second_specs)
    second_clean = bool(
        second_specs
        and _adaptive_protocol_clean(
            second_by_index,
            {int(spec["test_index"]) for spec in second_specs},
            second_structure_errors,
        )
    )
    filled_by_index: dict[int, list[str]] = {}
    combined: list[dict[str, Any]] = []
    for spec in query_specs:
        index = int(spec["test_index"])
        requested = [attempt for attempt in ("attempt_1", "attempt_2") if attempt in set(spec.get("empty_slots") or [])]
        unresolved = list(unresolved_by_index.get(index, []))
        first_row = first_by_index.get(index)
        row = _adaptive_empty_record(task_id, index) if first_row is None else copy.deepcopy(dict(first_row))
        query_input = test_inputs[index] if index < len(test_inputs) else None
        # An unclean first task group cannot contribute a candidate.  Clear all
        # candidate fields before allowing a clean second pass to take over.
        if not first_clean:
            for field in (
                "attempt_1",
                "attempt_2",
                "attempt_1_source",
                "attempt_2_source",
                "code_candidate_final",
                "precommit_answer",
            ):
                row[field] = None
        else:
            # Do not carry a placeholder, copy-input, or duplicate value into
            # the published row while the xhigh pass is still pending.  Keep a
            # valid attempt_2 when training failed: the second pass may upgrade
            # it, but a failed/partial fallback must not erase usable work.
            for attempt in unresolved:
                reason = unresolved_reasons_by_index.get(index, {}).get(attempt)
                if reason == "training_failed_attempt_2_upgrade" and _adaptive_usable_candidate(
                    row.get(attempt),
                    query_input,
                    other=row.get("attempt_2" if attempt == "attempt_1" else "attempt_1"),
                ):
                    continue
                row[attempt] = None
                row[f"{attempt}_source"] = None
        second_row = second_by_index.get(index)
        row_filled: list[str] = []
        if second_clean and second_row is not None:
            for attempt in unresolved:
                other = row.get("attempt_2" if attempt == "attempt_1" else "attempt_1")
                selected: tuple[str, Any] | None = None
                for field, value in _adaptive_second_candidate_values(second_row):
                    if _adaptive_usable_candidate(value, query_input, other=other):
                        selected = (field, value)
                        break
                if selected is None:
                    continue
                field, value = selected
                row[attempt] = copy.deepcopy(value)
                row[f"{attempt}_source"] = f"adaptive_second_pass_{field}"
                row_filled.append(attempt)
        filled_by_index[index] = row_filled
        if second_row is not None:
            first_stages = row.get("stages") or [] if first_clean else []
            second_stages = second_row.get("stages") or []
            row["stages"] = list(first_stages) + list(second_stages)
            row["tool_trace"] = (list(row.get("tool_trace") or []) if first_clean else []) + list(
                second_row.get("tool_trace") or []
            )
            row["seconds"] = round(
                float(row.get("seconds") or 0.0) + float(second_row.get("seconds") or 0.0),
                2,
            )
            if not row.get("error"):
                row["error"] = second_row.get("error")
            row["adaptive_second_audit"] = copy.deepcopy(second_row.get("audit") or {})
            if first_training_failure and second_clean:
                row["training_ok_final"] = bool(second_row.get("training_ok_final"))
        row["task_id"] = task_id
        row["task_group_id"] = task_id
        row["backend"] = "opencode-adaptive-two-pass-task-group"
        row["pred"] = row.get("attempt_1")
        row["pred_shape"] = harness.grid_shape(row.get("attempt_1"))
        row["submission_candidate_available"] = bool(
            row.get("attempt_1") is not None or row.get("attempt_2") is not None
        )
        row["adaptive_two_pass"] = {
            "first_variant": first_variant,
            "second_variant": second_variant,
            "first_pass_protocol_clean": first_clean,
            "first_pass_training_ok": first_training_ok,
            "training_failure_triggered": first_training_failure,
            "first_pass_structure_errors": first_structure_errors,
            "first_pass_error": first_error,
            "second_pass_ran": second_ran,
            "second_pass_protocol_clean": second_clean if second_specs else None,
            "second_pass_structure_errors": second_structure_errors,
            "second_pass_error": second_error,
            "second_pass_skipped_reason": second_skipped_reason,
            "second_pass_remaining_seconds": (
                None if remaining_before_second == float("inf") else round(max(0.0, remaining_before_second), 2)
            ),
            "first_pass_workspace": str((base_root / "first").resolve()),
            "second_pass_workspace": str((base_root / "second").resolve()),
            "unresolved_slots": {str(key): list(value) for key, value in unresolved_by_index.items()},
            "unresolved_reasons": {str(key): dict(value) for key, value in unresolved_reasons_by_index.items()},
            "filled_slots": {str(key): list(value) for key, value in filled_by_index.items()},
            "task_grouped_full_task": True,
            "shared_solver_across_test_inputs": True,
            "routing_uses_labels": False,
        }
        # If the first pass was unclean, only a complete clean second group may
        # become the merge-authoritative audit.  A failed/partial fallback stays
        # fail-closed, while a clean fallback can still rescue the requested row.
        if not first_clean:
            if second_clean and second_row is not None:
                row["audit"] = copy.deepcopy(second_row.get("audit") or {})
            else:
                row["audit"] = {
                    "protocol_clean": False,
                    "task_grouped": True,
                    "shared_solver_across_test_inputs": True,
                }
        elif not isinstance(row.get("audit"), Mapping):
            row["audit"] = {
                "protocol_clean": False,
                "task_grouped": True,
                "shared_solver_across_test_inputs": True,
            }
        combined.append(row)
    return combined


def evaluate_task(  # noqa: PLR0912, PLR0915
    task_id: str,
    task: dict[str, Any],
    query_specs: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    """Run direct-precommit, code, and reconciliation once for a complete task."""
    started = time.time()
    native_compaction_continue_identity(args)
    # Keep the protected identity available for the common task record even
    # when this legacy non-RLM path is used.  RLM-enabled code-only stages set
    # the same identity in evaluate_code_only_task.
    helper_settings = rlm_helper_identity(args)
    test_count = len(task.get("test", []))
    scratch_dir = args.scratch_root / f"scratch_{task_id}"
    if scratch_dir.exists():
        shutil.rmtree(scratch_dir)
    prompt_only_test_inputs = bool(getattr(args, "prompt_only_test_inputs", False))
    host_test_inputs = [pair.get("input") for pair in task.get("test", [])] if prompt_only_test_inputs else None
    harness.seed_task_code_workspace(
        task,
        scratch_dir,
        base_url=args.base_url,
        model_id=args.model_id,
        include_test_inputs=not prompt_only_test_inputs,
        board_encoding=getattr(args, "board_encoding", "digits"),
    )
    (scratch_dir / "tests.py").write_text(TRAIN_ONLY_TESTS.replace("__ARC_ROOT__", str(ROOT)))
    workspace_preflight = audit_seeded_workspace(
        task,
        scratch_dir,
        prompt_only_test_inputs=prompt_only_test_inputs,
    )
    stages: list[dict[str, Any]] = []
    protected_paths = [
        scratch_dir / name for name in ("README.md", "arc_data.json", "solver.py", "tests.py", "opencode.json")
    ]
    protected_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in protected_paths}
    precommit_path = scratch_dir / "generated_answers.json"
    precommit_stage = run_direct_task_precommit(task, args=args)
    _append_stage_with_nested_repair(stages, precommit_stage)
    precommits = precommit_stage.get("candidates")
    protected_mutations = [
        path.name
        for path in protected_paths
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != protected_hashes[path.name]
    ]
    solver_untouched_during_precommit = harness.solver_source_is_stub(harness.load_solver_source(scratch_dir))
    frozen_hash = hashlib.sha256(compact_grid(precommits).encode()).hexdigest() if precommits is not None else None
    set_workspace_phase(
        scratch_dir,
        bash_allowed=True,
        edit_allowed=True,
        read_allowed=True,
        context_size=args.context_size,
        output_limit=args.output_limit,
        model_id=args.model_id,
    )
    native_compaction_receipt = stage_native_compaction_continue_plugin(scratch_dir, args)
    if native_compaction_receipt:
        workspace_preflight['native_compaction_continue'] = native_compaction_receipt
    host_fixture = create_agent_stage_host_fixture(scratch_dir, args)
    solver_done_path = scratch_dir / "solver_done.json"
    solver_done_path.unlink(missing_ok=True)
    solver_prompt_used = solver_prompt(
        SOLVER_PROMPT,
        args,
        precommit_stage=precommit_stage,
    )
    if prompt_only_test_inputs:
        solver_prompt_used += (
            "\n\nSTRICT NO-TEST-EXECUTION MODE: the following test inputs are "
            "visible in this model message only. Do not copy them into workspace "
            "files or execute transform on them. Infer and training-verify one shared "
            "solver; the host will apply it after this agent stops.\n\n"
            + harness.build_task_user_prompt(
                task, board_encoding=getattr(args, "board_encoding", "digits")
            )
        )
    solver_stage = run_stage(
        scratch_dir,
        name="solver",
        prompt=solver_prompt_used,
        session_id=None,
        stop_path=solver_done_path,
        args=args,
        host_fixture=host_fixture,
        stop_on_training_pass=bool(getattr(args, "stop_on_training_pass", False)),
    )
    stages.append(solver_stage)
    code_initial = execute_task_solver(
        scratch_dir,
        bwrap_bin=args.bwrap_bin,
        sandbox=bool(args.opencode_sandbox),
        sandbox_network_mode=getattr(args, "sandbox_network_mode", "isolated"),
        proot_bin=getattr(args, "proot_bin", "/usr/bin/proot"),
        proot_lib_dir=getattr(args, "proot_lib_dir", None),
        sandbox_python_bin=getattr(args, "sandbox_python_bin", None),
        sandbox_python_prefix=getattr(args, "sandbox_python_prefix", None),
        host_fixture=host_fixture,
        test_inputs=host_test_inputs,
        deadline_unix=getattr(args, "stop_at_unix", None),
    )
    solver_source_initial = harness.load_solver_source(scratch_dir)
    runtime_recovery_ran = False
    runtime_recovery_snapshot_restored = False
    code_before = code_initial
    if not complete_valid_code_result(code_initial, test_count):
        runtime_recovery_ran = True
        solver_done_path.unlink(missing_ok=True)
        recovery_stage = run_stage(
            scratch_dir,
            name="runtime_recovery",
            prompt=recovery_prompt(code_initial.get("error") or "missing or invalid executable output", args),
            session_id=None,
            stop_path=solver_done_path,
            args=args,
            timeout_s=getattr(args, "recovery_timeout", 600),
            host_fixture=host_fixture,
            stop_on_training_pass=bool(getattr(args, "stop_on_training_pass", False)),
        )
        stages.append(recovery_stage)
        recovered_code = execute_task_solver(
            scratch_dir,
            bwrap_bin=args.bwrap_bin,
            sandbox=bool(args.opencode_sandbox),
            sandbox_network_mode=getattr(args, "sandbox_network_mode", "isolated"),
            proot_bin=getattr(args, "proot_bin", "/usr/bin/proot"),
            proot_lib_dir=getattr(args, "proot_lib_dir", None),
            sandbox_python_bin=getattr(args, "sandbox_python_bin", None),
            sandbox_python_prefix=getattr(args, "sandbox_python_prefix", None),
            host_fixture=host_fixture,
            test_inputs=host_test_inputs,
            deadline_unix=getattr(args, "stop_at_unix", None),
        )
        if repair_preserves_known_candidates(code_initial, recovered_code, test_count):
            code_before = recovered_code
        else:
            # A recovery turn may fill missing outputs, but it may never replace a
            # candidate already produced by training-verified executable code.
            (scratch_dir / "solver.py").write_text(solver_source_initial)
            code_before = code_initial
            runtime_recovery_snapshot_restored = True
    solver_source_before_reconcile = harness.load_solver_source(scratch_dir)
    candidates_before = code_before.get("candidates")
    discrepancy = precommits is not None and candidates_before != precommits
    valid_code_before_reconcile = complete_valid_code_result(code_before, test_count)
    reconcile_valid_discrepancy = bool(getattr(args, "reconcile_valid_code_discrepancy", False))
    reconcile_failed_runtime_recovery = bool(getattr(args, "reconcile_after_failed_runtime_recovery", False))
    reconciliation_trigger = None
    if not valid_code_before_reconcile and reconcile_failed_runtime_recovery:
        reconciliation_trigger = "missing_or_invalid_code_after_runtime_recovery"
    elif discrepancy and reconcile_valid_discrepancy:
        reconciliation_trigger = "explicit_valid_code_discrepancy_experiment"
    reconciliation_ran = False
    if precommits is not None:
        precommit_path.write_text(compact_grid({"test_outputs": precommits}) + "\n")
    if reconciliation_trigger is not None and (precommits is not None or not valid_code_before_reconcile):
        # Default production behavior never edits valid code merely because the
        # independently frozen direct answer disagrees. The opt-in discrepancy
        # mode is retained for controlled experiments, but known code candidates
        # remain immutable and are restored below if an edit changes them.
        reconciliation_ran = True
        set_workspace_phase(
            scratch_dir,
            bash_allowed=True,
            edit_allowed=True,
            read_allowed=True,
            context_size=args.context_size,
            output_limit=getattr(args, "reconcile_output_limit", 12288),
            model_id=args.model_id,
        )
        reconcile_started_path = scratch_dir / "reconcile_started.json"
        reconcile_started_path.write_text(json.dumps({"stage": "reconcile", "started_unix": time.time()}) + "\n")
        reconcile_done_path = scratch_dir / "reconcile_done.json"
        reconcile_done_path.unlink(missing_ok=True)
        try:
            reconcile_stage = run_stage(
                scratch_dir,
                name="reconcile",
                prompt=task_reconciliation_prompt(
                    precommits,
                    candidates_before,
                    code_before.get("error"),
                ),
                session_id=None,
                stop_path=reconcile_done_path,
                args=args,
                timeout_s=getattr(args, "reconcile_timeout", 900),
            )
            stages.append(reconcile_stage)
        finally:
            # Reconciliation has its own tight model ceiling. Restore the normal
            # code-stage ceiling before any possible recovery pass.
            set_workspace_phase(
                scratch_dir,
                bash_allowed=True,
                edit_allowed=True,
                read_allowed=True,
                context_size=args.context_size,
                output_limit=args.output_limit,
                model_id=args.model_id,
            )
    code_final = code_before
    if reconciliation_ran:
        code_final = execute_task_solver(
            scratch_dir,
            bwrap_bin=args.bwrap_bin,
            sandbox=bool(args.opencode_sandbox),
            sandbox_network_mode=getattr(args, "sandbox_network_mode", "isolated"),
            proot_bin=getattr(args, "proot_bin", "/usr/bin/proot"),
            proot_lib_dir=getattr(args, "proot_lib_dir", None),
            sandbox_python_bin=getattr(args, "sandbox_python_bin", None),
            sandbox_python_prefix=getattr(args, "sandbox_python_prefix", None),
            host_fixture=host_fixture,
            test_inputs=host_test_inputs,
            deadline_unix=getattr(args, "stop_at_unix", None),
        )
    code_final_before_post_reconcile_recovery = code_final
    post_reconcile_runtime_recovery_ran = False
    if reconciliation_ran and not complete_valid_code_result(code_final, test_count):
        # Reconciliation is allowed to edit solver.py.  If that final edit
        # breaks host execution, return the label-free runtime error once to
        # the model rather than silently discarding the executable branch.
        post_reconcile_runtime_recovery_ran = True
        set_workspace_phase(
            scratch_dir,
            bash_allowed=True,
            edit_allowed=True,
            read_allowed=True,
            context_size=args.context_size,
            output_limit=args.output_limit,
            model_id=args.model_id,
        )
        solver_done_path.unlink(missing_ok=True)
        post_reconcile_recovery_stage = run_stage(
            scratch_dir,
            name="post_reconcile_runtime_recovery",
            prompt=recovery_prompt(code_final.get("error") or "missing or invalid executable output", args),
            session_id=None,
            stop_path=solver_done_path,
            args=args,
            timeout_s=getattr(args, "recovery_timeout", 600),
        )
        stages.append(post_reconcile_recovery_stage)
        code_final = execute_task_solver(
            scratch_dir,
            bwrap_bin=args.bwrap_bin,
            sandbox=bool(args.opencode_sandbox),
            sandbox_network_mode=getattr(args, "sandbox_network_mode", "isolated"),
            proot_bin=getattr(args, "proot_bin", "/usr/bin/proot"),
            proot_lib_dir=getattr(args, "proot_lib_dir", None),
            sandbox_python_bin=getattr(args, "sandbox_python_bin", None),
            sandbox_python_prefix=getattr(args, "sandbox_python_prefix", None),
            host_fixture=host_fixture,
            test_inputs=host_test_inputs,
            deadline_unix=getattr(args, "stop_at_unix", None),
        )
    reconciliation_snapshot_restored = False
    if reconciliation_ran and not repair_preserves_known_candidates(code_before, code_final, test_count):
        (scratch_dir / "solver.py").write_text(solver_source_before_reconcile)
        code_final = code_before
        reconciliation_snapshot_restored = True
    candidates_final = code_final.get("candidates")
    solver_source_final = harness.load_solver_source(scratch_dir)
    fixture_executions = [("initial", code_initial)]
    if runtime_recovery_ran:
        fixture_executions.append(("runtime_recovery", code_before))
    if reconciliation_ran:
        fixture_executions.append(("final_after_reconcile", code_final_before_post_reconcile_recovery))
    if post_reconcile_runtime_recovery_ran:
        fixture_executions.append(("post_reconcile_runtime_recovery", code_final))
    fixture_execution_checks, fixture_mutations = summarize_fixture_execution_checks(fixture_executions)
    attempt_1, attempt_2, source_1, source_2, finalization = _finalize_submission_attempts(
        task=task,
        code_candidates=candidates_final,
        precommits=precommits,
        code_error=code_final.get("error") or code_before.get("error") or code_initial.get("error"),
        args=args,
        stages=stages,
        require_two_candidates=True,
    )
    frozen_unchanged = precommits is None or load_generated_answers(precommit_path, test_count) == precommits
    audit = audit_precommit_protocol(
        stages,
        allowed_workspace=scratch_dir,
        filesystem_sandboxed=bool(args.opencode_sandbox),
        network_isolated=(
            bool(args.opencode_sandbox) and getattr(args, "sandbox_network_mode", "isolated") == "isolated"
        ),
    )
    audit.update(
        {
            "filesystem_sandboxed": bool(args.opencode_sandbox),
            "sandbox_network_mode": getattr(args, "sandbox_network_mode", "isolated"),
            "solver_untouched_during_precommit": solver_untouched_during_precommit,
            "protected_input_mutations": protected_mutations,
            "host_fixture": host_fixture,
            "host_fixture_execution_checks": fixture_execution_checks,
            "protected_fixture_mutations": fixture_mutations,
            "task_grouped": True,
            "shared_solver_across_test_inputs": True,
            "task_test_count": test_count,
            "workspace_preflight": workspace_preflight,
        }
    )
    if protected_mutations or fixture_mutations or not solver_untouched_during_precommit or not frozen_unchanged:
        audit["protocol_clean"] = False
    if not solver_untouched_during_precommit:
        audit["solver_modified_before_answer_freeze"] = True
    if not frozen_unchanged:
        audit["generated_answers_modified_after_freeze"] = True
    if precommits is None:
        audit["precommit_parse_failed"] = True
    execution_feedback = host_execution_feedback(
        (
            "initial_solver_execution",
            "Initial solver host execution",
            code_initial,
            True,
        ),
        (
            "runtime_recovery_execution",
            "Runtime-recovery host execution",
            code_before if runtime_recovery_ran else None,
            runtime_recovery_ran,
        ),
        (
            "pre_reconcile_execution",
            "Pre-reconcile host candidate",
            code_before,
            True,
        ),
        (
            "post_reconcile_execution",
            "Post-reconcile host execution",
            code_final_before_post_reconcile_recovery if reconciliation_ran else None,
            reconciliation_ran,
        ),
        (
            "final_execution",
            "Final host execution",
            code_final,
            True,
        ),
    )
    combined_trace = [
        {**call, "stage": stage.get("name")} for stage in stages for call in (stage.get("tool_trace") or [])
    ]
    combined_content = "\n\n".join(f"## {stage.get('name')}\n{stage.get('content') or ''}" for stage in stages)
    common = {
        "precommit_sha256": frozen_hash,
        "code_candidates_initial": code_initial.get("candidates"),
        "code_candidates_before_reconcile": candidates_before,
        "runtime_recovery_ran": runtime_recovery_ran,
        "runtime_recovery_snapshot_restored": runtime_recovery_snapshot_restored,
        "post_reconcile_runtime_recovery_ran": post_reconcile_runtime_recovery_ran,
        "host_execution_feedback": execution_feedback,
        "code_candidates_before_post_reconcile_recovery": code_final_before_post_reconcile_recovery.get("candidates"),
        "protected_fixture_mutations": fixture_mutations,
        "solver_source_initial": solver_source_initial,
        "solver_source_before_reconcile": solver_source_before_reconcile,
        "solver_source_final": solver_source_final,
        "final_candidate_generation": finalization,
        "candidate_discrepancy": discrepancy,
        "reconciliation_ran": reconciliation_ran,
        "reconciliation_trigger": reconciliation_trigger,
        "reconciliation_snapshot_restored": reconciliation_snapshot_restored,
        "valid_code_before_reconcile": valid_code_before_reconcile,
        "training_ok_before_reconcile": bool(code_before.get("training_ok")),
        "training_ok_final": bool(code_final.get("training_ok")),
        "error": code_final.get("error"),
        "seconds": round(time.time() - started, 2),
        "backend": "direct-precommit-opencode-code-reconcile-task-group",
        "usage": precommit_stage.get("model_result", {}).get("usage") or {},
        "content": combined_content,
        "reasoning": str(precommit_stage.get("reasoning") or ""),
        "prompt": PRECOMMIT_PROMPT + "\n\n" + solver_prompt_used,
        "tool_trace": combined_trace,
        "workspace": str(scratch_dir),
        "stages": stages,
        "audit": audit,
        "settings": {
            "opencode_variant": getattr(args, "opencode_variant", "xhigh"),
            "precommit_unrestricted_reasoning": bool(getattr(args, "precommit_unrestricted_reasoning", False)),
            "precommit_format_repair": bool(getattr(args, "precommit_format_repair", True)),
            "context_size": args.context_size,
            "output_limit": args.output_limit,
            "stage_timeout": None if getattr(args, "no_task_timeout", False) else args.stage_timeout,
            "max_agent_steps": int(getattr(args, "max_agent_steps", 0)),
            "max_unmodified_solver_steps": int(getattr(args, "max_unmodified_solver_steps", 0)),
            "precommit_timeout": getattr(args, "precommit_timeout", 600),
            "recovery_timeout": getattr(args, "recovery_timeout", 600),
            "final_candidate_timeout": getattr(args, "final_candidate_timeout", 600),
            "reconcile_output_limit": getattr(args, "reconcile_output_limit", 12288),
            "reconcile_timeout": getattr(args, "reconcile_timeout", 900),
            "reconcile_valid_code_discrepancy": reconcile_valid_discrepancy,
            "reconcile_after_failed_runtime_recovery": reconcile_failed_runtime_recovery,
            "solver_tool_first": bool(getattr(args, "solver_tool_first", False)),
            "structured_synthesis_prompt": bool(getattr(args, "structured_synthesis_prompt", False)),
            "arc2_agent_skill_version": (
                ARC2_AGENT_SKILL_VERSION if bool(getattr(args, "structured_synthesis_prompt", False)) else None
            ),
            "arc2_agent_skill_sha256": (
                ARC2_AGENT_SKILL_SHA256 if bool(getattr(args, "structured_synthesis_prompt", False)) else None
            ),
            "wikiskill_process_addendum_sha256": getattr(args, "wikiskill_process_addendum_sha256", None),
            "detailed_training_feedback": bool(getattr(args, "detailed_training_feedback", False)),
            "raw_tool_recovery_rounds": int(getattr(args, "raw_tool_recovery_rounds", 4)),
            "stop_on_training_pass": bool(getattr(args, "stop_on_training_pass", False)),
            "atomic_commit_tool": bool(getattr(args, "atomic_commit_tool", False)),
            "prompt_only_test_inputs": prompt_only_test_inputs,
            "solver_use_precommit_reasoning": bool(getattr(args, "solver_use_precommit_reasoning", False)),
            "precommit_reasoning_budget": getattr(args, "precommit_reasoning_budget", 8192),
            "precommit_output_limit": getattr(args, "precommit_output_limit", args.output_limit),
            "direct_output_limit": getattr(args, "direct_output_limit", 16384),
            "final_candidate_reasoning_budget": getattr(args, "final_candidate_reasoning_budget", 8192),
            **helper_settings,
            "model_id": args.model_id,
            "base_url": args.base_url,
            "sandboxed": bool(args.opencode_sandbox),
            "sandbox_network_mode": getattr(args, "sandbox_network_mode", "isolated"),
            "sandbox_python_bin": str(getattr(args, "sandbox_python_bin", "") or "") or None,
            "sandbox_python_prefix": str(getattr(args, "sandbox_python_prefix", "") or "") or None,
            "native_compaction_continue": bool(
                getattr(args, "native_compaction_continue", False)
            ),
            "native_compaction_continue_plugin_sha256": getattr(
                args, "_native_compaction_continue_plugin_sha256", None
            ),
        },
    }
    return _task_query_records(
        task_id=task_id,
        query_specs=query_specs,
        code_candidates=candidates_final,
        precommits=precommits,
        common=common,
        attempt_1_candidates=attempt_1,
        attempt_2_candidates=attempt_2,
        attempt_1_sources=source_1,
        attempt_2_sources=source_2,
    )


def score_record(record: dict[str, Any], gold: Any) -> dict[str, Any]:
    scored = dict(record)
    attempt_1 = record.get("attempt_1")
    attempt_2 = record.get("attempt_2")
    top1 = attempt_1 == gold
    top2 = top1 or attempt_2 == gold
    scored.update(
        {
            "correct": top2,
            "top1_correct": top1,
            "top2_correct": top2,
            "gold": gold,
            "gold_shape": harness.grid_shape(gold),
            "pred": attempt_1,
        }
    )
    return scored


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeated-observation-guard', action='store_true')
    parser.add_argument("--items", default=DEFAULT_ITEMS)
    parser.add_argument("--challenges", type=Path, default=DEFAULT_CHALLENGES)
    parser.add_argument(
        "--board-encoding",
        choices=sorted(harness.BOARD_ENCODING_ALPHABETS),
        default="digits",
        help="Model-facing one-character ARC color encoding; execution grids remain integers.",
    )
    parser.add_argument("--solutions", type=Path, default=DEFAULT_SOLUTIONS)
    parser.add_argument("--base-url", default="http://127.0.0.1:8085")
    parser.add_argument("--model-id", default="qwen3.8-27b-ud-q4-k-xl")
    parser.add_argument(
        "--opencode-variant",
        default="xhigh",
        help="Provider-specific OpenCode reasoning variant (for example high or xhigh).",
    )
    parser.add_argument("--context-size", type=int, default=65536)
    parser.add_argument("--output-limit", type=int, default=24576)
    parser.add_argument("--stage-timeout", type=float, default=1800)
    parser.add_argument(
        "--precommit-timeout",
        type=float,
        default=600,
        help="Wall-clock ceiling for each no-tools pre-code request.",
    )
    parser.add_argument(
        "--recovery-timeout",
        type=float,
        default=600,
        help="Wall-clock ceiling for each label-free executable-code recovery turn.",
    )
    parser.add_argument(
        "--final-candidate-timeout",
        type=float,
        default=600,
        help="Wall-clock ceiling for each post-code direct candidate request.",
    )
    parser.add_argument(
        "--reconcile-output-limit",
        type=int,
        default=12288,
        help="Bounded completion ceiling for the one discrepancy-resolution agent turn.",
    )
    parser.add_argument(
        "--reconcile-timeout",
        type=float,
        default=900,
        help="Bounded wall-clock budget for the one discrepancy-resolution agent turn.",
    )
    parser.add_argument(
        "--reconcile-valid-code-discrepancy",
        action="store_true",
        help=(
            "Experimental: run the reconcile agent when complete training-verified code "
            "disagrees with the frozen answer. Off by default; known code candidates are "
            "still restored if the turn changes them."
        ),
    )
    parser.add_argument(
        "--reconcile-after-failed-runtime-recovery",
        action="store_true",
        help=(
            "Experimental: after the ordinary label-free runtime-recovery turn still "
            "fails, allow one bounded reconcile/edit turn. Off by default to avoid "
            "repeating the same failed repair."
        ),
    )
    parser.add_argument(
        "--solver-tool-first",
        action="store_true",
        help=(
            "Require the initial executable-code agent to replace the solver stub and "
            "run training tests immediately after its initial workspace reads."
        ),
    )
    parser.add_argument(
        "--structured-synthesis-prompt",
        "--arc2-agent-skill",
        dest="structured_synthesis_prompt",
        action="store_true",
        help=(
            "Use the versioned ARC-2 executable-induction skill prompt, including an "
            "early solver checkpoint and a post-fit ambiguity/generalization audit."
        ),
    )
    parser.add_argument(
        "--wikiskill-process-addendum-file",
        type=Path,
        help=(
            "Append one frozen, hash-recorded procedural skill layer derived "
            "only from anonymized public-training traces."
        ),
    )
    parser.add_argument(
        "--detailed-training-feedback",
        action="store_true",
        help=(
            "Report bounded training-only shape, cell-accuracy, and mismatch diagnostics "
            "from tests.py. Test inputs remain unexecuted."
        ),
    )
    parser.add_argument(
        "--no-write-rescue-timeout",
        type=float,
        default=0,
        help=(
            "If the initial stage leaves the seeded solver stub untouched, resume it with "
            "a focused commit-now prompt for this many seconds. Zero disables the rescue."
        ),
    )
    parser.add_argument(
        "--no-write-rescue-variant",
        default="xhigh",
        help="OpenCode reasoning variant for the focused no-write rescue.",
    )
    parser.add_argument(
        "--no-write-rescue-max-steps",
        type=int,
        default=8,
        help="Maximum completed turns in the focused no-write rescue; zero disables the cap.",
    )
    parser.add_argument(
        "--no-write-rescue-disable-thinking",
        action="store_true",
        help="Opt in to native chat_template_kwargs.enable_thinking=false only during the same-session no-write rescue.",
    )
    parser.add_argument(
        "--rescue-capture-first-candidate", action=argparse.BooleanOptionalAction, default=None,
        help="Explicitly capture and training-check the first rescue solver before repair, independently of thinking.",
    )
    parser.add_argument(
        "--raw-tool-recovery-rounds",
        type=int,
        default=4,
        help=(
            "Replay up to this many XML tool-call responses that OpenCode returned "
            "as plain text, continuing the same agent session after each replay."
        ),
    )
    parser.add_argument(
        "--max-agent-steps",
        type=int,
        default=0,
        help=(
            "Stop each executable OpenCode stage after this many completed model/tool "
            "turns and preserve the current solver for host validation. Zero disables "
            "the cap. The limit is label-free and cumulative across literal-tool replays."
        ),
    )
    parser.add_argument(
        "--max-unmodified-solver-steps",
        type=int,
        default=0,
        help=(
            "Stop an executable OpenCode stage when this many completed "
            "step_finish turns have elapsed and solver.py is still the seeded "
            "stub. Zero disables the adaptive label-free cap. This is the "
            "strict harness proxy for the ARC-2 skill six-tool-call checkpoint "
            "and is fail-closed."
        ),
    )
    parser.add_argument(
        "--stop-on-training-pass",
        action="store_true",
        help=(
            "Stop an executable-code agent as soon as a stable solver snapshot "
            "passes the immutable training-only verifier in a separate host sandbox."
        ),
    )
    parser.add_argument(
        "--atomic-commit-tool",
        action="store_true",
        help=(
            "Replace generic solver mutation/testing tools with the custom commit_solver "
            "tool. It verifies each complete source in the immutable training-only host "
            "fixture, returns bounded progress deltas, and restores the best solver. "
            "Requires --prompt-only-test-inputs, --opencode-sandbox, and isolated networking."
        ),
    )
    parser.add_argument(
        "--native-compaction-continue",
        action="store_true",
        help=(
            "Opt into the exact project-local native compaction continuation plugin. "
            "Requires the isolated bubblewrap sandbox; disabled by default."
        ),
    )
    parser.add_argument(
        "--native-mutation-auto-verify",
        action="store_true",
        help=(
            "Keep OpenCode's native write/edit tools, interrupt after each new stable "
            "solver.py mutation, score it only on the immutable training fixture, and "
            "resume the same session with bounded verifier feedback. This is mutually "
            "exclusive with --atomic-commit-tool."
        ),
    )
    parser.add_argument(
        "--atomic-tool-runtime-node-modules",
        type=Path,
        help=(
            "Frozen offline OpenCode custom-tool node_modules tree. Required by "
            "remote atomic gates whose XDG runtime has no installed plugin package."
        ),
    )
    parser.add_argument(
        "--solver-use-precommit-reasoning",
        action="store_true",
        help=(
            "Experimental: include the already frozen label-free no-tools reasoning and "
            "response as a fallible hypothesis in the initial executable solver prompt."
        ),
    )
    parser.add_argument("--precommit-reasoning-budget", type=int, default=8192)
    parser.add_argument(
        "--precommit-unrestricted-reasoning",
        action="store_true",
        help=(
            "Compatibility mode: omit all reasoning/thinking budget fields from the primary no-tools precommit request."
        ),
    )
    parser.add_argument(
        "--no-precommit-format-repair",
        dest="precommit_format_repair",
        action="store_false",
        default=True,
        help="Do not issue a second no-tools formatting request when precommit parsing fails.",
    )
    parser.add_argument(
        "--precommit-output-limit",
        type=int,
        default=16384,
        help="Total completion ceiling for the pre-code manual reasoning plus answer.",
    )
    parser.add_argument(
        "--direct-output-limit",
        type=int,
        default=16384,
        help="No-thinking JSON finalizer ceiling; large enough for multiple 30x30 grids.",
    )
    parser.add_argument(
        "--direct-candidate-output-limit",
        type=int,
        default=24576,
        help="Completion ceiling for post-code alternative candidate requests.",
    )
    parser.add_argument("--final-candidate-reasoning-budget", type=int, default=8192)
    parser.add_argument(
        "--precommit-format-repair-reasoning-budget",
        type=int,
        default=2048,
    )
    parser.add_argument(
        "--code-only",
        action="store_true",
        help="Run only the executable OpenCode branch (the normal one-empty-slot fallback).",
    )
    parser.add_argument(
        "--single-code-only",
        action="store_true",
        help=(
            "Require the single executable code-only rollout; required by the unbounded "
            "terminal artifact recovery opt-in."
        ),
    )
    parser.add_argument(
        "--no-task-timeout",
        action="store_true",
        help="Disable the task wall-clock deadline; requires --single-code-only.",
    )
    parser.add_argument(
        "--terminal-artifact-recovery",
        action="store_true",
        help=(
            "After a normal successful native solver exit that leaves a stub, resume the "
            "same session once without a recovery timeout or step cap. Requires both "
            "--single-code-only and --no-task-timeout."
        ),
    )
    parser.add_argument(
        "--prompt-only-test-inputs",
        action="store_true",
        help=(
            "Keep test grids out of executable workspace files, show them only in "
            "the model prompt, and apply the solver host-side after the agent stops."
        ),
    )
    from arc_second_answer import options as second_answer_options
    second_answer_options(parser)
    parser.add_argument("--rlm-inline-training-boards-only", action="store_true",
                        help="Include complete training boards without changing any RLM instructions.")
    parser.add_argument(
        "--rlm-training-context",
        action="store_true",
        help="Externalize training context in the REPL and enable bounded depth-one helper calls.",
    )
    parser.add_argument(
        "--rlm-helper-wall-seconds",
        type=parse_rlm_helper_wall_seconds,
        default=DEFAULT_RLM_HELPER_WALL_SECONDS,
        help=(
            "Depth-one helper wall deadline in seconds (90 by default). "
            "Use 'none' for no helper-specific wall cap; task deadline, token "
            "limit, and the transport safety ceiling remain active."
        ),
    )
    parser.add_argument(
        "--opencode-bash-default-timeout-ms", type=parse_opencode_bash_timeout_ms,
        default=None,
        help="Opt-in native Bash default in milliseconds; explicit tool and outer task deadlines still apply.",
    )
    parser.add_argument(
        "--autonomous-artifact-contract", action="store_true",
        help="Add a persistent autonomous solver-artifact instruction while preserving the native system prompt.",
    )
    parser.add_argument(
        "--early-runnable-hypothesis", action="store_true",
        help=("Opt in to the early runnable solver.py checkpoint addendum; "
              "requires --autonomous-artifact-contract."),
    )
    parser.add_argument(
        "--rlm-helper-max-tokens",
        type=parse_rlm_helper_max_tokens,
        default=DEFAULT_RLM_HELPER_MAX_TOKENS,
        help=(
            "Depth-one helper output-token cap (8192 by default; up to 32768 "
            "for an explicitly admitted long-output experiment)."
        ),
    )
    parser.add_argument(
        "--rlm-helper-base-url",
        default=None,
        help="Optional host-loopback HTTP endpoint for depth-one RLM helper calls; requires --rlm-helper-model-id.",
    )
    parser.add_argument(
        "--rlm-helper-model-id",
        default=None,
        help="Optional model identifier sent to the host-loopback RLM helper endpoint; requires --rlm-helper-base-url.",
    )
    parser.add_argument("--opencode-bin", default=str(Path.home() / ".opencode/bin/opencode"))
    parser.add_argument("--bwrap-bin", default="/usr/bin/bwrap")
    parser.add_argument(
        "--opencode-sandbox",
        dest="opencode_sandbox",
        action="store_true",
        default=True,
        help="Use the selected filesystem sandbox (default).",
    )
    parser.add_argument(
        "--no-opencode-sandbox",
        dest="opencode_sandbox",
        action="store_false",
        help="Use only OpenCode permissions and the offline host environment.",
    )
    parser.add_argument(
        "--sandbox-network-mode",
        choices=("isolated", "host", "landlock", "proot"),
        default="isolated",
        help=(
            "Keep a private network namespace (isolated), or share the outer offline "
            "runtime network only so the filesystem sandbox can reach localhost (host), "
            "or use a minimal-root PRoot filesystem sandbox in an offline Kaggle runtime (proot)."
        ),
    )
    parser.add_argument(
        "--context-compaction-threshold-chars",
        type=int,
        default=0,
        help=(
            "Opt-in isolated-relay gate: compact chat messages only when their "
            "deterministic serialized character count exceeds this threshold."
        ),
    )
    parser.add_argument(
        "--context-compaction-tail-chars",
        type=int,
        default=0,
        help=(
            "Retain a contiguous suffix of complete assistant/tool rounds through "
            "at least this many serialized characters; system/developer/user messages "
            "are always retained."
        ),
    )
    parser.add_argument("--proot-bin", default="/usr/bin/proot")
    parser.add_argument("--proot-lib-dir", type=Path)
    parser.add_argument(
        "--sandbox-python-bin",
        "--proot-python-bin",
        dest="sandbox_python_bin",
        type=Path,
        help="Exact interpreter used inside the selected PRoot guest.",
    )
    parser.add_argument(
        "--sandbox-python-prefix",
        "--proot-python-prefix",
        dest="sandbox_python_prefix",
        type=Path,
        help="Validated narrow /opt runtime prefix for a non-/usr PRoot interpreter.",
    )
    parser.add_argument(
        "--proot-allow-bash",
        action="store_true",
        help=(
            "Preserve each stage's bash policy in PRoot mode. Use only after a foreign-proc "
            "hardening probe passes and the outer runtime is verified offline."
        ),
    )
    parser.add_argument(
        "--proot-native-tools-verified",
        action="store_true",
        help=(
            "Opt into native PRoot read/edit/write tools after the exact runtime's "
            "startup-hardening and native-tools smoke tests pass; requires --proot-allow-bash."
        ),
    )
    parser.add_argument("--scratch-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.early_runnable_hypothesis and not args.autonomous_artifact_contract:
        parser.error('--early-runnable-hypothesis requires --autonomous-artifact-contract')
    return args


def main() -> int:  # noqa: PLR0912
    args = parse_args()
    # ``--single-code-only`` is the explicit admission flag for future
    # unbounded code-only treatments; retain ``--code-only`` compatibility.
    args.code_only = bool(args.code_only or args.single_code_only)
    if args.no_task_timeout:
        if not args.single_code_only:
            raise SystemExit("--no-task-timeout requires --single-code-only")
        args.stage_timeout = float("inf")
    try:
        _terminal_artifact_recovery_settings(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    configure_wikiskill_process_addendum(args)
    try:
        rlm_helper_identity(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    try:
        rlm_helper_wall_seconds(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    try:
        rlm_helper_max_tokens(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if args.proot_native_tools_verified and (
        not args.opencode_sandbox
        or args.sandbox_network_mode != "proot"
        or not args.proot_allow_bash
    ):
        raise SystemExit(
            "--proot-native-tools-verified requires --opencode-sandbox, "
            "--sandbox-network-mode proot, and --proot-allow-bash"
        )
    args.opencode_variant = str(args.opencode_variant).strip()
    if not args.opencode_variant:
        raise SystemExit("--opencode-variant must be non-empty")
    if args.max_agent_steps < 0:
        raise SystemExit("--max-agent-steps must be non-negative")
    if args.max_unmodified_solver_steps < 0:
        raise SystemExit("--max-unmodified-solver-steps must be non-negative")
    if args.context_compaction_threshold_chars < 0 or args.context_compaction_tail_chars < 0:
        raise SystemExit("context compaction budgets must be non-negative")
    if bool(args.context_compaction_threshold_chars) != bool(args.context_compaction_tail_chars):
        raise SystemExit("context compaction threshold and tail must be enabled together")
    if (
        args.context_compaction_threshold_chars
        and args.context_compaction_tail_chars >= args.context_compaction_threshold_chars
    ):
        raise SystemExit("context compaction tail must be smaller than the threshold")
    if args.context_compaction_threshold_chars and (
        not args.opencode_sandbox or args.sandbox_network_mode != "isolated"
    ):
        raise SystemExit("context compaction requires --opencode-sandbox and isolated mode")
    if args.atomic_commit_tool and (
        not args.opencode_sandbox
        or args.sandbox_network_mode != "isolated"
        or not args.prompt_only_test_inputs
        or not args.code_only
    ):
        raise SystemExit(
            "atomic commit requires --code-only, --prompt-only-test-inputs, --opencode-sandbox, and isolated mode"
        )
    if args.native_compaction_continue and (
        not args.opencode_sandbox or args.sandbox_network_mode != "isolated"
    ):
        raise SystemExit(
            "--native-compaction-continue requires --opencode-sandbox and isolated mode"
        )
    if args.native_mutation_auto_verify and args.atomic_commit_tool:
        raise SystemExit("native mutation auto-verification is mutually exclusive with atomic commit")
    if args.native_mutation_auto_verify and (
        not args.opencode_sandbox
        or args.sandbox_network_mode != "isolated"
        or not args.prompt_only_test_inputs
        or not args.code_only
    ):
        raise SystemExit(
            "native mutation auto-verification requires --code-only, --prompt-only-test-inputs, "
            "--opencode-sandbox, and isolated mode"
        )
    if args.no_write_rescue_timeout < 0:
        raise SystemExit("--no-write-rescue-timeout must be non-negative")
    if args.no_write_rescue_max_steps < 0:
        raise SystemExit("--no-write-rescue-max-steps must be non-negative")
    challenges = json.loads(args.challenges.read_text())
    solutions = json.loads(args.solutions.read_text())
    items = parse_items(args.items)
    for task_id, test_index in items:
        if task_id not in challenges or not 0 <= test_index < len(solutions.get(task_id) or []):
            raise SystemExit(f"unknown query: {task_id}:{test_index}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.scratch_root.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output.with_suffix(".checkpoint.json")
    records: list[dict[str, Any]] = []
    if checkpoint_path.is_file():
        records = json.loads(checkpoint_path.read_text()).get("records") or []
    grouped_items: dict[str, list[dict[str, Any]]] = {}
    for task_id, test_index in items:
        grouped_items.setdefault(task_id, []).append(
            {"test_index": test_index, "empty_slots": ["attempt_1", "attempt_2"]}
        )
    done = {
        (record["task_id"], int(record["test_index"]))
        for record in records
        if len(challenges[record["task_id"]].get("test", [])) <= 1
        or (
            (record.get("audit") or {}).get("task_grouped")
            and (record.get("audit") or {}).get("shared_solver_across_test_inputs")
        )
    }
    started = time.time()
    for task_id, query_specs in grouped_items.items():
        selected_keys = {(task_id, int(spec["test_index"])) for spec in query_specs}
        if selected_keys.issubset(done):
            continue
        evaluator = evaluate_code_only_task if args.code_only else evaluate_task
        task_records = evaluator(
            task_id,
            challenges[task_id],
            query_specs,
            args=args,
        )
        records = [
            record
            for record in records
            if (record.get("task_id"), int(record.get("test_index", -1))) not in selected_keys
        ]
        records.extend(task_records)
        temporary = checkpoint_path.with_name(checkpoint_path.name + ".tmp")
        temporary.write_text(json.dumps({"records": records}, indent=2))
        os.replace(temporary, checkpoint_path)
        print(
            f"{task_id} complete task_tests={len(challenges[task_id].get('test', []))} "
            f"selected_rows={len(task_records)} "
            f"precommit={'yes' if task_records and task_records[0].get('attempt_2') else 'no'} "
            f"code={'yes' if task_records and task_records[0].get('attempt_1') else 'no'} "
            f"reconcile={task_records[0].get('reconciliation_ran') if task_records else None} "
            f"seconds={task_records[0].get('seconds') if task_records else None}",
            flush=True,
        )

    scored = [score_record(record, solutions[record["task_id"]][int(record["test_index"])]) for record in records]
    summary = {
        "protocol": (
            "opencode-code-only-task-group-v2"
            if args.code_only
            else "direct-precommit-opencode-code-reconcile-task-group-v3"
        ),
        "model": args.model_id,
        "opencode_variant": args.opencode_variant,
        **native_compaction_continue_identity(args),
        "split": "ARC-2 holdout30 selected misses",
        "items": len(scored),
        "query_top1": sum(bool(record.get("top1_correct")) for record in scored),
        "query_top2": sum(bool(record.get("top2_correct")) for record in scored),
        "reconciliations": sum(bool(record.get("reconciliation_ran")) for record in scored),
        "protocol_clean": all(bool((record.get("audit") or {}).get("protocol_clean")) for record in scored),
        "elapsed_s": round(time.time() - started, 2),
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "context_size": args.context_size,
        "output_limit": args.output_limit,
        "stage_timeout": None if getattr(args, "no_task_timeout", False) else args.stage_timeout,
        "precommit_timeout": args.precommit_timeout,
        "recovery_timeout": args.recovery_timeout,
        "final_candidate_timeout": args.final_candidate_timeout,
        "reconcile_timeout": args.reconcile_timeout,
        "reconcile_valid_code_discrepancy": bool(args.reconcile_valid_code_discrepancy),
        "reconcile_after_failed_runtime_recovery": bool(args.reconcile_after_failed_runtime_recovery),
        "solver_tool_first": bool(args.solver_tool_first),
        "structured_synthesis_prompt": bool(args.structured_synthesis_prompt),
        "arc2_agent_skill_version": (ARC2_AGENT_SKILL_VERSION if args.structured_synthesis_prompt else None),
        "arc2_agent_skill_sha256": (ARC2_AGENT_SKILL_SHA256 if args.structured_synthesis_prompt else None),
        "wikiskill_process_addendum_sha256": getattr(args, "wikiskill_process_addendum_sha256", None),
        "detailed_training_feedback": bool(args.detailed_training_feedback),
        "atomic_commit_tool": bool(args.atomic_commit_tool),
        "native_mutation_auto_verify": bool(args.native_mutation_auto_verify),
        "no_write_rescue_timeout": float(args.no_write_rescue_timeout),
        "no_write_rescue_variant": str(args.no_write_rescue_variant),
        "no_write_rescue_max_steps": int(args.no_write_rescue_max_steps),
        "no_write_rescue_disable_thinking": bool(getattr(args, "no_write_rescue_disable_thinking", False)),
        **_terminal_artifact_recovery_settings(args),
        "raw_tool_recovery_rounds": int(args.raw_tool_recovery_rounds),
        "max_agent_steps": int(args.max_agent_steps),
        "max_unmodified_solver_steps": int(args.max_unmodified_solver_steps),
        "stop_on_training_pass": bool(getattr(args, "stop_on_training_pass", False)),
        "precommit_unrestricted_reasoning": bool(args.precommit_unrestricted_reasoning),
        "precommit_format_repair": bool(args.precommit_format_repair),
        "precommit_reasoning_budget": args.precommit_reasoning_budget,
        "sandboxed": bool(args.opencode_sandbox),
        "sandbox_network_mode": args.sandbox_network_mode,
        "context_compaction_threshold_chars": int(args.context_compaction_threshold_chars),
        "context_compaction_tail_chars": int(args.context_compaction_tail_chars),
    }
    payload = {"summary": summary, "records": scored}
    args.output.write_text(json.dumps(payload, indent=2))
    from qwen38_arc_session_report import write_report

    paths = write_report(
        payload,
        challenges=challenges,
        solutions=solutions,
        output_json=args.output,
        source=str(args.output),
    )
    print(json.dumps(summary, indent=2), flush=True)
    for name, path in paths.items():
        print(f"wrote {name}: {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
