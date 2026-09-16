#!/usr/bin/env python3
"""Derive the multi-test-first submission notebook from the audited v4 ensemble."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notebooks/arc2026-nvarc93k-nvfp4-opencode-residual-20260914.ipynb"
SOURCE_SHA256 = "92965e78820e0b333f08917fd13ba3825acd8fe1b9ede6637f0936870e6db9ae"
OUTPUT = ROOT / "notebooks/arc2026-nvarc93k-nvfp4-opencode-multitest-first-20260915.ipynb"
DIST_DIR = ROOT / "dist/kaggle-kernels/nvarc93k-nvfp4-opencode-multi-test-first-20260915"
DIST_OUTPUT = DIST_DIR / OUTPUT.name
RUN_ID = "nvarc93k_nvfp4_opencode_multitest_first_20260915"
HIDDEN_MAX_SECONDS = 11 * 3600 + 45 * 60


def _text(cell: dict) -> str:
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else str(source)


def _set_text(cell: dict, source: str) -> None:
    cell["source"] = source.splitlines(keepends=True)
    if cell.get("cell_type") == "code":
        cell["execution_count"] = None
        cell["outputs"] = []


def _dedent(lines: list[str], spaces: int = 4) -> list[str]:
    prefix = " " * spaces
    return [l[spaces:] if l.startswith(prefix) else l for l in lines]


def _literal_assignment(source: str, name: str) -> tuple[dict, ast.Assign]:
    tree = ast.parse(source)
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == name
        ):
            value = ast.literal_eval(node.value)
            if not isinstance(value, dict):
                raise TypeError(f"{name} must be a dictionary")
            return value, node
    raise ValueError(f"missing assignment: {name}")


def _replace_assignment(source: str, name: str, value: dict) -> str:
    _old, node = _literal_assignment(source, name)
    lines = source.splitlines(keepends=True)
    replacement = f"{name} = {value!r}\n"
    lines[node.lineno - 1 : node.end_lineno] = [replacement]
    return "".join(lines)


def build_notebook() -> dict:
    raw = SOURCE.read_bytes()
    observed = hashlib.sha256(raw).hexdigest()
    if observed != SOURCE_SHA256:
        raise RuntimeError(f"audited source notebook changed: {observed}")
    notebook = copy.deepcopy(json.loads(raw))

    # Cell 0: intro description
    intro = _text(notebook["cells"][0])
    intro += (
        "\n\n## Multi-test-first unattempted residual policy\n\n"
        "The ensemble allocates a 6h15m outer budget to the NVARC primary phase "
        "(TOTAL_RUN_SECONDS = 22,500s) and reserves 5h45m for the OpenCode residual phase. "
        "The OpenCode phase runs on 4x L4 GPUs using vLLM with TP=4 and concurrency=16. "
        "It prioritizes tasks with more than one test item that were not attempted by NVARC "
        "(descending test count: 3+, then 2), followed by unattempted single-test tasks, "
        "and finally any NVARC hole tasks, while preserving all valid NVARC predictions. "
        "Completed worker slots continuously admit the next task on a shared 11h45m clock. "
        "In visible execution (not is_rerun()), a brief 1-train/1-inf augmentation preflight "
        "runs on the 4 evaluation tasks, followed by OpenCode vLLM TP=4 solving the missing slots.\n"
    )
    _set_text(notebook["cells"][0], intro)

    # Cell 2: Unconditional early clock startup
    cell2_lines = _text(notebook["cells"][2]).splitlines(keepends=True)
    if "if os.getenv(\"KAGGLE_IS_COMPETITION_RERUN\"):" not in cell2_lines[8]:
        raise RuntimeError("Cell 2 early clock structure changed")
    new_cell2_lines = cell2_lines[:8] + _dedent(cell2_lines[9:35])
    _set_text(notebook["cells"][2], "".join(new_cell2_lines))

    # Cell 3: settings.py with 6h15m / 5h45m split and dual 1-aug/32-aug settings
    cell3 = _text(notebook["cells"][3])
    old_time = (
        "NUM_GPUS = 4  # Kaggle L4 x4\n"
        "TOTAL_RUN_SECONDS = 12 * 3600\n"
        "TIMEOUT_SAFETY_SECONDS = 10 * 60"
    )
    new_time = (
        "def is_rerun() -> bool:\n"
        "    return bool(os.getenv(\"KAGGLE_IS_COMPETITION_RERUN\"))\n\n"
        "NUM_GPUS = 4  # Kaggle L4 x4\n"
        "ENSEMBLE_TOTAL_SECONDS = 12 * 3600\n"
        "ENSEMBLE_OPENCODE_RESERVE_SECONDS = 5 * 3600 + 45 * 60\n"
        "TOTAL_RUN_SECONDS = ENSEMBLE_TOTAL_SECONDS - ENSEMBLE_OPENCODE_RESERVE_SECONDS\n"
        "TIMEOUT_SAFETY_SECONDS = 10 * 60"
    )
    if cell3.count(old_time) != 1:
        raise RuntimeError("settings.py time block changed")
    cell3 = cell3.replace(old_time, new_time, 1)

    old_aug = (
        "TRAIN_AUG_PERMUTE_N = 4\n"
        "TRAIN_AUG_EXACT_COUNT: Optional[int] = None\n"
    )
    new_aug = (
        "TRAIN_AUG_PERMUTE_N = 4\n"
        "TRAIN_AUG_EXACT_COUNT: Optional[int] = None if is_rerun() else 1\n"
    )
    if cell3.count(old_aug) != 1:
        raise RuntimeError("settings.py train aug block changed")
    cell3 = cell3.replace(old_aug, new_aug, 1)

    old_inf = (
        "INFERENCE_AUG_PERMUTE_N = 2\n"
        "INFERENCE_AUG_EXACT_COUNT: Optional[int] = None\n"
    )
    new_inf = (
        "INFERENCE_AUG_PERMUTE_N = 2\n"
        "INFERENCE_AUG_EXACT_COUNT: Optional[int] = None if is_rerun() else 1\n"
    )
    if cell3.count(old_inf) != 1:
        raise RuntimeError("settings.py inference aug block changed")
    cell3 = cell3.replace(old_inf, new_inf, 1)

    old_resc = (
        "RESCORE_AUG_PERMUTE_N = 2\n"
        "RESCORE_AUG_EXACT_COUNT: Optional[int] = None\n"
    )
    new_resc = (
        "RESCORE_AUG_PERMUTE_N = 2\n"
        "RESCORE_AUG_EXACT_COUNT: Optional[int] = None if is_rerun() else 1\n"
    )
    if cell3.count(old_resc) != 1:
        raise RuntimeError("settings.py rescore aug block changed")
    cell3 = cell3.replace(old_resc, new_resc, 1)
    _set_text(notebook["cells"][3], cell3)

    settings_code = cell3.split("\n", 1)[1]
    settings_hash_raw = hashlib.sha256(settings_code.encode()).hexdigest()
    settings_hash_nl = hashlib.sha256((settings_code.rstrip("\n") + "\n").encode()).hexdigest()
    cell3_hash = hashlib.sha256(cell3.encode()).hexdigest()

    # Cell 11: settings gate and unified runtime clock setup (no dummy runner)
    guard = _text(notebook["cells"][11])
    old_hashes = "'settings.py': ['ab9b7303d9504034bf95158c283aa3328612cc02649083dd4ab2198194933f3f', 'f7af41f97cc73a8c14d24c22374ce7c5257af929a6e5ce361428ab006376e5dc']"
    new_hashes = (
        f"'settings.py': ['ab9b7303d9504034bf95158c283aa3328612cc02649083dd4ab2198194933f3f', "
        f"'f7af41f97cc73a8c14d24c22374ce7c5257af929a6e5ce361428ab006376e5dc', "
        f"'{settings_hash_nl}', '{settings_hash_raw}']"
    )
    if guard.count(old_hashes) != 1:
        raise RuntimeError("expected runtime hashes for settings.py changed")
    guard = guard.replace(old_hashes, new_hashes, 1)

    old_expected_settings = (
        "expected_primary_settings = {'NUM_GPUS': 4, 'TOTAL_RUN_SECONDS': 43200, "
        "'TIMEOUT_SAFETY_SECONDS': 600, 'MIN_SECONDS_TO_START_GROUP': 120, "
        "'MAX_SECONDS_PER_KEY': 1320, 'MAX_SECONDS_PER_GROUP': None, 'GROUP_SIZE': 1, "
        "'TTT_GROUP_SIZE': 1, 'INFERENCE_GROUP_SIZE': 1, 'MAX_SEQ_LENGTH': 8192, "
        "'N_GUESSES': 2, 'TRAIN_AUG_PERMUTE_N': 4, 'TRAIN_AUG_EXACT_COUNT': None, "
        "'TRAIN_AUG_COUNT': 32, 'INFERENCE_AUG_PERMUTE_N': 2, "
        "'INFERENCE_AUG_EXACT_COUNT': None, 'INFERENCE_AUG_COUNT': 16, "
        "'INFERENCE_PROMPTS_PER_BASE_BATCH': 4, 'RESCORE_AUG_PERMUTE_N': 2, "
        "'RESCORE_AUG_EXACT_COUNT': None, 'RESCORE_AUG_COUNT': 16, "
        "'KGMON_RESCORING_MODE': 'both', 'RESCORE_BATCH_SIZE': 4, "
        "'SELECTION_ALGORITHM': 'score_kgmon'}"
    )
    new_expected_settings = (
        "expected_primary_settings = (\n"
        "    {'NUM_GPUS': 4, 'TOTAL_RUN_SECONDS': 22500, 'TIMEOUT_SAFETY_SECONDS': 600, "
        "'MIN_SECONDS_TO_START_GROUP': 120, 'MAX_SECONDS_PER_KEY': 1320, "
        "'MAX_SECONDS_PER_GROUP': None, 'GROUP_SIZE': 1, 'TTT_GROUP_SIZE': 1, "
        "'INFERENCE_GROUP_SIZE': 1, 'MAX_SEQ_LENGTH': 8192, 'N_GUESSES': 2, "
        "'TRAIN_AUG_PERMUTE_N': 4, 'TRAIN_AUG_EXACT_COUNT': None, 'TRAIN_AUG_COUNT': 32, "
        "'INFERENCE_AUG_PERMUTE_N': 2, 'INFERENCE_AUG_EXACT_COUNT': None, "
        "'INFERENCE_AUG_COUNT': 16, 'INFERENCE_PROMPTS_PER_BASE_BATCH': 4, "
        "'RESCORE_AUG_PERMUTE_N': 2, 'RESCORE_AUG_EXACT_COUNT': None, "
        "'RESCORE_AUG_COUNT': 16, 'KGMON_RESCORING_MODE': 'both', "
        "'RESCORE_BATCH_SIZE': 4, 'SELECTION_ALGORITHM': 'score_kgmon'}\n"
        "    if CFG.is_rerun()\n"
        "    else {'NUM_GPUS': 4, 'TOTAL_RUN_SECONDS': 22500, 'TIMEOUT_SAFETY_SECONDS': 600, "
        "'MIN_SECONDS_TO_START_GROUP': 120, 'MAX_SECONDS_PER_KEY': 1320, "
        "'MAX_SECONDS_PER_GROUP': None, 'GROUP_SIZE': 1, 'TTT_GROUP_SIZE': 1, "
        "'INFERENCE_GROUP_SIZE': 1, 'MAX_SEQ_LENGTH': 8192, 'N_GUESSES': 2, "
        "'TRAIN_AUG_PERMUTE_N': 4, 'TRAIN_AUG_EXACT_COUNT': 1, 'TRAIN_AUG_COUNT': 1, "
        "'INFERENCE_AUG_PERMUTE_N': 2, 'INFERENCE_AUG_EXACT_COUNT': 1, "
        "'INFERENCE_AUG_COUNT': 1, 'INFERENCE_PROMPTS_PER_BASE_BATCH': 4, "
        "'RESCORE_AUG_PERMUTE_N': 2, 'RESCORE_AUG_EXACT_COUNT': 1, "
        "'RESCORE_AUG_COUNT': 1, 'KGMON_RESCORING_MODE': 'both', "
        "'RESCORE_BATCH_SIZE': 4, 'SELECTION_ALGORITHM': 'score_kgmon'}\n"
        ")"
    )
    if guard.count(old_expected_settings) != 1:
        raise RuntimeError("expected primary settings block changed")
    guard = guard.replace(old_expected_settings, new_expected_settings, 1)

    old_guard_tail = (
        "if CFG.is_rerun():\n"
        "    if not Path(CFG.MODEL_PATH).is_dir():\n"
        "        raise RuntimeError(f\"canonical NVARC model mount is missing: {CFG.MODEL_PATH}\")\n"
        "    clock_path = Path(\"/kaggle/working/nvarc_opencode_clock.json\")\n"
        "    if not clock_path.is_file():\n"
        "        raise RuntimeError(\"shared deadline receipt is missing; refusing to start primary\")\n"
        "    try:\n"
        "        clock = json.loads(clock_path.read_text())\n"
        "    except (OSError, json.JSONDecodeError) as exc:\n"
        "        raise RuntimeError(\"shared deadline receipt is unreadable\") from exc\n"
        "    if (\n"
        "        not isinstance(clock, dict)\n"
        "        or int(clock.get(\"total_seconds\", -1)) != 12 * 3600\n"
        "        or float(clock.get(\"hard_stop\", 0)) <= float(clock.get(\"start\", 0))\n"
        "        or clock.get(\"deadline_started_in_first_execution_cell\") is not True\n"
        "    ):\n"
        "        raise RuntimeError(\"shared deadline receipt was not started by the first execution cell\")\n"
        "    clock.update(\n"
        "        {\n"
        "            \"format_version\": 2,\n"
        "            \"historical_scored_source_notebook_sha256\": '8b06c5ab5626c93345f58f972d06493fb3c95db0725f23a7f2b5949bf5cf22a8',\n"
        "            \"normalized_settings_cell_sha256\": 'df364fc5e0394b213d384143e768cfbe351909a3de12bb02ff4776ab986d198b',\n"
        "            \"resolved_primary_settings\": resolved_primary_settings,\n"
        "            \"resolved_primary_settings_sha256\": resolved_primary_settings_sha256,\n"
        "            \"canonical_primary_runtime_file_sha256\": observed_runtime_hashes,\n"
        "            \"fallback_source_sha256\": {'src/modules/nvarc_opencode_ensemble.py': '11e5e2946638e3d3d362dd8d7f52dd072ea13c0ee237a9cdcb261a1a8cf962c7', 'src/modules/opencode_arc_runner.py': '916a116af604907e8bbda027daa9cc1aac827c16c01b64786955e9d7e1fa4291', 'src/modules/arc_tools.py': '59e1a4d3fbf8ea7f7c0afc4f8015281f55d79d3eaa1411f9354c33d8d73001a3', 'scripts/arc_eval_parse.py': '95ffd37dc837639d8125bfd2c73a52fd46f9a1ee74217ffb5ee591c6883de3f0', 'scripts/eval_opencode_precommit_reconcile_arc2.py': 'd9d606e0d49791d85bc005226641e7c02cdef70c1d042d89e875d02bae333b08', 'scripts/run_nvarc_opencode_fallback.py': '79dbbdb704731f9ed9c63f19faf225269bf1aa4720422ed7f3e4fca5d842263b'},\n"
        "            \"policy\": \"scored-equivalent-primary-then-residual-time-holes-only\",\n"
        "        }\n"
        "    )\n"
        "    temporary = clock_path.with_name(clock_path.name + \".tmp\")\n"
        "    temporary.write_text(json.dumps(clock, sort_keys=True) + \"\\n\")\n"
        "    temporary.replace(clock_path)\n"
        "    print(\"Canonical NVARC primary clock:\", json.dumps(clock, sort_keys=True))\n"
        "else:\n"
        "    Path(\"run_all.py\").write_text('from __future__ import annotations\\n\\nimport json\\nfrom pathlib import Path\\n\\nimport settings as CFG\\n\\n\\ndef main() -> None:\\n    challenges = json.loads(Path(\"/kaggle/input/arc-prize-2026-arc-agi-2/arc-agi_evaluation_challenges.json\").read_text())\\n    submission = {\\n        str(task_id): [\\n            {\"attempt_1\": [[0]], \"attempt_2\": [[0]]}\\n            for _query in task.get(\"test\", [])\\n        ]\\n        for task_id, task in challenges.items()\\n    }\\n    output = Path(CFG.SUBMISSION_PATH)\\n    temporary = output.with_name(output.name + \".tmp\")\\n    temporary.write_text(json.dumps(submission) + \"\\\\n\")\\n    temporary.replace(output)\\n    print(\\n        \"VISIBLE_FAST_COMPLETE: wrote structural output without starting \"\\n        \"NVARC or OpenCode; hidden competition reruns use the scored-equivalent primary\",\\n        \"tasks=\", len(submission),\\n    )\\n\\n\\nif __name__ == \"__main__\":\\n    main()\\n')\n"
        "    print(\"Installed visible-only quota-saving runner; hidden primary is unchanged\")"
    )
    new_guard_tail = (
        "if not Path(CFG.MODEL_PATH).is_dir():\n"
        "    raise RuntimeError(f\"canonical NVARC model mount is missing: {CFG.MODEL_PATH}\")\n"
        "clock_path = Path(\"/kaggle/working/nvarc_opencode_clock.json\")\n"
        "if not clock_path.is_file():\n"
        "    raise RuntimeError(\"shared deadline receipt is missing; refusing to start primary\")\n"
        "try:\n"
        "    clock = json.loads(clock_path.read_text())\n"
        "except (OSError, json.JSONDecodeError) as exc:\n"
        "    raise RuntimeError(\"shared deadline receipt is unreadable\") from exc\n"
        "if (\n"
        "    not isinstance(clock, dict)\n"
        "    or int(clock.get(\"total_seconds\", -1)) != 12 * 3600\n"
        "    or float(clock.get(\"hard_stop\", 0)) <= float(clock.get(\"start\", 0))\n"
        "    or clock.get(\"deadline_started_in_first_execution_cell\") is not True\n"
        "):\n"
        "    raise RuntimeError(\"shared deadline receipt was not started by the first execution cell\")\n"
        "clock.update(\n"
        "    {\n"
        "        \"format_version\": 2,\n"
        "        \"historical_scored_source_notebook_sha256\": '8b06c5ab5626c93345f58f972d06493fb3c95db0725f23a7f2b5949bf5cf22a8',\n"
        f"        \"normalized_settings_cell_sha256\": {cell3_hash!r},\n"
        "        \"resolved_primary_settings\": resolved_primary_settings,\n"
        "        \"resolved_primary_settings_sha256\": resolved_primary_settings_sha256,\n"
        "        \"canonical_primary_runtime_file_sha256\": observed_runtime_hashes,\n"
        "        \"fallback_source_sha256\": {'src/modules/nvarc_opencode_ensemble.py': '11e5e2946638e3d3d362dd8d7f52dd072ea13c0ee237a9cdcb261a1a8cf962c7', 'src/modules/opencode_arc_runner.py': '916a116af604907e8bbda027daa9cc1aac827c16c01b64786955e9d7e1fa4291', 'src/modules/arc_tools.py': '59e1a4d3fbf8ea7f7c0afc4f8015281f55d79d3eaa1411f9354c33d8d73001a3', 'scripts/arc_eval_parse.py': '95ffd37dc837639d8125bfd2c73a52fd46f9a1ee74217ffb5ee591c6883de3f0', 'scripts/eval_opencode_precommit_reconcile_arc2.py': 'd9d606e0d49791d85bc005226641e7c02cdef70c1d042d89e875d02bae333b08', 'scripts/run_nvarc_opencode_fallback.py': '79dbbdb704731f9ed9c63f19faf225269bf1aa4720422ed7f3e4fca5d842263b'},\n"
        "        \"policy\": \"scored-equivalent-primary-then-residual-time-holes-only\",\n"
        "    }\n"
        ")\n"
        "temporary = clock_path.with_name(clock_path.name + \".tmp\")\n"
        "temporary.write_text(json.dumps(clock, sort_keys=True) + \"\\n\")\n"
        "temporary.replace(clock_path)\n"
        "print(\"Canonical NVARC primary clock:\", json.dumps(clock, sort_keys=True))"
    )
    if guard.count(old_guard_tail) != 1:
        raise RuntimeError("old guard tail block changed")
    guard = guard.replace(old_guard_tail, new_guard_tail, 1)
    _set_text(notebook["cells"][11], guard)

    # Cell 12: Unified execution and receipt generation (unconditional)
    cell12_lines = _text(notebook["cells"][12]).splitlines(keepends=True)
    if "if not CFG.is_rerun():" not in cell12_lines[108]:
        raise RuntimeError("Cell 12 runner structure changed")
    new_cell12_lines = cell12_lines[:108] + _dedent(cell12_lines[112:])
    _set_text(notebook["cells"][12], "".join(new_cell12_lines))

    # Cell 13: Unconditional canonical receipt generation
    cell13_lines = _text(notebook["cells"][13]).splitlines(keepends=True)
    if "if CFG.is_rerun():" not in cell13_lines[94]:
        raise RuntimeError("Cell 13 structure changed")
    new_cell13_lines = cell13_lines[:94] + _dedent(cell13_lines[95:])
    _set_text(notebook["cells"][13], "".join(new_cell13_lines))

    # Cell 15: Unconditional handoff creation
    cell15_lines = _text(notebook["cells"][15]).splitlines(keepends=True)
    if "if CFG.is_rerun():" not in cell15_lines[2]:
        raise RuntimeError("Cell 15 structure changed")
    new_cell15_lines = [cell15_lines[0]] + _dedent(cell15_lines[3:])
    _set_text(notebook["cells"][15], "".join(new_cell15_lines))

    # Cell 16: Unconditional handoff validation with allowed-tasks filter
    cell16_lines = _text(notebook["cells"][16]).splitlines(keepends=True)
    if "if CFG.is_rerun():" not in cell16_lines[6]:
        raise RuntimeError("Cell 16 structure changed")
    dedented_c16 = _dedent(cell16_lines[7:])
    c16_text = "".join(cell16_lines[:6] + dedented_c16)
    old_job_match = (
        "    if task_has_hole:\n"
        "        expected_job_ids.add(task_id)\n"
        "observed_job_ids = ["
    )
    new_job_match = (
        "    if task_has_hole:\n"
        "        expected_job_ids.add(task_id)\n"
        "allowed = None if CFG.is_rerun() else getattr(CFG, \"EVAL_ONLY_KEYS\", None)\n"
        "if allowed is not None:\n"
        "    expected_job_ids &= set(allowed)\n"
        "observed_job_ids = ["
    )
    if c16_text.count(old_job_match) != 1:
        raise RuntimeError("Cell 16 job-matching block changed")
    c16_text = c16_text.replace(old_job_match, new_job_match, 1)
    _set_text(notebook["cells"][16], c16_text)

    # Cell 17: OpenCode metadata, unattempted multi-test order, and public smoke test execution
    runtime = _text(notebook["cells"][17])
    constants, _node = _literal_assignment(runtime, "CONSTANTS")
    metadata = constants["METADATA"]
    metadata["run_id"] = RUN_ID
    metadata["hidden_max_seconds"] = float(HIDDEN_MAX_SECONDS)
    metadata["submission_policy"] = (
        "nvarc-primary-holes-only-opencode-unattempted-multi-test-descending-continuous-admission"
    )
    metadata["task_order_policy"] = {
        "primary": "unattempted multi-test tasks first (3+ then 2), then unattempted single-test, then attempted holes",
        "buckets": "unattempted multi-test (3+, 2) -> unattempted single-test (1) -> attempted multi-test holes -> attempted single-test holes",
        "within_bucket": "original audited NVARC hole-plan order",
        "query_labels_read": False,
        "scores_read": False,
    }
    runtime = _replace_assignment(runtime, "CONSTANTS", constants)

    old_clock_read = (
        "HIDDEN_RERUN = os.getenv(\"KAGGLE_IS_COMPETITION_RERUN\", \"\").strip().lower() in {\"1\", \"true\", \"yes\", \"on\"}\n"
        "if HIDDEN_RERUN:\n"
        "    _shared_clock_path = Path(\"/kaggle/working/nvarc_opencode_clock.json\")\n"
        "    if not _shared_clock_path.is_file():\n"
        "        raise RuntimeError(\"NVARC shared competition clock is missing\")\n"
        "    _shared_clock = json.loads(_shared_clock_path.read_text())\n"
        "    STARTED = float(_shared_clock[\"start\"])\n"
        "else:\n"
        "    STARTED = time.time()"
    )
    new_clock_read = (
        "HIDDEN_RERUN = os.getenv(\"KAGGLE_IS_COMPETITION_RERUN\", \"\").strip().lower() in {\"1\", \"true\", \"yes\", \"on\"}\n"
        "_shared_clock_path = Path(\"/kaggle/working/nvarc_opencode_clock.json\")\n"
        "if _shared_clock_path.is_file():\n"
        "    _shared_clock = json.loads(_shared_clock_path.read_text())\n"
        "    STARTED = float(_shared_clock[\"start\"])\n"
        "else:\n"
        "    STARTED = time.time()"
    )
    if runtime.count(old_clock_read) != 1:
        raise RuntimeError("clock read block changed")
    runtime = runtime.replace(old_clock_read, new_clock_read, 1)

    old_early_return = (
        "        challenge_path = _competition_file(HIDDEN_RERUN)\n"
        "        challenges = _load_challenges(challenge_path)\n"
        "        if not HIDDEN_RERUN:\n"
        "            STATE[\"status\"] = \"visible_structural_preflight_only\"\n"
        "            STATE[\"competition\"] = {\n"
        "                \"mode\": \"visible_evaluation_full\",\n"
        "                \"path\": str(challenge_path),\n"
        "                \"sha256\": digest(challenge_path),\n"
        "                \"task_count\": len(challenges),\n"
        "                \"query_labels_read\": False,\n"
        "            }\n"
        "            return\n\n"
        "        primary_path = Path(\"/kaggle/working/nvarc_submission.json\")"
    )
    new_early_return = (
        "        challenge_path = _competition_file(HIDDEN_RERUN)\n"
        "        challenges = _load_challenges(challenge_path)\n\n"
        "        primary_path = Path(\"/kaggle/working/nvarc_submission.json\")"
    )
    if runtime.count(old_early_return) != 1:
        raise RuntimeError("early return block changed")
    runtime = runtime.replace(old_early_return, new_early_return, 1)

    old_comp_receipt = (
        "        STATE[\"competition\"] = {\n"
        "            \"mode\": \"hidden_test\",\n"
    )
    new_comp_receipt = (
        "        STATE[\"competition\"] = {\n"
        "            \"mode\": \"hidden_test\" if HIDDEN_RERUN else \"visible_evaluation_full\",\n"
    )
    if runtime.count(old_comp_receipt) != 1:
        raise RuntimeError("competition receipt block changed")
    runtime = runtime.replace(old_comp_receipt, new_comp_receipt, 1)

    old_order = """        random.Random(20260909).shuffle(hole_ids)
        ordered_ids = hole_ids + [task_id for task_id in sorted(challenges) if task_id not in set(hole_ids)]"""
    new_order = """        original_hole_order = {task_id: index for index, task_id in enumerate(hole_ids)}

        def is_unattempted(task_id):
            task_rows = slot_payload.get("slots", {}).get(task_id, [])
            if not task_rows:
                return True
            return all(
                len(row.get("kept", [])) == 0
                and all(row.get(att, {}).get("occurrences", 0) == 0 for att in ("attempt_1", "attempt_2"))
                for row in task_rows
                if isinstance(row, dict)
            )

        def task_priority_key(task_id):
            unattempted = is_unattempted(task_id)
            num_tests = len(challenges[task_id].get("test", []))
            if unattempted and num_tests > 1:
                tier = 0
            elif unattempted:
                tier = 1
            elif num_tests > 1:
                tier = 2
            else:
                tier = 3
            return (
                tier,
                -num_tests,
                original_hole_order[task_id],
                task_id,
            )

        hole_ids = sorted(hole_ids, key=task_priority_key)
        ordered_ids = hole_ids + [task_id for task_id in sorted(challenges) if task_id not in set(hole_ids)]"""
    if runtime.count(old_order) != 1:
        raise RuntimeError("hidden task-order block changed")
    runtime = runtime.replace(old_order, new_order, 1)

    old_selection = '"selection": "explicit NVARC hole tasks only; shuffled with Python Random seed 20260909",\n            "task_order_seed": 20260909,'
    new_selection = '"selection": "unattempted multi-test tasks first (3+ then 2), then unattempted single-test, then attempted holes, preserving stable plan order within each bucket",\n            "task_order_seed": None,\n            "task_order_policy": "unattempted-multi-test-count-descending",'
    if runtime.count(old_selection) != 1:
        raise RuntimeError("hidden task-order receipt changed")
    runtime = runtime.replace(old_selection, new_selection, 1)

    old_res_check1 = (
        "        if remaining() < 4200:\n"
        "            STATE[\"status\"] = \"insufficient_residual_time_before_server_start\""
    )
    new_res_check1 = (
        "        residual_threshold = 4200 if HIDDEN_RERUN else 180\n"
        "        if remaining() < residual_threshold:\n"
        "            STATE[\"status\"] = \"insufficient_residual_time_before_server_start\""
    )
    if runtime.count(old_res_check1) != 1:
        raise RuntimeError("residual threshold 1 changed")
    runtime = runtime.replace(old_res_check1, new_res_check1, 1)

    old_res_check2 = (
        "        if remaining() < 4200:\n"
        "            STATE[\"status\"] = \"insufficient_residual_time_after_server_ready\""
    )
    new_res_check2 = (
        "        if remaining() < residual_threshold:\n"
        "            STATE[\"status\"] = \"insufficient_residual_time_after_server_ready\""
    )
    if runtime.count(old_res_check2) != 1:
        raise RuntimeError("residual threshold 2 changed")
    runtime = runtime.replace(old_res_check2, new_res_check2, 1)

    _set_text(notebook["cells"][17], runtime)

    kaggle = notebook.setdefault("metadata", {}).setdefault("kaggle", {})
    kaggle["accelerator"] = "nvidiaL4"
    kaggle["isInternetEnabled"] = False
    return notebook


def main() -> None:
    notebook = build_notebook()
    payload = json.dumps(notebook, indent=1) + "\n"
    OUTPUT.write_text(payload)
    if DIST_DIR.is_dir():
        DIST_OUTPUT.write_text(payload)
    print(f"Generated {OUTPUT} (sha256={hashlib.sha256(payload.encode()).hexdigest()})")
    if DIST_DIR.is_dir():
        print(f"Synced {DIST_OUTPUT}")


if __name__ == "__main__":
    main()
