#!/usr/bin/env python3
"""Build a minimally corrected successor to the standalone v20 notebook.

The base notebook is loaded from the immutable ``b0a0b51`` git object rather
than from today's moving generator. Only the operational corrections listed
in ``CORRECTION_DELTA`` are applied. This builder never pushes or submits.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BASELINE_COMMIT = "b0a0b51"
BASELINE_NOTEBOOK_PATH = "notebooks/arc2026-opencode-qwen38-l4x4-standalone-kaggle.ipynb"
BASELINE_NOTEBOOK_SHA256 = (
    "9849c58654790413314cea458df1fdc200fd63aecf4e37e12f077e4dbe2ce27c"
)
OUTPUT_NOTEBOOK = (
    ROOT / "notebooks/arc2026-opencode-qwen38-l4x4-standalone-v20-recovery-kaggle.ipynb"
)

# The test suite treats this as the complete semantic delta from v20. A new
# model, serving topology, or solver policy requires an explicit update here.
CORRECTION_DELTA = (
    "explicit KAGGLE_IS_COMPETITION_RERUN logging and normalized mode",
    "health plus /v1/models alias readiness gate",
    "bounded cleanup of partially started servers on readiness failure",
    "FINAL_BUFFER_SECONDS alias and consistency assertion",
    "explicit matching xhigh effort in server and fallback commands",
    "preserve and announce v20 per-item atomic submission checkpointing",
)

V20_RECEIPT = {
    "git_commit": BASELINE_COMMIT,
    "notebook_sha256": BASELINE_NOTEBOOK_SHA256,
    "topology": "four-independent-l4-q4-k-xl-llama.cpp-one-slot-each",
    "authoritative_result": "5.00 hidden rerun for the exact v20 artifact",
}


def _lines(source: str) -> list[str]:
    """Match the baseline notebook's source-list representation exactly."""
    return source.splitlines(keepends=True) if source.endswith("\n") else [
        line + "\n" for line in source.splitlines()
    ]


def _code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(source),
    }


def _with_cell_ids(cells: list[dict]) -> list[dict]:
    """Use the same deterministic nbformat-v4 IDs as the baseline builder."""
    for index, cell in enumerate(cells):
        source = "".join(cell.get("source", []))
        identity = f"{index}\0{cell['cell_type']}\0{source}"
        digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
        cell["id"] = f"arc-{index:02d}-{digest}"
    return cells

INTRO = f"""# ARC Prize 2026 — standalone OpenCode Qwen3.8 v20 recovery

This notebook is a minimally corrected successor to the exact standalone v20
artifact from `{BASELINE_COMMIT}` (baseline notebook SHA-256
`{BASELINE_NOTEBOOK_SHA256}`). It retains the measured four-independent-L4
Qwen3.8-27B UD-Q4_K_XL llama.cpp topology: one server and one 65K context per
L4, one task per server, and one shared transform(grid) per task. The exact v20
hidden rerun scored 5.00; that result is not attributed to this successor.

The only changes are operational: explicit competition-rerun logging, strict
server readiness/model-alias gates, cleanup on bounded startup failure,
consistent final-buffer and xhigh-effort propagation, and preservation of the
baseline runner's atomic submission checkpoint after every completed task.
No progressive views, FP8/TP2x2 serving, early-stop solver policy, MTP policy,
prompt-delivery change, or other speculative solver behavior is introduced.
The notebook remains offline and uses the v20 label-safe task protocol.

Prepared for inspection only; this artifact is not pushed or submitted.
"""

SETTINGS = r'''%%writefile settings.py
"""Single user-editable settings cell for the standalone v20 recovery."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

# Immutable v20 receipt. The generated notebook is a corrected successor, not
# a byte-identical replacement for the baseline artifact.
V20_BASELINE_GIT_COMMIT = "b0a0b51"
V20_BASELINE_NOTEBOOK_SHA256 = (
    "9849c58654790413314cea458df1fdc200fd63aecf4e37e12f077e4dbe2ce27c"
)
V20_BASELINE_TOPOLOGY = "four-independent-l4-q4-k-xl-llama.cpp-one-slot-each"
CORRECTION_PROFILE = "v20-recovery-readiness-buffer-reasoning-checkpoint-v1"

# -----------------------------------------------------------------------------
# Kaggle execution and visible smoke behavior
# -----------------------------------------------------------------------------
NUM_GPUS = 4
TOTAL_RUN_SECONDS = 12 * 3600
FINAL_BUFFER_SECONDS = 10 * 60
# The historical runtime reads the ENSEMBLE_ name. Keep one source of truth so
# changing FINAL_BUFFER_SECONDS cannot silently leave a 600-second default.
ENSEMBLE_FINAL_BUFFER_SECONDS = FINAL_BUFFER_SECONDS
if int(ENSEMBLE_FINAL_BUFFER_SECONDS) != int(FINAL_BUFFER_SECONDS):
    raise RuntimeError("FINAL_BUFFER_SECONDS and ENSEMBLE_FINAL_BUFFER_SECONDS differ")

# Fixed label-free development panel; ignored on a competition rerun.
EVAL_ONLY_KEYS = [
    "16b78196", "16de56c4", "247ef758", "36a08778", "3dc255db",
    "409aa875", "4a21e3da", "4c416de3", "62593bfd", "7b3084d4",
    "9385bd28", "abc82100", "c7f57c3e", "d35bdbdc", "f560132c",
]

COMPETITION_DIR = "/kaggle/input/competitions/arc-prize-2026-arc-agi-2"
TEST_CHALLENGES_PATH = f"{COMPETITION_DIR}/arc-agi_test_challenges.json"
EVALUATION_CHALLENGES_PATH = f"{COMPETITION_DIR}/arc-agi_evaluation_challenges.json"
OUTPUT_DIR = "/kaggle/working/opencode_outputs"
SUBMISSION_PATH = "/kaggle/working/submission.json"
OPENCODE_CLOCK_PATH = "/kaggle/working/opencode_clock.json"

# -----------------------------------------------------------------------------
# Exact v20 serving and solver settings
# -----------------------------------------------------------------------------
ENSEMBLE_OPENCODE_MODEL_ID = "qwen3.8-27b-ud-q4-k-xl"
ENSEMBLE_OPENCODE_SERVER_COUNT = 4
ENSEMBLE_OPENCODE_CONCURRENCY = 4
ENSEMBLE_OPENCODE_REQUIRE_L4X4 = True
ENSEMBLE_OPENCODE_JOB_ORDER = "visible-sjf"
ENSEMBLE_OPENCODE_AIRV_MODE = "single"
ENSEMBLE_OPENCODE_CONTEXT_SIZE = 65536
ENSEMBLE_OPENCODE_OUTPUT_LIMIT = 32768
ENSEMBLE_OPENCODE_STAGE_TIMEOUT = 14400
ENSEMBLE_OPENCODE_PRECOMMIT_TIMEOUT = 14400
ENSEMBLE_OPENCODE_RECOVERY_TIMEOUT = 1
ENSEMBLE_OPENCODE_FINAL_CANDIDATE_TIMEOUT = 1
ENSEMBLE_OPENCODE_RECONCILE_OUTPUT_LIMIT = 12288
ENSEMBLE_OPENCODE_RECONCILE_TIMEOUT = 900
ENSEMBLE_OPENCODE_RECONCILE_VALID_CODE_DISCREPANCY = False
ENSEMBLE_OPENCODE_RECONCILE_AFTER_FAILED_RUNTIME_RECOVERY = False
ENSEMBLE_OPENCODE_SOLVER_TOOL_FIRST = False
ENSEMBLE_OPENCODE_SOLVER_USE_PRECOMMIT_REASONING = False
ENSEMBLE_OPENCODE_PRECOMMIT_REASONING_BUDGET = 8192
ENSEMBLE_OPENCODE_PRECOMMIT_UNRESTRICTED_REASONING = True
ENSEMBLE_OPENCODE_PRECOMMIT_FORMAT_REPAIR = False
ENSEMBLE_OPENCODE_PRECOMMIT_OUTPUT_LIMIT = 32768
ENSEMBLE_OPENCODE_DIRECT_OUTPUT_LIMIT = 8192
ENSEMBLE_OPENCODE_DIRECT_CANDIDATE_OUTPUT_LIMIT = 12288
ENSEMBLE_OPENCODE_FINAL_CANDIDATE_REASONING_BUDGET = 2048
ENSEMBLE_OPENCODE_AGENT_REASONING_BUDGET = 8192

# One canonical requested effort is propagated to both OpenCode and the
# llama.cpp server command. The runtime fails closed if these diverge.
ENSEMBLE_OPENCODE_VARIANT = "xhigh"
ENSEMBLE_OPENCODE_SERVER_REASONING_EFFORT = ENSEMBLE_OPENCODE_VARIANT
ENSEMBLE_OPENCODE_PROOT_ALLOW_BASH = True
ENSEMBLE_OPENCODE_SANDBOX_NETWORK_MODE = "auto"
CHECKPOINT_AFTER_EVERY_COMPLETED_ITEM = True
STARTUP_FAILURE_POLICY = "terminate-partial-servers-preserve-last-submission-and-fail-closed"


def _competition_rerun_value() -> tuple[str | None, bool]:
    raw = os.getenv("KAGGLE_IS_COMPETITION_RERUN")
    return raw, str(raw or "").strip().lower() in {"1", "true", "yes", "on", "y"}


KAGGLE_IS_COMPETITION_RERUN_RAW, KAGGLE_IS_COMPETITION_RERUN = _competition_rerun_value()


def is_rerun() -> bool:
    return KAGGLE_IS_COMPETITION_RERUN


def challenges_path() -> str:
    return TEST_CHALLENGES_PATH if is_rerun() else EVALUATION_CHALLENGES_PATH


def persist_clock() -> dict:
    now = time.time()
    payload = {
        "format_version": 2,
        "start": now,
        "total_seconds": int(TOTAL_RUN_SECONDS),
        "opencode_reserve_seconds": int(TOTAL_RUN_SECONDS),
        "final_buffer_seconds": int(FINAL_BUFFER_SECONDS),
        "hard_stop": now + int(TOTAL_RUN_SECONDS),
        "kaggle_is_competition_rerun_raw": KAGGLE_IS_COMPETITION_RERUN_RAW,
        "kaggle_is_competition_rerun": KAGGLE_IS_COMPETITION_RERUN,
    }
    path = Path(OPENCODE_CLOCK_PATH)
    if path.is_file():
        try:
            existing = json.loads(path.read_text())
            if (
                isinstance(existing, dict)
                and existing.get("hard_stop")
                and int(existing.get("final_buffer_seconds", FINAL_BUFFER_SECONDS))
                == int(FINAL_BUFFER_SECONDS)
                and bool(existing.get("kaggle_is_competition_rerun")) == is_rerun()
            ):
                return existing
        except Exception:
            pass
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True) + "\n")
    return payload


print(
    "KAGGLE_EXECUTION_MODE:",
    json.dumps(
        {
            "KAGGLE_IS_COMPETITION_RERUN_raw": KAGGLE_IS_COMPETITION_RERUN_RAW,
            "KAGGLE_IS_COMPETITION_RERUN": KAGGLE_IS_COMPETITION_RERUN,
            "mode": "competition_rerun" if is_rerun() else "visible_smoke",
            "challenges_path": challenges_path(),
            "v20_baseline_git_commit": V20_BASELINE_GIT_COMMIT,
            "correction_profile": CORRECTION_PROFILE,
        },
        sort_keys=True,
    ),
)
print(
    "OpenCode contracts:",
    json.dumps(
        {
            "requested_reasoning_effort": ENSEMBLE_OPENCODE_VARIANT,
            "server_reasoning_effort": ENSEMBLE_OPENCODE_SERVER_REASONING_EFFORT,
            "final_buffer_seconds": FINAL_BUFFER_SECONDS,
            "ensemble_final_buffer_seconds": ENSEMBLE_FINAL_BUFFER_SECONDS,
            "checkpoint_after_every_completed_item": CHECKPOINT_AFTER_EVERY_COMPLETED_ITEM,
            "startup_failure_policy": STARTUP_FAILURE_POLICY,
        },
        sort_keys=True,
    ),
)
'''


def _bootstrap_cell() -> dict:
    return _code(r'''import json
from pathlib import Path

import settings as CFG
from src.modules.nvarc_opencode_ensemble import (
    atomic_write_json,
    build_opencode_jobs,
    classify_nvarc_slots,
    empty_submission,
    summarize_slot_report,
)

working = Path("/kaggle/working")
print(
    "KAGGLE_IS_COMPETITION_RERUN bootstrap:",
    json.dumps(
        {
            "raw": CFG.KAGGLE_IS_COMPETITION_RERUN_RAW,
            "normalized": CFG.is_rerun(),
            "mode": "competition_rerun" if CFG.is_rerun() else "visible_smoke",
        },
        sort_keys=True,
    ),
)
if int(CFG.FINAL_BUFFER_SECONDS) != int(CFG.ENSEMBLE_FINAL_BUFFER_SECONDS):
    raise RuntimeError("final-buffer contract mismatch before scheduling")
challenges = json.loads(Path(CFG.challenges_path()).read_text())
empty = empty_submission(challenges)
slots = classify_nvarc_slots(empty, challenges)
allowed = None if CFG.is_rerun() else CFG.EVAL_ONLY_KEYS
jobs = build_opencode_jobs(slots, challenges, allowed_task_ids=allowed)
atomic_write_json(working / "nvarc_submission.json", empty)
atomic_write_json(working / "nvarc_slot_report.json", {
    "summary": summarize_slot_report(slots),
    "slots": slots,
})
atomic_write_json(working / "opencode_fallback_plan.json", {
    "format_version": 1,
    "policy": "standalone-v20-recovery",
    "summary": summarize_slot_report(slots),
    "jobs": jobs,
})
atomic_write_json(working / "nvarc_opencode_clock.json", CFG.persist_clock())
atomic_write_json(working / "submission.json", empty)
print(
    "Standalone v20 recovery task plan:",
    len(jobs),
    "tasks; checkpoint policy=after every completed item",
)
''')


def _patch_settings(source: str) -> str:
    """Patch the exact v20 settings cell without rebuilding its policy.

    The historical settings source is the authority for every serving and
    solver knob.  This function only inserts the operational checks listed in
    ``CORRECTION_DELTA``; keeping the patch anchored to exact fragments makes a
    baseline change fail closed instead of silently changing the candidate.
    """
    source = _replace_once(
        source,
        "import os\n",
        "import json\nimport os\n",
    )
    source = _replace_once(
        source,
        "import time\n",
        "import time\n\n"
        "# Immutable v20 receipt. The generated notebook is a corrected successor, not\n"
        "# a byte-identical replacement for the baseline artifact.\n"
        "V20_BASELINE_GIT_COMMIT = \"b0a0b51\"\n"
        "V20_BASELINE_NOTEBOOK_SHA256 = (\n"
        "    \"9849c58654790413314cea458df1fdc200fd63aecf4e37e12f077e4dbe2ce27c\"\n"
        ")\n"
        "V20_BASELINE_TOPOLOGY = \"four-independent-l4-q4-k-xl-llama.cpp-one-slot-each\"\n"
        "CORRECTION_PROFILE = \"v20-recovery-readiness-buffer-reasoning-checkpoint-v1\"\n",
    )
    source = _replace_once(
        source,
        "FINAL_BUFFER_SECONDS = 10 * 60\n",
        "FINAL_BUFFER_SECONDS = 10 * 60\n"
        "# The historical runtime reads the ENSEMBLE_ name. Keep one source of truth so\n"
        "# changing FINAL_BUFFER_SECONDS cannot silently leave a 600-second default.\n"
        "ENSEMBLE_FINAL_BUFFER_SECONDS = FINAL_BUFFER_SECONDS\n"
        "if int(ENSEMBLE_FINAL_BUFFER_SECONDS) != int(FINAL_BUFFER_SECONDS):\n"
        "    raise RuntimeError(\"FINAL_BUFFER_SECONDS and ENSEMBLE_FINAL_BUFFER_SECONDS differ\")\n",
    )
    source = _replace_once(
        source,
        "ENSEMBLE_OPENCODE_AGENT_REASONING_BUDGET = 8192\n",
        "ENSEMBLE_OPENCODE_AGENT_REASONING_BUDGET = 8192\n\n"
        "# One canonical requested effort is propagated to both OpenCode and the\n"
        "# llama.cpp server command. The runtime fails closed if these diverge.\n"
        "ENSEMBLE_OPENCODE_VARIANT = \"xhigh\"\n"
        "ENSEMBLE_OPENCODE_SERVER_REASONING_EFFORT = ENSEMBLE_OPENCODE_VARIANT\n",
    )
    source = _replace_once(
        source,
        'ENSEMBLE_OPENCODE_SANDBOX_NETWORK_MODE = "auto"\n',
        'ENSEMBLE_OPENCODE_SANDBOX_NETWORK_MODE = "auto"\n'
        "CHECKPOINT_AFTER_EVERY_COMPLETED_ITEM = True\n"
        "STARTUP_FAILURE_POLICY = \"terminate-partial-servers-preserve-last-submission-and-fail-closed\"\n",
    )
    source = _replace_once(
        source,
        "def is_rerun() -> bool:\n    return bool(os.getenv(\"KAGGLE_IS_COMPETITION_RERUN\"))\n",
        "def _competition_rerun_value() -> tuple[str | None, bool]:\n"
        "    raw = os.getenv(\"KAGGLE_IS_COMPETITION_RERUN\")\n"
        "    return raw, str(raw or \"\").strip().lower() in {\"1\", \"true\", \"yes\", \"on\", \"y\"}\n\n\n"
        "KAGGLE_IS_COMPETITION_RERUN_RAW, KAGGLE_IS_COMPETITION_RERUN = _competition_rerun_value()\n\n\n"
        "def is_rerun() -> bool:\n"
        "    return KAGGLE_IS_COMPETITION_RERUN\n",
    )
    source = _replace_once(
        source,
        'persist_clock()\nprint("Standalone OpenCode settings loaded; rerun=", is_rerun())\n',
        "persist_clock()\n"
        "print(\n"
        '    "KAGGLE_EXECUTION_MODE:",\n'
        "    json.dumps(\n"
        "        {\n"
        '            "KAGGLE_IS_COMPETITION_RERUN_raw": KAGGLE_IS_COMPETITION_RERUN_RAW,\n'
        '            "KAGGLE_IS_COMPETITION_RERUN": KAGGLE_IS_COMPETITION_RERUN,\n'
        '            "mode": "competition_rerun" if is_rerun() else "visible_smoke",\n'
        '            "challenges_path": challenges_path(),\n'
        '            "v20_baseline_git_commit": V20_BASELINE_GIT_COMMIT,\n'
        '            "correction_profile": CORRECTION_PROFILE,\n'
        "        },\n"
        "        sort_keys=True,\n"
        "    ),\n"
        ")\n"
        "print(\n"
        '    "OpenCode contracts:",\n'
        "    json.dumps(\n"
        "        {\n"
        '            "requested_reasoning_effort": ENSEMBLE_OPENCODE_VARIANT,\n'
        '            "server_reasoning_effort": ENSEMBLE_OPENCODE_SERVER_REASONING_EFFORT,\n'
        '            "final_buffer_seconds": FINAL_BUFFER_SECONDS,\n'
        '            "ensemble_final_buffer_seconds": ENSEMBLE_FINAL_BUFFER_SECONDS,\n'
        '            "checkpoint_after_every_completed_item": CHECKPOINT_AFTER_EVERY_COMPLETED_ITEM,\n'
        '            "startup_failure_policy": STARTUP_FAILURE_POLICY,\n'
        "        },\n"
        "        sort_keys=True,\n"
        "    ),\n"
        ")\n",
    )
    return source


def _patch_bootstrap(source: str) -> str:
    """Add only operational receipts to the exact v20 bootstrap cell."""
    source = _replace_once(
        source,
        'working = Path("/kaggle/working")\n',
        'working = Path("/kaggle/working")\n'
        "print(\n"
        '    "KAGGLE_IS_COMPETITION_RERUN bootstrap:",\n'
        "    json.dumps(\n"
        "        {\n"
        '            "raw": CFG.KAGGLE_IS_COMPETITION_RERUN_RAW,\n'
        '            "normalized": CFG.is_rerun(),\n'
        '            "mode": "competition_rerun" if CFG.is_rerun() else "visible_smoke",\n'
        "        },\n"
        "        sort_keys=True,\n"
        "    ),\n"
        ")\n"
        "if int(CFG.FINAL_BUFFER_SECONDS) != int(CFG.ENSEMBLE_FINAL_BUFFER_SECONDS):\n"
        '    raise RuntimeError("final-buffer contract mismatch before scheduling")\n',
    )
    source = _replace_once(
        source,
        '    "format_version": 1,\n    "summary":',
        '    "format_version": 1,\n'
        '    "policy": "standalone-v20-recovery",\n'
        '    "summary":',
    )
    source = _replace_once(
        source,
        'print("Standalone OpenCode atomic task plan:", len(jobs), "tasks")\n',
        'print("Standalone OpenCode atomic task plan:", len(jobs), "tasks")\n'
        'print("Checkpoint policy: submission.json after every completed item")\n',
    )
    return source


def _replace_once(source: str, old: str, new: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"expected one baseline runtime fragment, found {count}: {old[:100]!r}")
    return source.replace(old, new, 1)


def _patch_runtime(source: str) -> str:
    """Apply only the operational corrections declared in CORRECTION_DELTA."""
    source = _replace_once(
        source,
        'working = Path("/kaggle/working")\ninput_root = Path("/kaggle/input")',
        'working = Path("/kaggle/working")\ninput_root = Path("/kaggle/input")\n\n'
        '# Explicitly record the competition rerun mode before model work.\n'
        'print("KAGGLE_IS_COMPETITION_RERUN runtime:", json.dumps({\n'
        '    "raw": os.getenv("KAGGLE_IS_COMPETITION_RERUN"),\n'
        '    "normalized": CFG.is_rerun(),\n'
        '    "mode": "competition_rerun" if CFG.is_rerun() else "visible_smoke",\n'
        '}, sort_keys=True), flush=True)\n'
        'if int(getattr(CFG, "FINAL_BUFFER_SECONDS", 600)) != int(\n'
        '    getattr(CFG, "ENSEMBLE_FINAL_BUFFER_SECONDS", 600)\n'
        '):\n'
        '    raise RuntimeError("final-buffer environment/configuration mismatch")\n'
        'requested_reasoning_effort = str(getattr(CFG, "ENSEMBLE_OPENCODE_VARIANT", "xhigh")).strip()\n'
        'server_reasoning_effort = str(getattr(\n'
        '    CFG, "ENSEMBLE_OPENCODE_SERVER_REASONING_EFFORT", requested_reasoning_effort\n'
        ')).strip()\n'
        'if not requested_reasoning_effort or requested_reasoning_effort != server_reasoning_effort:\n'
        '    raise RuntimeError(\n'
        '        "reasoning-effort contract mismatch: "\n'
        '        f"OpenCode={requested_reasoning_effort!r} server={server_reasoning_effort!r}"\n'
        '    )\n'
        'print("Reasoning-effort contract:", json.dumps({\n'
        '    "opencode_variant": requested_reasoning_effort,\n'
        '    "server_reasoning_effort": server_reasoning_effort,\n'
        '}, sort_keys=True), flush=True)',
    )
    source = _replace_once(
        source,
        '"--reasoning", "on", "--reasoning-format", "deepseek", "--reasoning-effort", "xhigh",',
        '"--reasoning", "on", "--reasoning-format", "deepseek", "--reasoning-effort", server_reasoning_effort,',
    )
    readiness_old = '''ready = set()
deadline = time.time() + int(getattr(CFG, "ENSEMBLE_OPENCODE_SERVER_START_TIMEOUT", 1800))
last_startup_report = 0.0
while time.time() < deadline and len(ready) < len(endpoints):
    for endpoint in endpoints:
        if endpoint in ready:
            continue
        try:
            with request.urlopen(endpoint + "/v1/models", timeout=3) as response:
                if response.status == 200:
                    ready.add(endpoint)
                    print(
                        f"Qwen server ready: {endpoint} ({len(ready)}/{len(endpoints)})",
                        flush=True,
                    )
        except Exception:
            pass
    if len(ready) < len(endpoints):
        unresolved = [
            index for index, endpoint in enumerate(endpoints) if endpoint not in ready
        ]
        if unresolved and all(process_handles[index].poll() is not None for index in unresolved):
            break
        now = time.time()
        if now - last_startup_report >= 30:
            states = [process.poll() for process in process_handles]
            print(
                f"Waiting for Qwen servers: {len(ready)}/{len(endpoints)} ready; "
                f"process_rc={states}",
                flush=True,
            )
            last_startup_report = now
        time.sleep(3)
'''
    readiness_new = '''ready = set()
readiness_errors = {}
deadline = time.time() + int(getattr(CFG, "ENSEMBLE_OPENCODE_SERVER_START_TIMEOUT", 1800))
last_startup_report = 0.0


def _probe_server_ready(endpoint):
    """Require health plus a nonempty OpenAI model listing and expected alias."""
    try:
        with request.urlopen(endpoint + "/health", timeout=3) as response:
            if response.status != 200:
                return False, f"/health status={response.status}"
        with request.urlopen(endpoint + "/v1/models", timeout=3) as response:
            if response.status != 200:
                return False, f"/v1/models status={response.status}"
            payload = json.loads(response.read().decode("utf-8"))
        rows = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(rows, list) or not rows:
            return False, "model listing has no data rows"
        model_ids = {str(row.get("id")) for row in rows if isinstance(row, dict)}
        if str(model_id) not in model_ids:
            return False, f"model alias {model_id!r} absent from {sorted(model_ids)!r}"
        return True, "health=200 models=200 alias=present"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


while time.time() < deadline and len(ready) < len(endpoints):
    for endpoint in endpoints:
        if endpoint in ready:
            continue
        healthy, detail = _probe_server_ready(endpoint)
        if healthy:
            ready.add(endpoint)
            print(
                f"Qwen server ready: {endpoint} ({len(ready)}/{len(endpoints)}); {detail}",
                flush=True,
            )
        else:
            readiness_errors[endpoint] = detail
    if len(ready) < len(endpoints):
        unresolved = [
            index for index, endpoint in enumerate(endpoints) if endpoint not in ready
        ]
        if unresolved and all(process_handles[index].poll() is not None for index in unresolved):
            break
        now = time.time()
        if now - last_startup_report >= 30:
            states = [process.poll() for process in process_handles]
            print(
                f"Waiting for Qwen servers: {len(ready)}/{len(endpoints)} ready; "
                f"process_rc={states}; probe_errors={readiness_errors}",
                flush=True,
            )
            last_startup_report = now
        time.sleep(3)
'''
    source = _replace_once(source, readiness_old, readiness_new)
    source = _replace_once(
        source,
        '    return "\\n\\n".join(diagnostics)\n\nif not ready:\n',
        '''    return "\\n\\n".join(diagnostics)


def _terminate_partial_servers():
    """Terminate only this cell's servers after a bounded startup failure."""
    for process in process_handles:
        if process.poll() is None:
            try:
                process.terminate()
            except ProcessLookupError:
                pass
    for process in process_handles:
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass


if not ready:
''',
    )
    source = _replace_once(
        source,
        '''if not ready:
    raise RuntimeError(
        "No Qwen3.8 llama.cpp server became ready. Diagnostics:\\n" + server_startup_diagnostics()
    )''',
        '''if not ready:
    diagnostics = server_startup_diagnostics()
    _terminate_partial_servers()
    (working / "opencode_startup_failure.txt").write_text(
        "bounded_startup_failure=true\\n" + diagnostics + "\\n"
    )
    raise RuntimeError(
        "No Qwen3.8 llama.cpp server became ready. Diagnostics:\\n" + diagnostics
    )''',
    )
    source = _replace_once(
        source,
        '''    if bool(getattr(CFG, "ENSEMBLE_OPENCODE_REQUIRE_L4X4", True)):
        raise RuntimeError(message)''',
        '''    if bool(getattr(CFG, "ENSEMBLE_OPENCODE_REQUIRE_L4X4", True)):
        _terminate_partial_servers()
        (working / "opencode_startup_failure.txt").write_text(
            "bounded_partial_startup_failure=true\\n" + message + "\\n"
        )
        raise RuntimeError(message)''',
    )
    source = _replace_once(
        source,
        '"--model-id", str(server_state["model_id"]),\n',
        '"--model-id", str(server_state["model_id"]),\n'
        '        "--opencode-variant", requested_reasoning_effort,\n',
    )
    source = _replace_once(
        source,
        '    print("Starting label-free OpenCode fallback:", command)\n',
        '    print("Checkpoint policy: submission.json after every completed item", flush=True)\n'
        '    print("Starting label-free OpenCode fallback:", command)\n',
    )
    return source


def _baseline_notebook() -> dict:
    raw = subprocess.check_output(
        ["git", "show", f"{BASELINE_COMMIT}:{BASELINE_NOTEBOOK_PATH}"],
        cwd=ROOT,
    )
    actual = hashlib.sha256(raw).hexdigest()
    if actual != BASELINE_NOTEBOOK_SHA256:
        raise RuntimeError(f"v20 baseline hash mismatch: {actual} != {BASELINE_NOTEBOOK_SHA256}")
    return json.loads(raw)


def build_notebook() -> dict:
    notebook = _baseline_notebook()
    if len(notebook.get("cells", [])) != 5:
        raise RuntimeError("v20 baseline must contain exactly five cells")
    notebook["cells"][0]["source"] = _lines(INTRO)
    notebook["cells"][1]["source"] = _lines(
        _patch_settings("".join(notebook["cells"][1]["source"]))
    )
    notebook["cells"][3]["source"] = _lines(
        _patch_bootstrap("".join(notebook["cells"][3]["source"]))
    )
    runtime = _patch_runtime("".join(notebook["cells"][4]["source"]))
    notebook["cells"][4]["source"] = _lines(runtime)
    _with_cell_ids(notebook["cells"])
    return notebook


def notebook_sha256(notebook: dict) -> str:
    return hashlib.sha256(
        (json.dumps(notebook, sort_keys=True, separators=(",", ":")) + "\n").encode()
    ).hexdigest()


def main() -> int:
    notebook = build_notebook()
    OUTPUT_NOTEBOOK.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    print("Wrote", OUTPUT_NOTEBOOK)
    print("Corrected successor notebook SHA256:", notebook_sha256(notebook))
    print("V20 baseline receipt:", json.dumps(V20_RECEIPT, sort_keys=True))
    print("Correction delta:", json.dumps(CORRECTION_DELTA))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
