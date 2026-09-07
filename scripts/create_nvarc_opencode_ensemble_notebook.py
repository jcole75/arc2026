#!/usr/bin/env python3
"""Build the NVARC-primary / OpenCode-fallback offline L4x4 notebook."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import textwrap


ROOT = Path(__file__).resolve().parents[1]
SOURCE_NOTEBOOK = ROOT / "notebooks/qwen-4b-93k-final-l64-128-noemb-n4-2-visible-lpt-kaggle.ipynb"
OUTPUT_NOTEBOOK = ROOT / "notebooks/arc2026-nvarc-opencode-qwen38-l4x4-kaggle.ipynb"

EMBEDDED_FILES = {
    "src/modules/nvarc_opencode_ensemble.py": ROOT / "src/modules/nvarc_opencode_ensemble.py",
    "src/modules/opencode_arc_runner.py": ROOT / "src/modules/opencode_arc_runner.py",
    "src/modules/arc_tools.py": ROOT / "src/modules/arc_tools.py",
    "scripts/arc_eval_parse.py": ROOT / "scripts/arc_eval_parse.py",
    "scripts/eval_opencode_precommit_reconcile_arc2.py": ROOT / "scripts/eval_opencode_precommit_reconcile_arc2.py",
    "scripts/run_nvarc_opencode_fallback.py": ROOT / "scripts/run_nvarc_opencode_fallback.py",
}

INTRO = """# ARC Prize 2026 — NVARC primary + OpenCode Qwen3.8 fallback

Offline sequential L4x4 submission. The proven Qwen3-4B NVARC recipe runs
first with label-safe visible-size LPT worker balancing and continuous partial
submission refresh. Every valid NVARC candidate is preserved. Remaining work is queued as
atomic tasks, never as separate test queries. Tasks containing a row with both
attempts missing are queued first. No DRM model, training, or inference stage
is included.

After NVARC exits, four independent Qwen3.8-27B UD-Q4_K_XL llama.cpp servers
start, one per L4. Every task uses one shared transform(grid) across all test
inputs. The default is the bounded xhigh code-only protocol: one 1,200-second
whole-task rollout per unresolved task, with four tasks running in parallel.
This is the measured quality/speed compromise; the rejected medium-first arm
is not used. Scheduling and resume manifests use no solutions or labels, and
no fallback candidate may replace a retained NVARC grid. The notebook
atomically rewrites submission.json after every complete task.
"""

TIME_BLOCK = """# Sequential NVARC/OpenCode wall clock.
# Provenance: jcole75/qwen93k-drm-w1280-safe-ensemble-grp3 v2 scored 29.86.
# The NVARC solver/model/settings below preserve that submission; only its DRM
# reserve is reassigned to the OpenCode fallback.
ENSEMBLE_TOTAL_SECONDS = 12 * 3600
# The scored NVARC lineage normally finishes in roughly six hours.  Give it a
# 15-minute scheduling cushion (the runner also retains its shutdown safety
# margin) and reserve the remaining 5h45m for the stronger OpenCode pass.
ENSEMBLE_OPENCODE_RESERVE_SECONDS = 5 * 3600 + 45 * 60
ENSEMBLE_FINAL_BUFFER_SECONDS = 10 * 60
# Visible versions are diagnostic smokes, not the hidden competition rerun.
# Bound them internally so a failed external cancellation cannot consume the
# remaining weekly L4x4 quota. On the hidden rerun, NVARC receives a 6h15m
# outer budget and OpenCode receives the remaining 5h45m on the shared 12h
# clock (less startup/finalization overhead).
ENSEMBLE_VISIBLE_SMOKE_SECONDS = 55 * 60
ENSEMBLE_VISIBLE_OPENCODE_RESERVE_SECONDS = 40 * 60
ENSEMBLE_EFFECTIVE_TOTAL_SECONDS = (
    ENSEMBLE_TOTAL_SECONDS
    if os.getenv("KAGGLE_IS_COMPETITION_RERUN")
    else ENSEMBLE_VISIBLE_SMOKE_SECONDS
)
ENSEMBLE_EFFECTIVE_OPENCODE_RESERVE_SECONDS = (
    ENSEMBLE_OPENCODE_RESERVE_SECONDS
    if os.getenv("KAGGLE_IS_COMPETITION_RERUN")
    else ENSEMBLE_VISIBLE_OPENCODE_RESERVE_SECONDS
)
TOTAL_RUN_SECONDS = (
    ENSEMBLE_EFFECTIVE_TOTAL_SECONDS
    - ENSEMBLE_EFFECTIVE_OPENCODE_RESERVE_SECONDS
)
TIMEOUT_SAFETY_SECONDS = 10 * 60
ENSEMBLE_CLOCK_PATH = "/kaggle/working/nvarc_opencode_clock.json"
"""

OPENCODE_SETTINGS_BLOCK = """
# Label-free NVARC slot routing. Every real decoded NVARC grid is retained.
ENSEMBLE_NVARC_MIN_OCCURRENCES_ATTEMPT_1 = 1
ENSEMBLE_NVARC_MIN_OCCURRENCES_ATTEMPT_2 = 1

# OpenCode fallback model and four independent L4 workers.
ENSEMBLE_OPENCODE_MODEL_ID = "qwen3.8-27b-ud-q4-k-xl"
ENSEMBLE_OPENCODE_SERVER_COUNT = 4
ENSEMBLE_OPENCODE_CONCURRENCY = 4
ENSEMBLE_OPENCODE_REQUIRE_L4X4 = True
ENSEMBLE_OPENCODE_JOB_ORDER = "visible-sjf"
## "single" is the selected bounded xhigh code-only protocol. Retrospective
## The full120 shortest-overall timing arm reached 13.5/30 official and 12
## exact tasks in 3,903 wall seconds with this exact 1,200-second protocol.
## The optional adaptive modes remain implemented but are not used.
ENSEMBLE_OPENCODE_AIRV_MODE = "single"
ENSEMBLE_OPENCODE_VARIANT = "xhigh"
ENSEMBLE_OPENCODE_ADAPTIVE_FIRST_VARIANT = "xhigh"
ENSEMBLE_OPENCODE_ADAPTIVE_SECOND_VARIANT = "xhigh"
ENSEMBLE_OPENCODE_ADAPTIVE_FIRST_STAGE_TIMEOUT = 1200
ENSEMBLE_OPENCODE_ADAPTIVE_SECOND_STAGE_TIMEOUT = 1200
ENSEMBLE_OPENCODE_ADAPTIVE_FIRST_MAX_AGENT_STEPS = 0
ENSEMBLE_OPENCODE_ADAPTIVE_SECOND_MAX_AGENT_STEPS = 0
ENSEMBLE_OPENCODE_ADAPTIVE_FIRST_REASONING_BUDGET = 8192
ENSEMBLE_OPENCODE_ADAPTIVE_SECOND_MIN_REMAINING_SECONDS = 60
ENSEMBLE_OPENCODE_CONTEXT_SIZE = 65536
ENSEMBLE_OPENCODE_OUTPUT_LIMIT = 32768
# Bound each task so four L4 workers can cover unresolved NVARC slots rather
# than spending the remaining wall clock on a handful of deep generations.
ENSEMBLE_OPENCODE_STAGE_TIMEOUT = 1200
ENSEMBLE_OPENCODE_MAX_UNMODIFIED_SOLVER_STEPS = 6
ENSEMBLE_OPENCODE_PRECOMMIT_TIMEOUT = 1
# Completed-run audit: 94 long-recovery calls across 64 task instances made
# zero solver changes and scored zero exact points.  Fail fast and spend the
# saved L4 slot time on a fresh task instead.
ENSEMBLE_OPENCODE_RECOVERY_TIMEOUT = 1
ENSEMBLE_OPENCODE_FINAL_CANDIDATE_TIMEOUT = 1
ENSEMBLE_OPENCODE_RECONCILE_OUTPUT_LIMIT = 12288
ENSEMBLE_OPENCODE_RECONCILE_TIMEOUT = 900
ENSEMBLE_OPENCODE_RECONCILE_VALID_CODE_DISCREPANCY = False
ENSEMBLE_OPENCODE_RECONCILE_AFTER_FAILED_RUNTIME_RECOVERY = False
# Matched two-task evidence on 2026-08-26 favored the ordinary solver loop:
# tool-first OFF completed the pair in 13:59 at 50% task-macro, while ON left
# both solvers as stubs after more than 27 minutes. Keep this off for the
# ensemble while retaining the exact-compatible unrestricted reasoning path
# and 32K output budget.
ENSEMBLE_OPENCODE_SOLVER_TOOL_FIRST = False
ENSEMBLE_OPENCODE_SOLVER_USE_PRECOMMIT_REASONING = False
ENSEMBLE_OPENCODE_PRECOMMIT_REASONING_BUDGET = 0
ENSEMBLE_OPENCODE_PRECOMMIT_OUTPUT_LIMIT = 1
ENSEMBLE_OPENCODE_PRECOMMIT_UNRESTRICTED_REASONING = False
ENSEMBLE_OPENCODE_PRECOMMIT_FORMAT_REPAIR = False
ENSEMBLE_OPENCODE_DIRECT_OUTPUT_LIMIT = 8192
ENSEMBLE_OPENCODE_DIRECT_CANDIDATE_OUTPUT_LIMIT = 12288
ENSEMBLE_OPENCODE_FINAL_CANDIDATE_REASONING_BUDGET = 2048
ENSEMBLE_OPENCODE_NO_WRITE_RESCUE_TIMEOUT = 600
ENSEMBLE_OPENCODE_NO_WRITE_RESCUE_VARIANT = "xhigh"
ENSEMBLE_OPENCODE_NO_WRITE_RESCUE_MAX_STEPS = 8
ENSEMBLE_OPENCODE_STOP_ON_TRAINING_PASS = False
ENSEMBLE_OPENCODE_SINGLE_CODE_ONLY = True
ENSEMBLE_OPENCODE_CODE_ONLY_PHASE2_PROMPT = True
ENSEMBLE_OPENCODE_PROMPT_ONLY_TEST_INPUTS = True
# The bounded code-only arm uses an explicit 8K reasoning budget within the
# 32K response allowance.
ENSEMBLE_OPENCODE_AGENT_REASONING_BUDGET = 8192
ENSEMBLE_OPENCODE_SERVER_PARALLEL = 1
ENSEMBLE_OPENCODE_SERVER_BATCH_SIZE = 2048
ENSEMBLE_OPENCODE_SERVER_UBATCH_SIZE = 512
ENSEMBLE_OPENCODE_KV_CACHE_TYPE = "q8_0"
ENSEMBLE_OPENCODE_SERVER_START_TIMEOUT = 1800
ENSEMBLE_OPENCODE_PROOT_ALLOW_BASH = True

# "auto" tries bubblewrap, Landlock, then the bundled hardened PRoot. PRoot is
# the Kaggle-compatible path when namespace and Landlock syscalls are blocked.
# The kernel is offline, model URLs must be loopback, and the patched PRoot
# denies foreign /proc/<pid> trees as well as hiding Kaggle inputs/host paths.
# There is no unsandboxed fallback.
ENSEMBLE_OPENCODE_SANDBOX_NETWORK_MODE = "auto"
"""


def _text(source) -> str:
    return "".join(source) if isinstance(source, list) else str(source)


def _lines(source: str) -> list[str]:
    return source.splitlines(keepends=True) if source.endswith("\n") else [line + "\n" for line in source.splitlines()]


def _clean_cell(cell: dict) -> dict:
    result = {"cell_type": cell["cell_type"], "metadata": {}, "source": _lines(_text(cell.get("source", "")))}
    if cell["cell_type"] == "code":
        result.update({"execution_count": None, "outputs": []})
    return result


def _code(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _lines(source)}


def _with_cell_ids(cells: list[dict]) -> list[dict]:
    """Add stable nbformat-v4 cell ids so Kaggle does not repair the notebook."""
    for index, cell in enumerate(cells):
        identity = f"{index}\0{cell['cell_type']}\0{_text(cell.get('source', ''))}"
        digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
        cell["id"] = f"arc-{index:02d}-{digest}"
    return cells


def _patch_settings(source: str) -> str:
    # Collapse the historical override block in the source notebook into the
    # canonical assignments above it. This makes every user-facing knob appear
    # exactly once in the generated notebook.
    duplicate_start = source.index("# Time / timeout\n", source.index("# Runtime behavior / robustness"))
    duplicate_end = source.index("# These are still environment variables", duplicate_start)
    source = source[:duplicate_start] + source[duplicate_end:]
    replacements = {
        "MAX_SECONDS_PER_KEY = 1200": "MAX_SECONDS_PER_KEY = 1320",
        "TRAIN_AUG_PERMUTE_N = 16": "TRAIN_AUG_PERMUTE_N = 4",
        "With the defaults: 8 * 16 = 128 training items per source puzzle.":
            "With the defaults: 8 * 4 = 32 training items per source puzzle.",
        'KGMON_RESCORING_MODE = "rescore"': 'KGMON_RESCORING_MODE = "both"',
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise RuntimeError(f"expected exactly one NVARC settings assignment: {old}")
        source = source.replace(old, new, 1)
    old_time = "TOTAL_RUN_SECONDS = 12 * 3600\nTIMEOUT_SAFETY_SECONDS = 10 * 60\n"
    if old_time not in source:
        raise RuntimeError("NVARC settings no longer contain the expected wall-clock block")
    source = source.replace(old_time, TIME_BLOCK, 1)
    marker = 'SELECTION_ALGORITHM = "score_kgmon"\n'
    position = source.rfind(marker)
    if position < 0:
        raise RuntimeError("NVARC settings no longer contain score_kgmon selection")
    position += len(marker)
    source = source[:position] + OPENCODE_SETTINGS_BLOCK + source[position:]
    old_apply = """def apply_runtime_environment() -> None:
    for key, value in RUNTIME_ENV.items():
        if value is not None:
            os.environ.setdefault(key, str(value))
"""
    new_apply = """def persist_ensemble_clock() -> dict:
    now = time.time()
    payload = {
        "start": now,
        "total_seconds": int(ENSEMBLE_EFFECTIVE_TOTAL_SECONDS),
        "opencode_reserve_seconds": int(
            ENSEMBLE_EFFECTIVE_OPENCODE_RESERVE_SECONDS
        ),
        "hard_stop": now + int(ENSEMBLE_EFFECTIVE_TOTAL_SECONDS),
    }
    path = Path(ENSEMBLE_CLOCK_PATH)
    if path.is_file():
        try:
            existing = json.loads(path.read_text())
            if isinstance(existing, dict) and existing.get("hard_stop"):
                return existing
        except Exception:
            pass
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload) + "\\n")
    return payload


def apply_runtime_environment() -> None:
    for key, value in RUNTIME_ENV.items():
        if value is not None:
            os.environ.setdefault(key, str(value))
    persist_ensemble_clock()
"""
    if old_apply not in source:
        raise RuntimeError("NVARC settings apply_runtime_environment changed")
    prefix = source.split("def ", 1)[0]
    if "import json" not in prefix:
        source = source.replace("import os\n", "import json\nimport os\n", 1)
    if "from pathlib import Path" not in source:
        source = source.replace("import time\n", "from pathlib import Path\nimport time\n", 1)
    return source.replace(old_apply, new_apply, 1)


def _embedded_files_cell() -> dict:
    payload = {target: source.read_text(encoding="utf-8") for target, source in EMBEDDED_FILES.items()}
    protocol_target = "scripts/eval_opencode_precommit_reconcile_arc2.py"
    protocol_source = payload[protocol_target]
    constants_start = protocol_source.index("DEFAULT_CHALLENGES =")
    constants_end = protocol_source.index("TRAIN_ONLY_TESTS =")
    protocol_source = protocol_source[:constants_start] + protocol_source[constants_end:]
    protocol_source = protocol_source[: protocol_source.index("def score_record(")]
    payload[protocol_target] = protocol_source
    source = """from pathlib import Path

embedded = __EMBEDDED__
for relative, content in embedded.items():
    path = Path(relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    if path.suffix == ".py":
        path.chmod(0o755)
print("Embedded OpenCode fallback files:", sorted(embedded))
""".replace("__EMBEDDED__", repr(payload))
    return _code(source)


def _run_nvarc_cell() -> dict:
    return _code("""import json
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
""")


def _handoff_cell() -> dict:
    cell = _code(r'''import json
from pathlib import Path

import settings as CFG
from src.modules.nvarc_opencode_ensemble import (
    atomic_write_json,
    build_opencode_jobs,
    classify_nvarc_slots,
    empty_submission,
    load_nvarc_occurrence_counts,
    merge_nvarc_with_opencode,
    summarize_slot_report,
)

working = Path("/kaggle/working")
final_path = working / "submission.json"
nvarc_path = working / "nvarc_submission.json"
slot_path = working / "nvarc_slot_report.json"
plan_path = working / "opencode_fallback_plan.json"
challenges = json.loads(Path(CFG.challenges_path()).read_text())
nvarc = json.loads(final_path.read_text()) if final_path.is_file() else empty_submission(challenges)
atomic_write_json(nvarc_path, nvarc)
counts = load_nvarc_occurrence_counts(CFG.OUTPUT_DIR)
slots = classify_nvarc_slots(
    nvarc,
    challenges,
    occurrence_counts=counts,
    min_occurrences_attempt_1=int(getattr(CFG, "ENSEMBLE_NVARC_MIN_OCCURRENCES_ATTEMPT_1", 1)),
    min_occurrences_attempt_2=int(getattr(CFG, "ENSEMBLE_NVARC_MIN_OCCURRENCES_ATTEMPT_2", 1)),
    preserve_all_valid_candidates=True,
)
summary = summarize_slot_report(slots)
allowed = None if CFG.is_rerun() else getattr(CFG, "EVAL_ONLY_KEYS", None)
jobs = build_opencode_jobs(slots, challenges, allowed_task_ids=allowed)
fail_safe_submission, stats = merge_nvarc_with_opencode(nvarc, [], challenges, slots)
if fail_safe_submission != nvarc:
    raise RuntimeError(
        "holes-only routing changed the raw NVARC fail-safe submission before OpenCode"
    )
atomic_write_json(
    slot_path,
    {
        "format_version": 2,
        "policy": "preserve-all-valid-nvarc-fill-explicit-holes-only",
        "summary": summary,
        "fail_safe_merge_stats": stats,
        "slots": slots,
    },
)
atomic_write_json(plan_path, {"format_version": 1, "summary": summary, "jobs": jobs})
# Keep the raw NVARC output authoritative until the fallback has atomically
# published a merge.  If server startup or OpenCode fails, Kaggle scores this
# untouched primary submission rather than an intermediate filtered snapshot.
atomic_write_json(final_path, nvarc)
print("NVARC slot summary:", json.dumps(summary, indent=2))
print("OpenCode atomic task plan:", json.dumps(jobs, indent=2))
print("Published raw NVARC fail-safe submission:", stats)
''')
    return _code(
        "import settings as CFG\n\nif CFG.is_rerun():\n"
        + textwrap.indent(_text(cell["source"]), "    ")
    )


def _server_cell() -> dict:
    return _code(r'''import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib import request

import settings as CFG

working = Path("/kaggle/working")
input_root = Path("/kaggle/input")


def find_asset(env_name, names, suffix=None):
    configured = os.getenv(env_name)
    if configured and Path(configured).is_file():
        return Path(configured)
    for name in names:
        matches = sorted(input_root.rglob(name))
        if matches:
            return matches[0]
    if suffix:
        matches = sorted(input_root.rglob(f"*{suffix}"))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Could not locate {env_name}; searched {names} under {input_root}")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


RUNTIME_REQUIRED_ASSETS = (
    "llama-server",
    "opencode",
    "bwrap",
    "proot",
    "proot-foreign-proc-hardening.patch",
)
RUNTIME_ABI_REQUIRED_ASSETS = (
    "llama-server",
    "opencode",
    "bwrap",
    "proot",
)


def load_verified_runtime_bundle():
    """Select one manifest-backed runtime bundle and verify every executable."""
    candidates = []
    for manifest_path in sorted(input_root.rglob("runtime-manifest.json")):
        try:
            manifest = json.loads(manifest_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        assets = manifest.get("assets")
        proot_build = manifest.get("proot_build")
        abi_contract = manifest.get("llama_abi_contract")
        if (
            manifest.get("format_version") != 2
            or not isinstance(assets, dict)
            or not isinstance(proot_build, dict)
            or not isinstance(abi_contract, dict)
            or abi_contract.get("verified") is not True
            or abi_contract.get("limits")
            != {"GLIBC": "2.35", "GLIBCXX": "3.4.30", "CXXABI": "1.3.13", "GCC": "3.4"}
            or not isinstance(abi_contract.get("assets"), dict)
        ):
            continue
        self_test = proot_build.get("self_test")
        patch_name = proot_build.get("patch")
        if (
            not isinstance(self_test, dict)
            or self_test.get("foreign_proc_fd_blocked") is not True
            or not isinstance(patch_name, str)
            or patch_name != "proot-foreign-proc-hardening.patch"
            or not isinstance(proot_build.get("hardening"), str)
            or not proot_build["hardening"].strip()
        ):
            continue
        if any(name not in assets for name in RUNTIME_REQUIRED_ASSETS):
            continue
        abi_assets = abi_contract["assets"]
        required_abi_assets = set(RUNTIME_ABI_REQUIRED_ASSETS)
        required_abi_assets.update(name for name in assets if name.startswith("lib"))
        if any(
            name not in abi_assets
            for name in required_abi_assets
        ):
            continue
        if any(
            not isinstance(abi_assets[name], dict)
            or not isinstance(abi_assets[name].get("source"), str)
            or not abi_assets[name]["source"].strip()
            or not isinstance(abi_assets[name].get("needed"), list)
            or not all(isinstance(item, str) for item in abi_assets[name]["needed"])
            or not isinstance(abi_assets[name].get("runpaths"), list)
            or not all(isinstance(item, str) for item in abi_assets[name]["runpaths"])
            or not isinstance(abi_assets[name].get("required_versions"), list)
            or not all(
                isinstance(item, str) for item in abi_assets[name]["required_versions"]
            )
            for name in required_abi_assets
        ):
            continue
        root = manifest_path.parent.resolve()
        verified = {}
        for name, entry in sorted(assets.items()):
            if not isinstance(name, str) or Path(name).name != name:
                break
            path = root / name
            if not isinstance(entry, dict) or not path.is_file() or path.is_symlink():
                break
            expected_sha = entry.get("sha256")
            expected_bytes = entry.get("bytes")
            if (
                not isinstance(expected_sha, str)
                or not isinstance(expected_bytes, int)
                or path.stat().st_size != expected_bytes
                or sha256(path) != expected_sha
            ):
                break
            verified[name] = {"path": str(path), "bytes": expected_bytes, "sha256": expected_sha}
        else:
            candidates.append((manifest_path.resolve(), manifest, verified))
    if len(candidates) != 1:
        raise RuntimeError(
            "expected exactly one verified OpenCode runtime manifest; "
            f"found {len(candidates)} candidates"
        )
    return candidates[0]


runtime_manifest_path, runtime_manifest, verified_runtime_assets = load_verified_runtime_bundle()
runtime_input_dir = runtime_manifest_path.parent
opencode_input = Path(verified_runtime_assets["opencode"]["path"])
llama_server_input = Path(verified_runtime_assets["llama-server"]["path"])
bwrap_input = Path(verified_runtime_assets["bwrap"]["path"])
proot_input = Path(verified_runtime_assets["proot"]["path"])
gguf = find_asset("QWEN38_GGUF", ["Qwen3.8-27B-UD-Q4_K_XL.gguf"], suffix="UD-Q4_K_XL.gguf")

# Kaggle inputs are read-only and may not preserve executable modes. Copy the
# dynamic server, its adjacent llama/ggml libraries, and the agent binaries to
# writable storage before launch.
runtime_dir = working / "qwen38-runtime"
runtime_dir.mkdir(parents=True, exist_ok=True)
for name, expected in verified_runtime_assets.items():
    if not name.startswith("lib"):
        continue
    source = Path(expected["path"])
    destination = runtime_dir / name
    shutil.copy2(source, destination)
    if (
        destination.stat().st_size != expected["bytes"]
        or sha256(destination) != expected["sha256"]
    ):
        raise RuntimeError(f"runtime library changed while copying: {name}")


def copy_verified_runtime_asset(name, destination):
    source = Path(verified_runtime_assets[name]["path"])
    shutil.copy2(source, destination)
    expected = verified_runtime_assets[name]
    if destination.stat().st_size != expected["bytes"] or sha256(destination) != expected["sha256"]:
        raise RuntimeError(f"runtime asset changed while copying: {name}")


opencode_bin = runtime_dir / "opencode"
bwrap_bin = runtime_dir / "bwrap"
proot_bin = runtime_dir / "proot"
llama_server = runtime_dir / "llama-server"
copy_verified_runtime_asset("opencode", opencode_bin)
copy_verified_runtime_asset("bwrap", bwrap_bin)
copy_verified_runtime_asset("proot", proot_bin)
copy_verified_runtime_asset("llama-server", llama_server)
for binary in (opencode_bin, llama_server, bwrap_bin, proot_bin):
    binary.chmod(binary.stat().st_mode | 0o111)

print("OpenCode runtime assets:")
print("  llama-server:", llama_server, llama_server.stat().st_size, "bytes")
print("  GGUF:", gguf, gguf.stat().st_size, "bytes")
dependency_lib_dirs = sorted(
    path
    for root in (Path("/usr/local/lib"), Path("/opt/conda/lib"))
    if root.is_dir()
    for pattern in ("python*/dist-packages/nvidia/*/lib", "python*/site-packages/nvidia/*/lib")
    for path in root.glob(pattern)
    if path.is_dir()
)
runtime_ld_library_path = ":".join(
    [str(runtime_dir), *(str(path) for path in dependency_lib_dirs), os.environ.get("LD_LIBRARY_PATH", "")]
).rstrip(":")
probe_env = os.environ.copy()
probe_env["LD_LIBRARY_PATH"] = runtime_ld_library_path
probe = subprocess.run(
    [str(llama_server), "--version"],
    capture_output=True,
    text=True,
    env=probe_env,
    check=False,
)
print("llama-server probe rc=", probe.returncode)
print((probe.stdout + "\n" + probe.stderr).strip()[-4000:])
if probe.returncode != 0:
    linkage = subprocess.run(
        ["ldd", str(llama_server)], capture_output=True, text=True, env=probe_env, check=False
    )
    raise RuntimeError(
        "llama-server binary/linkage probe failed:\n" +
        (linkage.stdout + "\n" + linkage.stderr).strip()[-8000:]
    )

gpu_rows = subprocess.check_output(
    [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total",
        "--format=csv,noheader,nounits",
    ],
    text=True,
).strip().splitlines()
gpu_count = len(gpu_rows)
if gpu_count < 1:
    raise RuntimeError("No GPUs visible for OpenCode fallback")
print("Visible GPUs:", gpu_rows)
if bool(getattr(CFG, "ENSEMBLE_OPENCODE_REQUIRE_L4X4", True)):
    if gpu_count != 4 or not all("L4" in row for row in gpu_rows):
        raise RuntimeError(f"Expected competition L4x4 allocation, got: {gpu_rows}")
server_count = min(int(getattr(CFG, "ENSEMBLE_OPENCODE_SERVER_COUNT", 4)), gpu_count)
if bool(getattr(CFG, "ENSEMBLE_OPENCODE_REQUIRE_L4X4", True)) and server_count != 4:
    raise RuntimeError(
        "ENSEMBLE_OPENCODE_REQUIRE_L4X4 requires four configured OpenCode servers, "
        f"got {server_count}"
    )
model_id = str(getattr(CFG, "ENSEMBLE_OPENCODE_MODEL_ID", "qwen3.8-27b-ud-q4-k-xl"))
processes = []
process_handles = []
endpoints = []
for gpu in range(server_count):
    port = 8085 + gpu
    log_path = working / f"llama-server-gpu{gpu}.log"
    command = [
        str(llama_server), "--model", str(gguf), "--host", "127.0.0.1", "--port", str(port),
        "--alias", model_id, "--ctx-size",
        str(getattr(
            CFG,
            "ENSEMBLE_OPENCODE_SERVER_CONTEXT_SIZE",
            getattr(CFG, "ENSEMBLE_OPENCODE_CONTEXT_SIZE", 65536),
        )),
        "--n-gpu-layers", "999", "--flash-attn", "on", "--cache-type-k",
        str(getattr(CFG, "ENSEMBLE_OPENCODE_KV_CACHE_TYPE", "q8_0")),
        "--cache-type-v", str(getattr(CFG, "ENSEMBLE_OPENCODE_KV_CACHE_TYPE", "q8_0")),
        "--batch-size", str(getattr(CFG, "ENSEMBLE_OPENCODE_SERVER_BATCH_SIZE", 2048)),
        "--ubatch-size", str(getattr(CFG, "ENSEMBLE_OPENCODE_SERVER_UBATCH_SIZE", 512)),
        "--threads", "4", "--parallel",
        str(getattr(CFG, "ENSEMBLE_OPENCODE_SERVER_PARALLEL", 1)),
        "--cont-batching", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2",
        "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.0",
        "--repeat-penalty", "1.0", "--presence-penalty", "0.0", "--offline", "--jinja",
        "--reasoning", "on", "--reasoning-format", "deepseek", "--reasoning-effort",
        str(getattr(
            CFG,
            "ENSEMBLE_OPENCODE_SERVER_REASONING_EFFORT",
            getattr(CFG, "ENSEMBLE_OPENCODE_VARIANT", "xhigh"),
        )),
        "--reasoning-budget",
        str(getattr(CFG, "ENSEMBLE_OPENCODE_AGENT_REASONING_BUDGET", 8192)),
        "--no-reasoning-preserve",
    ]
    log = log_path.open("w")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["LD_LIBRARY_PATH"] = runtime_ld_library_path
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
    process_handles.append(process)
    processes.append({"gpu": gpu, "pid": process.pid, "port": port, "log": str(log_path)})
    endpoints.append(f"http://127.0.0.1:{port}")

ready = set()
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
def server_startup_diagnostics() -> str:
    diagnostics = []
    for record, process in zip(processes, process_handles):
        log_path = Path(record["log"])
        tail = log_path.read_text(errors="replace")[-8000:] if log_path.is_file() else "<missing>"
        diagnostics.append(
            f"gpu={record['gpu']} pid={record['pid']} rc={process.poll()} log_tail:\n{tail}"
        )
    return "\n\n".join(diagnostics)

if not ready:
    raise RuntimeError(
        "No Qwen3.8 llama.cpp server became ready. Diagnostics:\n" + server_startup_diagnostics()
    )
endpoints = [endpoint for endpoint in endpoints if endpoint in ready]
if len(endpoints) != server_count:
    message = (
        f"Only {len(endpoints)}/{server_count} Qwen3.8 OpenCode servers became ready. "
        "Diagnostics:\n" + server_startup_diagnostics()
    )
    if bool(getattr(CFG, "ENSEMBLE_OPENCODE_REQUIRE_L4X4", True)):
        raise RuntimeError(message)
    print("WARNING: " + message)
sandbox_python_bin = Path(sys.executable).resolve()
system_usr = Path("/usr").resolve()
try:
    sandbox_python_bin.relative_to(system_usr)
    sandbox_python_prefix = None
except ValueError:
    sandbox_python_prefix = Path(sys.prefix).resolve()
    if (
        not sandbox_python_prefix.is_dir()
        or sandbox_python_prefix in {Path("/"), Path("/opt"), Path("/usr"), Path("/kaggle")}
    ):
        raise RuntimeError(
            f"refusing broad or missing PRoot Python prefix: {sandbox_python_prefix}"
        )
    try:
        sandbox_python_bin.relative_to(sandbox_python_prefix)
    except ValueError as exc:
        raise RuntimeError(
            "the active Python interpreter must resolve inside sys.prefix for PRoot"
        ) from exc
state = {
    "model_id": model_id,
    "gguf": str(gguf),
    "opencode_bin": str(opencode_bin),
    "bwrap_bin": str(bwrap_bin),
    "proot_bin": str(proot_bin),
    "proot_lib_dir": str(runtime_dir),
    "sandbox_python_bin": str(sandbox_python_bin),
    "sandbox_python_prefix": (
        str(sandbox_python_prefix) if sandbox_python_prefix is not None else None
    ),
    "runtime_bundle": {
        "manifest": str(runtime_manifest_path),
        "manifest_sha256": sha256(runtime_manifest_path),
        "assets": verified_runtime_assets,
        "proot_hardening": runtime_manifest["proot_build"],
    },
    "proot_allow_bash_requested": bool(
        getattr(CFG, "ENSEMBLE_OPENCODE_PROOT_ALLOW_BASH", False)
    ),
    "llama_server": str(llama_server),
    "endpoints": endpoints,
    "processes": processes,
}
(working / "opencode_server_state.json").write_text(json.dumps(state, indent=2) + "\n")
print("Ready OpenCode servers:", endpoints)
''')


def _fallback_cell() -> dict:
    return _code(r'''import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import settings as CFG
from src.modules.opencode_arc_runner import (
    PROOT_NETWORK_POLICY,
    PROOT_RUNTIME_WRITE_DENIED_MARKER,
    build_proot_python_runtime_probe_command,
    build_proot_sandbox_command,
    build_landlock_sandbox_command,
    proot_launcher_env,
)

working = Path("/kaggle/working")
plan = json.loads((working / "opencode_fallback_plan.json").read_text())
planned_jobs = plan.get("jobs") if isinstance(plan, dict) else None
if not isinstance(planned_jobs, list):
    raise RuntimeError("OpenCode fallback plan is missing its atomic task jobs")
planned_task_ids = [
    str(job.get("task_id"))
    for job in planned_jobs
    if isinstance(job, dict) and isinstance(job.get("task_id"), str) and job.get("task_id")
]
if len(planned_task_ids) != len(planned_jobs) or len(set(planned_task_ids)) != len(planned_task_ids):
    raise RuntimeError("OpenCode fallback plan has missing or duplicate task IDs")
server_state = json.loads((working / "opencode_server_state.json").read_text())
clock = json.loads((working / "nvarc_opencode_clock.json").read_text())
remaining_seconds = max(0, int(float(clock["hard_stop"]) - time.time()))
bundled_bwrap = Path(server_state.get("bwrap_bin") or "/usr/bin/bwrap")
bwrap_candidates = []
for candidate in (bundled_bwrap, Path("/usr/bin/bwrap")):
    if candidate.is_file() and candidate not in bwrap_candidates:
        bwrap_candidates.append(candidate)
bwrap = bwrap_candidates[0] if bwrap_candidates else bundled_bwrap
proot = Path(server_state.get("proot_bin") or "/usr/bin/proot")
proot_lib_dir = Path(server_state.get("proot_lib_dir") or proot.parent)
sandbox_python_value = server_state.get("sandbox_python_bin")
if not isinstance(sandbox_python_value, str) or not sandbox_python_value:
    raise RuntimeError("server state is missing the discovered sandbox Python interpreter")
sandbox_python_bin = Path(sandbox_python_value).resolve()
sandbox_python_prefix_value = server_state.get("sandbox_python_prefix")
sandbox_python_prefix = (
    Path(sandbox_python_prefix_value).resolve()
    if isinstance(sandbox_python_prefix_value, str) and sandbox_python_prefix_value
    else None
)
requested_network_mode = str(
    getattr(CFG, "ENSEMBLE_OPENCODE_SANDBOX_NETWORK_MODE", "auto")
).lower()
runtime_bundle = server_state.get("runtime_bundle")
if not isinstance(runtime_bundle, dict):
    raise RuntimeError("server state is missing verified runtime-bundle evidence")
proot_hardening = runtime_bundle.get("proot_hardening")
if not isinstance(proot_hardening, dict):
    raise RuntimeError("server state is missing PRoot hardening metadata")
proot_self_test = proot_hardening.get("self_test")
if (
    not isinstance(proot_self_test, dict)
    or proot_self_test.get("foreign_proc_fd_blocked") is not True
    or not isinstance(proot_hardening.get("patch"), str)
    or not isinstance(proot_hardening.get("hardening"), str)
):
    raise RuntimeError("runtime manifest does not prove patched PRoot foreign-proc hardening")


def probe_bwrap(binary, network_mode):
    command = [
        str(binary), "--die-with-parent", "--new-session", "--unshare-user",
    ]
    if network_mode == "isolated":
        command.append("--unshare-net")
    command.extend([
        "--unshare-pid", "--unshare-ipc", "--unshare-uts", "--cap-drop", "ALL",
        "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
        "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
        "--ro-bind", "/etc", "/etc", "--proc", "/proc", "--dev", "/dev",
        "--tmpfs", "/tmp", "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
        "/usr/bin/python3", "-c", "import socket; s=socket.socket(); "
        "s.bind(('127.0.0.1',0)); print('sandbox probe ok')",
    ])
    return subprocess.run(command, capture_output=True, text=True)


def probe_proot_python_runtime(binary):
    scratch = working / "proot-python-runtime-probe"
    scratch.mkdir(parents=True, exist_ok=True)
    command = build_proot_python_runtime_probe_command(
        scratch_dir=scratch,
        proot_bin=str(binary),
        trusted_python_bin=sandbox_python_bin,
        trusted_python_prefix=sandbox_python_prefix,
        proot_exposes_host_proc=True,
    )
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        env=proot_launcher_env(proot_lib_dir),
    )


def probe_proot_hidden_paths(binary):
    scratch = working / "proot-sandbox-probe"
    scratch.mkdir(parents=True, exist_ok=True)
    canary = working / ".proot-foreign-fd-canary"
    canary.write_text("ARC_PROOT_FOREIGN_FD_CANARY\n")
    with canary.open("rb") as held:
        foreign_fd = f"/proc/{os.getpid()}/fd/{held.fileno()}"
        source = (
            "import os\n"
            "from pathlib import Path\n"
            "assert Path('/workspace').is_dir()\n"
            "assert Path('/proc/self/maps').is_file()\n"
            "for hidden in ('/kaggle/input','/home','/root','/media'):\n"
            " assert not Path(hidden).exists(), hidden\n"
            "print('PROOT_HIDDEN_PATHS_BLOCKED=true')\n"
            f"foreign=Path({foreign_fd!r})\n"
            "try:\n"
            " foreign.read_bytes()\n"
            "except PermissionError:\n"
            " pass\n"
            "else:\n"
            " raise AssertionError('foreign proc fd was readable')\n"
            "print('PROOT_FOREIGN_PROC_FD_BLOCKED=true')\n"
        )
        command = build_proot_sandbox_command(
            scratch_dir=scratch,
            command=[str(sandbox_python_bin), "-c", source],
            proot_bin=str(binary),
            network_policy=PROOT_NETWORK_POLICY,
            expose_host_proc_to_trusted_command=True,
            trusted_python_bin=sandbox_python_bin,
            trusted_python_prefix=sandbox_python_prefix,
        )
        return subprocess.run(
            command,
            capture_output=True,
            text=True,
            env=proot_launcher_env(proot_lib_dir),
        )


def probe_landlock():
    """Prove both Landlock host-path denial and the needed loopback capability."""
    scratch = working / "landlock-sandbox-probe"
    scratch.mkdir(parents=True, exist_ok=True)
    canary = working / ".landlock-foreign-path-canary"
    canary.write_text("ARC_LANDLOCK_FOREIGN_PATH_CANARY\n")
    listener = __import__("socket").socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    source = (
        "import socket\n"
        "from pathlib import Path\n"
        f"foreign=Path({str(canary)!r})\n"
        "try:\n"
        " foreign.read_bytes()\n"
        "except PermissionError:\n"
        " print('LANDLOCK_FOREIGN_PATH_BLOCKED=true')\n"
        "else:\n"
        " raise AssertionError('Landlock allowed a foreign host path')\n"
        f"socket.create_connection(('127.0.0.1', {port}), timeout=3).close()\n"
        "print('LANDLOCK_LOOPBACK_ALLOWED=true')\n"
    )
    try:
        command = build_landlock_sandbox_command(
            scratch_dir=scratch,
            command=["/usr/bin/python3", "-c", source],
            allow_connect_ports=(port,),
            env={"PATH": "/usr/bin:/bin"},
        )
        return subprocess.run(command, capture_output=True, text=True)
    finally:
        listener.close()


network_modes = (
    ["isolated", "host", "landlock", "proot"]
    if requested_network_mode == "auto"
    else [requested_network_mode]
)
sandbox_network_mode = None
probe_errors = {}
for candidate_mode in network_modes:
    if candidate_mode == "landlock":
        try:
            probe = probe_landlock()
        except Exception as exc:
            probe_errors["landlock"] = f"{type(exc).__name__}: {exc}"
            continue
        if (
            probe.returncode == 0
            and "LANDLOCK_FOREIGN_PATH_BLOCKED=true" in probe.stdout
            and "LANDLOCK_LOOPBACK_ALLOWED=true" in probe.stdout
        ):
            sandbox_network_mode = "landlock"
            server_state["sandbox_probe_evidence"] = {
                "mode": "landlock",
                "foreign_path_blocked": True,
                "loopback_allowed": True,
                "output": (probe.stdout + probe.stderr)[-2000:],
            }
            break
        probe_errors["landlock"] = (probe.stdout + probe.stderr)[-4000:]
        continue
    if candidate_mode == "proot":
        if not proot.is_file():
            probe_errors["proot"] = f"PRoot binary unavailable: {proot}"
            continue
        try:
            runtime_probe = probe_proot_python_runtime(proot)
            hidden_probe = probe_proot_hidden_paths(proot)
        except Exception as exc:
            probe_errors[f"proot:{proot}"] = f"{type(exc).__name__}: {exc}"
            continue
        if (
            runtime_probe.returncode == 0
            and PROOT_RUNTIME_WRITE_DENIED_MARKER in runtime_probe.stdout
            and hidden_probe.returncode == 0
            and "PROOT_FOREIGN_PROC_FD_BLOCKED=true" in hidden_probe.stdout
            and "PROOT_HIDDEN_PATHS_BLOCKED=true" in hidden_probe.stdout
        ):
            sandbox_network_mode = "proot"
            server_state["sandbox_probe_evidence"] = {
                "mode": "proot",
                "foreign_proc_fd_blocked": True,
                "hidden_paths_blocked": True,
                "python_runtime_write_denied": True,
                "sandbox_python_bin": str(sandbox_python_bin),
                "sandbox_python_prefix": (
                    str(sandbox_python_prefix) if sandbox_python_prefix is not None else None
                ),
                "manifest_self_test": proot_self_test,
                "patch": proot_hardening["patch"],
                "hardening": proot_hardening["hardening"],
                "python_runtime_output": (runtime_probe.stdout + runtime_probe.stderr)[-2000:],
                "hidden_path_output": (hidden_probe.stdout + hidden_probe.stderr)[-2000:],
            }
            break
        probe_errors[f"proot-runtime:{proot}"] = (
            runtime_probe.stdout + runtime_probe.stderr
        )[-2000:]
        probe_errors[f"proot-hidden-paths:{proot}"] = (
            hidden_probe.stdout + hidden_probe.stderr
        )[-2000:]
        continue
    if candidate_mode not in {"isolated", "host"}:
        raise ValueError(f"invalid ENSEMBLE_OPENCODE_SANDBOX_NETWORK_MODE={candidate_mode!r}")
    if not bwrap_candidates:
        probe_errors[candidate_mode] = "bubblewrap binary unavailable"
        continue
    for candidate_bwrap in bwrap_candidates:
        try:
            probe = probe_bwrap(candidate_bwrap, candidate_mode)
        except Exception as exc:
            probe_errors[f"{candidate_mode}:{candidate_bwrap}"] = (
                f"{type(exc).__name__}: {exc}"
            )
            continue
        if probe.returncode == 0:
            bwrap = candidate_bwrap
            sandbox_network_mode = candidate_mode
            break
        probe_errors[f"{candidate_mode}:{candidate_bwrap}"] = (
            probe.stdout + probe.stderr
        )[-2000:]
    if sandbox_network_mode is not None:
        break
if sandbox_network_mode is None:
    raise RuntimeError(f"no filesystem sandbox available: {probe_errors}")
hardening_probe_passed = bool(
    (server_state.get("sandbox_probe_evidence") or {}).get("foreign_proc_fd_blocked")
    and (server_state.get("sandbox_probe_evidence") or {}).get("hidden_paths_blocked")
    and (server_state.get("sandbox_probe_evidence") or {}).get("python_runtime_write_denied")
)
proot_allow_bash = bool(
    sandbox_network_mode == "proot"
    and hardening_probe_passed
    and getattr(CFG, "ENSEMBLE_OPENCODE_PROOT_ALLOW_BASH", False)
)
if sandbox_network_mode == "proot" and bool(
    getattr(CFG, "ENSEMBLE_OPENCODE_PROOT_ALLOW_BASH", False)
) and not hardening_probe_passed:
    raise RuntimeError("refusing PRoot shell policy without a passing foreign-proc hardening probe")
server_state["sandbox_network_mode"] = sandbox_network_mode
server_state["proot_allow_bash_effective"] = proot_allow_bash
(working / "opencode_server_state.json").write_text(json.dumps(server_state, indent=2) + "\n")
print("OpenCode filesystem sandbox enabled; mode:", sandbox_network_mode)


def attach_fallback_hardening_evidence(records_path):
    """Annotate wrapper-owned records after it has checkpointed them."""
    if not records_path.is_file():
        return
    try:
        payload = json.loads(records_path.read_text())
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(payload, dict):
        return
    metadata = payload.setdefault("metadata", {})
    if not isinstance(metadata, dict):
        return
    metadata["runtime_bundle"] = runtime_bundle
    metadata["sandbox_probe_evidence"] = server_state.get("sandbox_probe_evidence")
    metadata["proot_allow_bash_requested"] = bool(
        getattr(CFG, "ENSEMBLE_OPENCODE_PROOT_ALLOW_BASH", False)
    )
    metadata["proot_allow_bash_effective"] = proot_allow_bash
    metadata["sandbox_python_bin"] = str(sandbox_python_bin)
    metadata["sandbox_python_prefix"] = (
        str(sandbox_python_prefix) if sandbox_python_prefix is not None else None
    )
    temporary = records_path.with_name(records_path.name + ".hardening.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(records_path)

if plan.get("jobs") and remaining_seconds > int(getattr(CFG, "ENSEMBLE_FINAL_BUFFER_SECONDS", 600)) + 60:
    final_buffer_seconds = int(getattr(CFG, "ENSEMBLE_FINAL_BUFFER_SECONDS", 600))
    fallback_timeout_seconds = max(1, remaining_seconds - final_buffer_seconds)
    command = [
        sys.executable, "-u", "scripts/run_nvarc_opencode_fallback.py",
        "--challenges", str(CFG.challenges_path()),
        "--nvarc-submission", str(working / "nvarc_submission.json"),
        "--nvarc-output-dir", str(CFG.OUTPUT_DIR),
        "--slot-report", str(working / "nvarc_slot_report.json"),
        "--output", str(working / "submission.json"),
        "--records-output", str(working / "opencode_fallback_records.json"),
        "--scratch-root", str(working / "opencode-workspaces"),
        "--base-urls", ",".join(server_state["endpoints"]),
        "--model-id", str(server_state["model_id"]),
        "--opencode-variant",
        str(getattr(CFG, "ENSEMBLE_OPENCODE_VARIANT", "xhigh")),
        "--adaptive-first-variant",
        str(getattr(CFG, "ENSEMBLE_OPENCODE_ADAPTIVE_FIRST_VARIANT", "medium")),
        "--adaptive-second-variant",
        str(getattr(CFG, "ENSEMBLE_OPENCODE_ADAPTIVE_SECOND_VARIANT", "xhigh")),
        "--adaptive-first-stage-timeout",
        str(getattr(CFG, "ENSEMBLE_OPENCODE_ADAPTIVE_FIRST_STAGE_TIMEOUT", 900)),
        "--adaptive-second-stage-timeout",
        str(getattr(CFG, "ENSEMBLE_OPENCODE_ADAPTIVE_SECOND_STAGE_TIMEOUT", 900)),
        "--adaptive-first-max-agent-steps",
        str(getattr(CFG, "ENSEMBLE_OPENCODE_ADAPTIVE_FIRST_MAX_AGENT_STEPS", 12)),
        "--adaptive-second-max-agent-steps",
        str(getattr(CFG, "ENSEMBLE_OPENCODE_ADAPTIVE_SECOND_MAX_AGENT_STEPS", 0)),
        "--adaptive-first-reasoning-budget",
        str(getattr(CFG, "ENSEMBLE_OPENCODE_ADAPTIVE_FIRST_REASONING_BUDGET", 4096)),
        "--adaptive-second-min-remaining-seconds",
        str(getattr(CFG, "ENSEMBLE_OPENCODE_ADAPTIVE_SECOND_MIN_REMAINING_SECONDS", 60)),
        *(
            [
                "--progressive-repair-opencode-variant",
                str(CFG.ENSEMBLE_OPENCODE_PROGRESSIVE_REPAIR_VARIANT),
            ]
            if str(
                getattr(
                    CFG,
                    "ENSEMBLE_OPENCODE_PROGRESSIVE_REPAIR_VARIANT",
                    "",
                )
            ).strip()
            else []
        ),
        "--context-size", str(getattr(CFG, "ENSEMBLE_OPENCODE_CONTEXT_SIZE", 65536)),
        "--output-limit", str(getattr(CFG, "ENSEMBLE_OPENCODE_OUTPUT_LIMIT", 32768)),
        "--stage-timeout", str(getattr(CFG, "ENSEMBLE_OPENCODE_STAGE_TIMEOUT", 3600)),
        "--max-unmodified-solver-steps",
        str(getattr(CFG, "ENSEMBLE_OPENCODE_MAX_UNMODIFIED_SOLVER_STEPS", 0)),
        "--precommit-timeout",
        str(getattr(CFG, "ENSEMBLE_OPENCODE_PRECOMMIT_TIMEOUT", 360)),
        "--recovery-timeout",
        str(getattr(CFG, "ENSEMBLE_OPENCODE_RECOVERY_TIMEOUT", 1)),
        "--final-candidate-timeout",
        str(getattr(CFG, "ENSEMBLE_OPENCODE_FINAL_CANDIDATE_TIMEOUT", 1)),
        "--reconcile-output-limit",
        str(getattr(CFG, "ENSEMBLE_OPENCODE_RECONCILE_OUTPUT_LIMIT", 12288)),
        "--reconcile-timeout",
        str(getattr(CFG, "ENSEMBLE_OPENCODE_RECONCILE_TIMEOUT", 900)),
        "--precommit-reasoning-budget",
        str(getattr(CFG, "ENSEMBLE_OPENCODE_PRECOMMIT_REASONING_BUDGET", 4096)),
        "--precommit-output-limit",
        str(getattr(CFG, "ENSEMBLE_OPENCODE_PRECOMMIT_OUTPUT_LIMIT", 4096)),
        "--direct-output-limit",
        str(getattr(CFG, "ENSEMBLE_OPENCODE_DIRECT_OUTPUT_LIMIT", 16384)),
        "--direct-candidate-output-limit",
        str(getattr(CFG, "ENSEMBLE_OPENCODE_DIRECT_CANDIDATE_OUTPUT_LIMIT", 12288)),
        "--final-candidate-reasoning-budget",
        str(getattr(CFG, "ENSEMBLE_OPENCODE_FINAL_CANDIDATE_REASONING_BUDGET", 2048)),
        "--no-write-rescue-timeout",
        str(getattr(CFG, "ENSEMBLE_OPENCODE_NO_WRITE_RESCUE_TIMEOUT", 0)),
        "--no-write-rescue-variant",
        str(getattr(CFG, "ENSEMBLE_OPENCODE_NO_WRITE_RESCUE_VARIANT", "xhigh")),
        "--no-write-rescue-max-steps",
        str(getattr(CFG, "ENSEMBLE_OPENCODE_NO_WRITE_RESCUE_MAX_STEPS", 8)),
        "--concurrency", str(min(
            len(server_state["endpoints"]) * max(
                1, int(getattr(CFG, "ENSEMBLE_OPENCODE_SERVER_PARALLEL", 1))
            ),
            int(getattr(CFG, "ENSEMBLE_OPENCODE_CONCURRENCY", 4)),
        )),
        "--airv-mode", str(getattr(CFG, "ENSEMBLE_OPENCODE_AIRV_MODE", "single")),
        "--job-order", str(getattr(CFG, "ENSEMBLE_OPENCODE_JOB_ORDER", "challenge")),
        "--deadline-seconds", str(remaining_seconds),
        "--final-buffer-seconds", str(final_buffer_seconds),
        "--opencode-bin", str(server_state["opencode_bin"]),
        "--bwrap-bin", str(bwrap),
        "--proot-bin", str(proot),
        "--proot-lib-dir", str(proot_lib_dir),
        "--sandbox-python-bin", str(sandbox_python_bin),
        "--sandbox-network-mode", sandbox_network_mode,
    ]
    # The saved plan is authoritative.  In visible smoke runs it deliberately
    # contains only EVAL_ONLY_KEYS; on a competition rerun it contains every
    # routed task.  Recomputing from the full slot report without this filter
    # would silently expand a two-task smoke into all evaluation tasks.
    command.extend(["--allowed-task-ids", ",".join(planned_task_ids)])
    if sandbox_python_prefix is not None:
        command.extend(["--sandbox-python-prefix", str(sandbox_python_prefix)])
    if proot_allow_bash:
        command.append("--proot-allow-bash")
    if bool(getattr(CFG, "ENSEMBLE_OPENCODE_RECONCILE_VALID_CODE_DISCREPANCY", False)):
        command.append("--reconcile-valid-code-discrepancy")
    if bool(
        getattr(
            CFG,
            "ENSEMBLE_OPENCODE_RECONCILE_AFTER_FAILED_RUNTIME_RECOVERY",
            False,
        )
    ):
        command.append("--reconcile-after-failed-runtime-recovery")
    if bool(getattr(CFG, "ENSEMBLE_OPENCODE_SOLVER_TOOL_FIRST", False)):
        command.append("--solver-tool-first")
    if bool(getattr(CFG, "ENSEMBLE_OPENCODE_STOP_ON_TRAINING_PASS", False)):
        command.append("--stop-on-training-pass")
    if bool(
        getattr(CFG, "ENSEMBLE_OPENCODE_SOLVER_USE_PRECOMMIT_REASONING", False)
    ):
        command.append("--solver-use-precommit-reasoning")
    if bool(
        getattr(CFG, "ENSEMBLE_OPENCODE_PRECOMMIT_UNRESTRICTED_REASONING", False)
    ):
        command.append("--precommit-unrestricted-reasoning")
    if not bool(getattr(CFG, "ENSEMBLE_OPENCODE_PRECOMMIT_FORMAT_REPAIR", True)):
        command.append("--no-precommit-format-repair")
    if bool(getattr(CFG, "ENSEMBLE_OPENCODE_SINGLE_CODE_ONLY", False)):
        command.append("--single-code-only")
    if bool(getattr(CFG, "ENSEMBLE_OPENCODE_CODE_ONLY_PHASE2_PROMPT", False)):
        command.append("--code-only-phase2-prompt")
    if bool(getattr(CFG, "ENSEMBLE_OPENCODE_PROMPT_ONLY_TEST_INPUTS", False)):
        command.append("--prompt-only-test-inputs")
    if bool(getattr(CFG, "ENSEMBLE_OPENCODE_PROGRESSIVE_MULTIPLEX_ENDPOINTS", False)):
        command.append("--progressive-multiplex-endpoints")
    print("Starting label-free OpenCode fallback:", command)
    process = None
    try:
        process = subprocess.Popen(command, start_new_session=True)
        returncode = process.wait(timeout=fallback_timeout_seconds)
        print("OpenCode fallback return code:", returncode)
    except subprocess.TimeoutExpired:
        print(
            "OpenCode fallback reached its hard wall-clock cutoff after",
            fallback_timeout_seconds,
            "seconds; keeping the last atomically checkpointed submission.json",
        )
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait(timeout=15)
    finally:
        attach_fallback_hardening_evidence(working / "opencode_fallback_records.json")
else:
    print("Skipping OpenCode: no NVARC holes or insufficient wall time")
''')


def _final_cell() -> dict:
    return _code(r'''import json
import os
from pathlib import Path
import signal
import time

working = Path("/kaggle/working")
state_path = working / "opencode_server_state.json"
if state_path.is_file():
    state = json.loads(state_path.read_text())
    for process in state.get("processes", []):
        try:
            os.kill(int(process["pid"]), signal.SIGTERM)
        except (ProcessLookupError, PermissionError, ValueError, KeyError):
            pass
    time.sleep(2)

submission_path = working / "submission.json"
submission = json.loads(submission_path.read_text())
if not isinstance(submission, dict) or not submission:
    raise RuntimeError("submission.json is empty or invalid")
query_count = 0
for task_id, rows in submission.items():
    if not isinstance(rows, list):
        raise RuntimeError(f"submission rows invalid for {task_id}")
    for row in rows:
        query_count += 1
        if set(row) != {"attempt_1", "attempt_2"}:
            raise RuntimeError(f"attempt keys invalid for {task_id}")
print("Final submission:", submission_path, "tasks=", len(submission), "queries=", query_count)
''')


def _runtime_cell() -> dict:
    """Keep server startup, fallback, and cleanup inside one Kaggle execution cell.

    Kaggle's interactive editor can lose the queued ``Run All`` cells after a
    long server-start cell even though that cell completed successfully.  A
    saved/competition run should execute sequentially, but joining the runtime
    chain also makes interactive validation robust: once server startup begins,
    no UI queue boundary exists before fallback execution and final cleanup.
    """
    sections = (
        ("OpenCode server startup", _server_cell()),
        ("OpenCode sandbox and fallback", _fallback_cell()),
        ("OpenCode server cleanup and submission validation", _final_cell()),
    )
    source = ["import settings as CFG\n\n"]
    for index, (title, cell) in enumerate(sections):
        section = f"# --- {title} ---\n" + _text(cell["source"]).rstrip() + "\n"
        if index < 2:
            if index == 0:
                source.append("if CFG.is_rerun():\n")
            source.append(textwrap.indent(section, "    "))
        else:
            source.append("\n" + section)
    return _code("\n".join(source))


def build_notebook() -> dict:
    source = json.loads(SOURCE_NOTEBOOK.read_text(encoding="utf-8"))
    cells = [_clean_cell(cell) for cell in source["cells"][:9]]
    cells[0] = {"cell_type": "markdown", "metadata": {}, "source": _lines(INTRO)}
    cells[2]["source"] = _lines(_patch_settings(_text(cells[2]["source"])))
    cells.extend(
        [
            _embedded_files_cell(),
            _run_nvarc_cell(),
            _handoff_cell(),
            _runtime_cell(),
        ]
    )
    _with_cell_ids(cells)
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.13"},
            "kaggle": {
                "accelerator": "nvidiaL4",
                "dataSources": [],
                "isGpuEnabled": True,
                "isInternetEnabled": False,
                "language": "python",
                "sourceType": "notebook",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> int:
    for path in [SOURCE_NOTEBOOK, *EMBEDDED_FILES.values()]:
        if not path.is_file():
            raise FileNotFoundError(path)
    notebook = build_notebook()
    OUTPUT_NOTEBOOK.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    print("Wrote", OUTPUT_NOTEBOOK)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
