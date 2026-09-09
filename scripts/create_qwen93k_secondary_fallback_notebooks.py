#!/usr/bin/env python3
"""Build item-exact NVARC fallback notebooks for secondary ARC solvers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys


SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from create_qwen93k_drm_ensemble_notebook import (  # noqa: E402
    ROOT,
    SOURCE_NOTEBOOK,
    _as_text,
    _clean_cell,
    _drm_cell,
    _drm_preflight_cell,
    _lines,
    _merge_cell,
    _module_writefile_cell,
    _patch_make_submission,
    _patch_settings,
    _run_qwen_cell,
)


CODET5_OUTPUT_NOTEBOOK = ROOT / "notebooks" / "arc2026-nvarc4b-codet5large-drm-missing-only-kaggle.ipynb"
GIOTTO_OUTPUT_NOTEBOOK = ROOT / "notebooks" / "arc2026-nvarc4b-giotto-missing-only-kaggle.ipynb"
ARCHITECTS_OUTPUT_NOTEBOOK = ROOT / "notebooks" / "arc2026-nvarc4b-architects2025-drm-missing-only-kaggle.ipynb"
ARCHITECTS_OFFICIAL_NOTEBOOK = (
    ROOT
    / "external"
    / "architects_2025_official"
    / "arc-prize-2025-by-the-architects.ipynb"
)
ARCHITECTS_OFFICIAL_SHA256 = "32555c8c5522c10a3cc77490936af4d239d5b0de19aa13fe4cfbc5c032ea569e"
CODET5_REFERENCE_TTT_ITEMS = 45_000
CODET5_REFERENCE_TASK_COUNT = 120
CODET5_TTT_ITEMS_PER_TASK = CODET5_REFERENCE_TTT_ITEMS // CODET5_REFERENCE_TASK_COUNT


INTRO = {
    "codet5": """# ARC Prize 2026 — NVARC 4B → CodeT5-large → DRM

The proven Qwen 93k/NVARC 4B notebook runs first. CodeT5-large then processes
only original tasks containing NVARC slots that are genuinely missing, in
independent groups of four parent tasks. Each parent contributes 375 TTT
items once, regardless of how many test queries it contains. Width-1280 DRM
follows on any still-unfilled items, one query per cohort. A later invalid-
output phase may replace query copies or other label-free rejects if wall time
remains.

Every publish is primary-preserving and atomic: an NVARC grid remains in
`submission.json` until a distinct valid replacement has actually committed.
CodeT5 may decode answered sibling queries to preserve whole-task TTT scope,
but only the explicitly targeted missing query indices can merge back. DRM
still receives only individual unresolved items.
""",
    "giotto": """# ARC Prize 2026 — NVARC 4B → Giotto LongT5

The proven Qwen 93k/NVARC 4B notebook runs first. Giotto then processes only
synthetic single-query items whose NVARC slots are genuinely missing, using
the recovered 18.47-point V6 Giotto profile. If wall time remains, a second
phase tries label-free invalid outputs such as query copies.

Every publish is primary-preserving and atomic: an NVARC grid remains in
`submission.json` until a distinct valid Giotto replacement has committed.
Answered sibling test items are never sent to Giotto.
""",
    "architects": """# ARC Prize 2026 — NVARC 4B → official ARChitects 2025 → DRM

The proven Qwen 93k/NVARC 4B notebook runs first. The official second-place
ARChitects submission from ARC Prize 2025 then processes only original parent
tasks containing genuinely missing NVARC slots. Its two LLaDA checkpoints,
four-L4 dispatcher, output-shape model, and 128-step single-task TTT are kept
intact. Each parent is adapted once even when it has multiple test queries.
Width-1280 DRM follows on any still-unfilled items, one query per cohort.

Every publish is primary-preserving and atomic: an NVARC grid remains in
`submission.json` until a distinct valid replacement has actually committed.
ARChitects may decode answered sibling queries to preserve whole-task TTT scope,
but only explicitly targeted missing query indices can merge back. The official
runner writes to an isolated candidate file and never overwrites the live NVARC
submission. DRM still receives only individual unresolved items.
""",
}


SECONDARY_SETTINGS = f"""
# Item-exact secondary fallback controls.
ENSEMBLE_SECONDARY_MIN_START_SECONDS = 300
ENSEMBLE_SECONDARY_INVALID_MIN_SECONDS = 900
ENSEMBLE_CODET5_GROUP_SIZE = 4
ENSEMBLE_CODET5_TTT_ITEMS_PER_TASK = {CODET5_TTT_ITEMS_PER_TASK}
ENSEMBLE_DRM_AFTER_CODET5_RESERVE_SECONDS = 3600
ENSEMBLE_DRM_AFTER_ARCHITECTS_RESERVE_SECONDS = 3600
ENSEMBLE_SECONDARY_PROGRESS_POLL_SECONDS = 2.0
"""


def _patch_variant_settings(source: str) -> str:
    source = _patch_settings(source)
    marker = "ENSEMBLE_DRM_PROGRESS_POLL_SECONDS = 1.0\n"
    if marker not in source:
        raise RuntimeError("Could not find ensemble settings insertion point")
    return source.replace(marker, marker + SECONDARY_SETTINGS, 1)


def _secondary_preflight_cell(kind: str) -> dict:
    required_slug = {
        "codet5": "codet5-large",
        "giotto": "giotto-longt5-arc-model",
        "architects": "env-offline-fa274-fixed",
    }[kind]
    if kind == "architects":
        asset_probe = '''def mounted_model(owner_name: str, slug: str) -> Path | None:
    for candidate in (
        Path("/kaggle/input/models") / owner_name / slug / "Transformers/default/1",
        Path("/kaggle/input/models") / owner_name / slug / "transformers/default/1",
        Path("/kaggle/input") / slug / "transformers/default/1",
    ):
        if (candidate / "config.json").is_file():
            return candidate
    return None

architects_size_model = mounted_model(
    "dfranzen", "lladamix1400k-l45-m20-k1-gg2m-3uof4lei-size230k-4b"
)
architects_base_model = mounted_model(
    "dfranzen", "lladamix1400k-l45-m20-k1-gg2m-3uof4lei-s175k-4bit"
)
architects_wheelhouse = next((path for path in (
    Path("/kaggle/input/env-offline-fa274-fixed/wheelhouse"),
    Path("/kaggle/input/datasets/dfranzen/env-offline-fa274-fixed/wheelhouse"),
) if path.is_dir()), None)
secondary_model = architects_base_model'''
        preflight_expr = (
            "code_dataset is not None and architects_size_model is not None "
            "and architects_base_model is not None and architects_wheelhouse is not None"
        )
        success_print = '''print("ARChitects size model:", architects_size_model)
    print("ARChitects TTT model:", architects_base_model)
    print("ARChitects wheelhouse:", architects_wheelhouse)'''
    else:
        asset_probe = f'secondary_model = mounted("{required_slug}")'
        preflight_expr = "code_dataset is not None and secondary_model is not None"
        success_print = 'print("Secondary model dataset:", secondary_model)'
    source = f'''from pathlib import Path
import os

owner = (os.getenv("ARC_KAGGLE_DATASET_OWNER") or os.getenv("KAGGLE_USERNAME") or "jcole75").strip()

def mounted(slug: str) -> Path | None:
    for candidate in (
        Path("/kaggle/input") / slug,
        Path("/kaggle/input/datasets") / owner / slug,
    ):
        if candidate.exists():
            return candidate
    return None

code_dataset = mounted("arc2026-solution-code")
{asset_probe}
SECONDARY_PREFLIGHT_OK = {preflight_expr}
if SECONDARY_PREFLIGHT_OK:
    print("Secondary code dataset:", code_dataset)
    {success_print}
else:
    print(
        "Secondary preflight unavailable; preserving the committed NVARC submission.",
        "code_dataset=", code_dataset,
        "model_dataset=", secondary_model,
    )
'''
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(source),
    }


def _primary_handoff_cell(kind: str) -> dict:
    if kind == "codet5":
        phase_spec_source = '''phase_specs = []
group_size = max(1, int(getattr(CFG, "ENSEMBLE_CODET5_GROUP_SIZE", 4)))
for group_index, group_targets in enumerate(
    group_fallback_targets_by_task(target_sets["core"], group_size)
):
    phase_specs.append((f"core_group_{group_index:03d}", group_targets))'''
        challenge_writer = "write_taskwise_fallback_challenges"
        solutions_writer = "write_taskwise_fallback_solutions"
        compact_ids_source = ""
    elif kind == "architects":
        phase_spec_source = '''phase_specs = [("core", target_sets["core"])]'''
        challenge_writer = "write_taskwise_fallback_challenges"
        solutions_writer = "write_taskwise_fallback_solutions"
        compact_ids_source = ",\n        compact_ids=True"
    else:
        phase_spec_source = '''phase_specs = [("core", target_sets["core"])]
if target_sets["invalid"]:
    phase_specs.append(("invalid", target_sets["invalid"]))'''
        challenge_writer = "write_itemized_fallback_challenges"
        solutions_writer = "write_itemized_fallback_solutions"
        compact_ids_source = ""
    source = f'''import json
import os
import time
from pathlib import Path

import settings as CFG
from qwen_drm_ensemble import (
    atomic_write_json,
    classify_qwen_slots,
    empty_submission,
    group_fallback_targets_by_task,
    limit_fallback_items,
    load_json,
    load_qwen_occurrence_counts,
    prioritize_fallback_items,
    summarize_slot_report,
    write_itemized_fallback_challenges,
    write_itemized_fallback_solutions,
    write_taskwise_fallback_challenges,
    write_taskwise_fallback_solutions,
)

WORKING = Path("/kaggle/working")
FINAL_SUBMISSION = WORKING / "submission.json"
PRIMARY_SUBMISSION = WORKING / "qwen_submission.json"
SLOT_REPORT_PATH = WORKING / "qwen_slot_report.json"
PLAN_PATH = WORKING / "secondary_fallback_plan.json"
REMAINING_ROOT = WORKING / "{kind}-remaining"
CLOCK_PATH = Path(getattr(CFG, "ENSEMBLE_CLOCK_PATH", WORKING / "ensemble_clock.json"))

challenges = load_json(CFG.challenges_path())
primary = load_json(FINAL_SUBMISSION) if FINAL_SUBMISSION.is_file() else empty_submission(challenges)
atomic_write_json(PRIMARY_SUBMISSION, primary)
atomic_write_json(FINAL_SUBMISSION, primary)

occurrence_counts = load_qwen_occurrence_counts(CFG.OUTPUT_DIR)
slot_report = classify_qwen_slots(
    primary,
    challenges,
    occurrence_counts=occurrence_counts,
    min_occurrences_attempt_1=int(getattr(CFG, "ENSEMBLE_QWEN_MIN_OCCURRENCES_ATTEMPT_1", 1)),
    min_occurrences_attempt_2=int(getattr(CFG, "ENSEMBLE_QWEN_MIN_OCCURRENCES_ATTEMPT_2", 1)),
)
summary = summarize_slot_report(slot_report)
priority = prioritize_fallback_items(slot_report)
atomic_write_json(SLOT_REPORT_PATH, {{"summary": summary, "slots": slot_report}})
print("NVARC slot summary:", json.dumps(summary, indent=2))

allowed = None if CFG.is_rerun() else getattr(CFG, "EVAL_ONLY_KEYS", None)
target_sets = {{
    "core": limit_fallback_items(priority["core"], allowed),
    "invalid": limit_fallback_items(priority["invalid"], allowed),
}}
solutions = None
if not CFG.is_rerun() and os.path.exists(CFG.solutions_path()):
    solutions = load_json(CFG.solutions_path())

phases = []
codet5_ttt_items_per_task = max(
    1,
    int(getattr(CFG, "ENSEMBLE_CODET5_TTT_ITEMS_PER_TASK", {CODET5_TTT_ITEMS_PER_TASK})),
) if "{kind}" == "codet5" else 0
{phase_spec_source}
for phase_index, (phase_name, targets) in enumerate(phase_specs):
    if not targets:
        continue
    phase_root = REMAINING_ROOT / f"priority_{{phase_index}}_{{phase_name}}"
    filename = "arc-agi_test_challenges.json" if CFG.is_rerun() else "arc-agi_evaluation_challenges.json"
    challenge_path = phase_root / filename
    manifest = {challenge_writer}(
        challenges,
        targets,
        challenge_path,
        manifest_destination=phase_root / "fallback_manifest.json",
        synthetic_prefix=f"{kind}_{{phase_index}}_{{phase_name}}"{compact_ids_source},
    )
    if solutions is not None:
        {solutions_writer}(
            solutions,
            manifest,
            challenge_path.with_name("arc-agi_evaluation_solutions.json"),
        )
    parent_task_count = int(manifest.get("task_count") or len(manifest["order"]))
    phases.append({{
        "index": phase_index,
        "name": phase_name,
        "challenge_path": str(challenge_path),
        "manifest_path": manifest["manifest_path"],
        "task_ids": manifest["order"],
        "task_count": parent_task_count,
        "target_count": int(manifest.get("target_count") or len(manifest["order"])),
        "test_item_count": int(manifest.get("test_item_count") or len(manifest["order"])),
        "ttt_items_per_task": codet5_ttt_items_per_task or None,
        "ttt_item_budget": codet5_ttt_items_per_task * parent_task_count if codet5_ttt_items_per_task else None,
        "output_dir": str(WORKING / "{kind}-output" / f"priority_{{phase_index}}_{{phase_name}}"),
    }})

clock = load_json(CLOCK_PATH) if CLOCK_PATH.is_file() else {{}}
hard_stop = float(clock.get("hard_stop") or (time.time() + 3.5 * 3600))
if "{kind}" == "codet5":
    drm_reserve = int(getattr(CFG, "ENSEMBLE_DRM_AFTER_CODET5_RESERVE_SECONDS", 3600))
elif "{kind}" == "architects":
    drm_reserve = int(getattr(CFG, "ENSEMBLE_DRM_AFTER_ARCHITECTS_RESERVE_SECONDS", 3600))
else:
    drm_reserve = 0
stage_hard_stop = hard_stop - drm_reserve
plan = {{
    "format_version": 1,
    "kind": "{kind}",
    "status": "ready" if phases else "skipped",
    "phases": phases,
    "hard_stop": hard_stop,
    "stage_hard_stop": stage_hard_stop,
    "drm_reserve_seconds": drm_reserve,
    "min_start_seconds": int(getattr(CFG, "ENSEMBLE_SECONDARY_MIN_START_SECONDS", 300)),
    "invalid_min_seconds": int(getattr(CFG, "ENSEMBLE_SECONDARY_INVALID_MIN_SECONDS", 900)),
    "code_runtime_root": str(WORKING / "secondary-runtime"),
}}
atomic_write_json(PLAN_PATH, plan)
print("Secondary fallback plan:", json.dumps(plan, indent=2))
'''
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(source),
    }


def _extract_solution_code_cell() -> dict:
    source = r'''from pathlib import Path
import os
import shutil
import zipfile

owner = (os.getenv("ARC_KAGGLE_DATASET_OWNER") or os.getenv("KAGGLE_USERNAME") or "jcole75").strip()
dataset_candidates = [
    Path("/kaggle/input/arc2026-solution-code"),
    Path("/kaggle/input/datasets") / owner / "arc2026-solution-code",
]
dataset_root = next((path for path in dataset_candidates if path.exists()), None)
runtime_root = Path("/kaggle/working/secondary-runtime")
SECONDARY_RUNTIME_READY = False
try:
    if dataset_root is None:
        raise FileNotFoundError(f"Code dataset not mounted; checked {dataset_candidates}")
    if runtime_root.exists():
        shutil.rmtree(runtime_root)
    runtime_root.mkdir(parents=True)
    for name in ("src", "scripts", "external", "data", "docs", "tools"):
        archive = dataset_root / f"{name}.zip"
        directory = dataset_root / name
        if archive.is_file():
            with zipfile.ZipFile(archive) as handle:
                handle.extractall(runtime_root)
        elif directory.is_dir():
            shutil.copytree(directory, runtime_root / name)
    for name in ("requirements.txt", "pyproject.toml", "Makefile"):
        source_path = dataset_root / name
        if source_path.is_file():
            shutil.copy2(source_path, runtime_root / name)
    if not (runtime_root / "src" / "main.py").is_file():
        raise FileNotFoundError(f"Secondary runtime is incomplete: {runtime_root}")
    SECONDARY_RUNTIME_READY = True
    print("Prepared secondary runtime:", runtime_root)
except Exception as exc:
    print("Secondary runtime unavailable; preserving committed NVARC output:", exc)
'''
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(source),
    }


def _secondary_supervisor_cell(kind: str) -> dict:
    if kind == "codet5":
        remap_function = "remap_taskwise_fallback_candidates"
        model_env = '''
        "MODEL_CONFIG_MODULES": "codet5_large",
        "CODET5_LARGE_MODEL_PATH": "/kaggle/input/codet5-large",
        "GROUP_SIZE": "4",
        "GLOBAL_TTT_SAMPLES": str(phase["ttt_item_budget"]),
        "CODET5_TTT_ITEMS": str(phase["ttt_item_budget"]),
        "CODET5_GROUP_ITEMIZED_TEST_ITEMS": "true",
        "CODET5_DEDUPLICATE_TTT_KEYS": "true",
        "GLOBAL_INF_SAMPLES": "5000",
        "CODET5_PROMPT_FORMAT": "legacy",
        "CODET5_GENERATION_MODE": "standard",
        "CODET5_USE_NOTEBOOK_RUNNER": "false",
        "CODET5_NVARC_NOTEBOOK_RERANK_ENABLED": "false",
        "CODET5_NVARC_NOTEBOOK_NUM_GUESSES": "2",
        "CODET5_USE_BF16_TRAINING": "true",
        "CODET5_USE_MIXED_PRECISION_INFERENCE": "true",
        "CODET5_EVAL_BATCH_SIZE": "8",
        "CODET5_LEARNING_RATE": "2e-5",
        "CODET5_LEFT_TRUNCATION": "true",
'''
    else:
        remap_function = "remap_itemized_fallback_candidates"
        model_env = '''
        "MODEL_CONFIG_MODULES": "giotto_longt5_submission_best",
        "GIOTTO_LONGT5_MODEL_PATH": "/kaggle/input/giotto-longt5-arc-model",
        "GROUP_SIZE": "0",
        "GIOTTO_MAX_INPUT_LENGTH": "4096",
        "GIOTTO_MAX_TARGET_LENGTH": "1000",
        "GIOTTO_MAX_GENERATION_LENGTH": "1000",
        "GIOTTO_TRAIN_BATCH_SIZE": "4",
        "GIOTTO_MAX_TRAIN_BATCH_SIZE": "4",
        "GIOTTO_GRADIENT_ACCUMULATION_STEPS": "2",
        "GIOTTO_USE_GRADIENT_CHECKPOINTING": "true",
        "GIOTTO_USE_BF16": "true",
        "GIOTTO_USE_FP16": "false",
        "GIOTTO_EVAL_BATCH_SIZE": "8",
        "GIOTTO_NUM_PROCS": "4",
        "GIOTTO_FORCE_SINGLE_WORKER": "false",
        "GIOTTO_DISABLE_TASK_SHARDING": "false",
        "GIOTTO_GROUP_ALL_TASKS": "false",
        "GIOTTO_USE_LORA": "false",
        "GIOTTO_TRAIN_EPOCHS": "1",
        "GIOTTO_GENERATION_NUM_VIEWS": "40",
        "GIOTTO_GENERATION_BEAM_SIZE": "2",
        "GIOTTO_GENERATION_TRAVERSAL": "row_by_row",
        "GIOTTO_RETURN_TOP_K": "2",
        "GIOTTO_RERANK_POLICY": "score_first",
        "GIOTTO_TTT_USE_ALL_D4": "true",
        "GIOTTO_TTT_COLOR_PERMUTATIONS": "8",
        "GIOTTO_TTT_DEMO_REORDERS": "4",
        "GIOTTO_TTT_TRAVERSALS": "row_by_row",
        "GIOTTO_TTT_MAX_ITEMS": "0",
        "GIOTTO_MAX_SUPPORT_PAIRS": "1",
        "GIOTTO_TTT_MAX_SUPPORT_PAIRS": "1",
        "GIOTTO_INFERENCE_MAX_SUPPORT_PAIRS": "1",
        "GIOTTO_SCORING_USE_D4": "true",
        "GIOTTO_SCORING_TRAVERSALS": "row_by_row",
        "GIOTTO_SCORING_CANDIDATE_LIMIT": "0",
        "GIOTTO_CANDIDATE_POOL_TOP_K": "0",
        "GIOTTO_ADAPTIVE_ENABLED": "false",
        "GIOTTO_DEADLINE_GUARD_SECONDS": "180",
        "GIOTTO_SUBPROCESS_RESERVE_SECONDS": "60",
'''
    source = f'''import os
from pathlib import Path
import subprocess
import sys
import time

import settings as CFG
from qwen_drm_ensemble import (
    atomic_write_json,
    combine_fallback_candidate_maps,
    load_json,
    merge_qwen_with_fallback_candidates,
    remap_itemized_fallback_candidates,
    remap_taskwise_fallback_candidates,
)

WORKING = Path("/kaggle/working")
PLAN_PATH = WORKING / "secondary_fallback_plan.json"
PRIMARY_PATH = WORKING / "qwen_submission.json"
SLOT_REPORT_PATH = WORKING / "qwen_slot_report.json"
FINAL_PATH = WORKING / "submission.json"
CANDIDATE_PATH = WORKING / "pre_drm_fallback_candidates.json"
STATS_PATH = WORKING / "secondary_merge_stats.json"

plan = load_json(PLAN_PATH)
primary = load_json(PRIMARY_PATH)
challenges = load_json(CFG.challenges_path())
slot_report = load_json(SLOT_REPORT_PATH)["slots"]
runtime_root = Path(plan["code_runtime_root"])
if not (runtime_root / "src" / "main.py").is_file():
    print("Secondary runtime is not ready; skipping all fallback phases.", flush=True)
    plan["phases"] = []
poll_seconds = float(getattr(CFG, "ENSEMBLE_SECONDARY_PROGRESS_POLL_SECONDS", 2.0))
revision = 0

def committed_candidate_maps():
    maps = []
    committed = 0
    for phase in plan.get("phases", []):
        submission_path = Path(phase["output_dir"]) / "submission.json"
        manifest_path = Path(phase["manifest_path"])
        if not submission_path.is_file() or not manifest_path.is_file():
            continue
        try:
            maps.append({remap_function}(load_json(submission_path), manifest_path))
            committed += 1
        except Exception as exc:
            print("Ignoring incomplete secondary snapshot:", submission_path, exc, flush=True)
    return maps, committed

def publish(trigger: str, phase_name: str | None):
    global revision
    maps, committed = committed_candidate_maps()
    combined = combine_fallback_candidate_maps(maps)
    merged, stats = merge_qwen_with_fallback_candidates(primary, combined, challenges, slot_report)
    revision += 1
    stats.update({{
        "kind": "{kind}",
        "revision": revision,
        "trigger": trigger,
        "phase": phase_name,
        "committed_phase_count": committed,
        "candidate_item_count": len(combined),
        "published_unix": time.time(),
    }})
    atomic_write_json(CANDIDATE_PATH, combined)
    atomic_write_json(FINAL_PATH, merged)
    atomic_write_json(STATS_PATH, stats)
    print("Published secondary fallback:", stats, flush=True)

publish("before_secondary", None)
stage_hard_stop = float(plan["stage_hard_stop"])
for phase in plan.get("phases", []):
    phase_name = str(phase["name"])
    remaining = int(stage_hard_stop - time.time())
    required = int(plan["invalid_min_seconds"] if phase_name.startswith("invalid") else plan["min_start_seconds"])
    if remaining <= required:
        print("Skipping secondary phase for insufficient runway:", phase_name, remaining, required, flush=True)
        break
    output_dir = Path(phase["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    submission_path = output_dir / "submission.json"
    env = os.environ.copy()
    pythonpath = str(runtime_root)
    if env.get("PYTHONPATH"):
        pythonpath += os.pathsep + env["PYTHONPATH"]
    env.update({{
        "PYTHONPATH": pythonpath,
        "ARC_DATA_PATH": str(phase["challenge_path"]),
        "DATA_PATH": str(phase["challenge_path"]),
        "TEST_MODE": "false",
        "DETECT_TEST_MODE_ID": "false",
        "TOTAL_TIME_MINUTES": str(max(1, (remaining - 120) // 60)),
        "BUFFER_TIME_MINUTES": "2",
        "MODEL_TIME_LIMIT_PROPORTIONAL": "false",
        "GLOBAL_TTT_ENABLED": "true",
        "SE": "1",
        "SAVE_STEPS": "2000",
        "RELOAD_PATH": str(output_dir / "model_fine_tuned"),
        "WANDB_DISABLED": "true",
        "WANDB_MODE": "disabled",
        "ARC_SKIP_GIT_CHANGES_ARCHIVE": "1",
{model_env}
    }})
    if "{kind}" == "codet5":
        print(
            "CodeT5 TTT budget:",
            phase["task_count"],
            "original task(s) ×",
            phase["ttt_items_per_task"],
            "items/task =",
            phase["ttt_item_budget"],
            "items; test queries =",
            phase["test_item_count"],
            flush=True,
        )
    print(
        "Starting {kind} phase:",
        phase_name,
        "tasks=",
        phase["task_count"],
        "targets=",
        phase["target_count"],
        "remaining=",
        remaining,
        flush=True,
    )
    process = subprocess.Popen(
        [sys.executable, "-u", "-m", "src.main"],
        cwd=str(output_dir),
        env=env,
    )
    signature = None
    while process.poll() is None:
        if submission_path.is_file():
            stat = submission_path.stat()
            current = (stat.st_mtime_ns, stat.st_size)
            if current != signature:
                publish("group_commit", phase_name)
                signature = current
        time.sleep(max(0.25, poll_seconds))
    if submission_path.is_file():
        publish("phase_final", phase_name)
    code = process.wait()
    print("Secondary phase finished:", phase_name, "return_code=", code, flush=True)
    if code != 0:
        break

publish("secondary_finished", None)
'''
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(source),
    }


def _architects_supervisor_cell() -> dict:
    source = r'''import os
from pathlib import Path
import subprocess
import sys
import time

import settings as CFG
from qwen_drm_ensemble import (
    atomic_write_json,
    combine_fallback_candidate_maps,
    load_json,
    merge_qwen_with_fallback_candidates,
    remap_taskwise_fallback_candidates,
)

WORKING = Path("/kaggle/working")
PLAN_PATH = WORKING / "secondary_fallback_plan.json"
PRIMARY_PATH = WORKING / "qwen_submission.json"
SLOT_REPORT_PATH = WORKING / "qwen_slot_report.json"
FINAL_PATH = WORKING / "submission.json"
CANDIDATE_PATH = WORKING / "pre_drm_fallback_candidates.json"
STATS_PATH = WORKING / "secondary_merge_stats.json"

plan = load_json(PLAN_PATH)
primary = load_json(PRIMARY_PATH)
challenges = load_json(CFG.challenges_path())
slot_report = load_json(SLOT_REPORT_PATH)["slots"]
runtime_root = Path(plan["code_runtime_root"])
if not (runtime_root / "src" / "main.py").is_file():
    print("Secondary runtime is not ready; skipping all ARChitects phases.", flush=True)
    plan["phases"] = []
poll_seconds = float(getattr(CFG, "ENSEMBLE_SECONDARY_PROGRESS_POLL_SECONDS", 2.0))
revision = 0

def committed_candidate_maps():
    maps = []
    committed = 0
    for phase in plan.get("phases", []):
        submission_path = Path(phase["output_dir"]) / "submission.json"
        manifest_path = Path(phase["manifest_path"])
        if not submission_path.is_file() or not manifest_path.is_file():
            continue
        try:
            maps.append(remap_taskwise_fallback_candidates(load_json(submission_path), manifest_path))
            committed += 1
        except Exception as exc:
            print("Ignoring incomplete ARChitects snapshot:", submission_path, exc, flush=True)
    return maps, committed

def publish(trigger: str, phase_name: str | None):
    global revision
    maps, committed = committed_candidate_maps()
    combined = combine_fallback_candidate_maps(maps)
    merged, stats = merge_qwen_with_fallback_candidates(primary, combined, challenges, slot_report)
    revision += 1
    stats.update({
        "kind": "architects",
        "revision": revision,
        "trigger": trigger,
        "phase": phase_name,
        "committed_phase_count": committed,
        "candidate_item_count": len(combined),
        "published_unix": time.time(),
    })
    atomic_write_json(CANDIDATE_PATH, combined)
    atomic_write_json(FINAL_PATH, merged)
    atomic_write_json(STATS_PATH, stats)
    print("Published ARChitects fallback:", stats, flush=True)

def phase_environment(phase: dict, remaining: int, gpu_id: int):
    output_dir = Path(phase["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    pythonpath = str(runtime_root)
    if env.get("PYTHONPATH"):
        pythonpath += os.pathsep + env["PYTHONPATH"]
    env.update({
        "PYTHONPATH": pythonpath,
        "ARC_DATA_PATH": str(phase["challenge_path"]),
        "DATA_PATH": str(phase["challenge_path"]),
        "TEST_MODE": "false",
        "DETECT_TEST_MODE_ID": "false",
        "TOTAL_TIME_MINUTES": str(max(1, (remaining - 120) // 60)),
        "BUFFER_TIME_MINUTES": "2",
        "MODEL_TIME_LIMIT_PROPORTIONAL": "false",
        "GLOBAL_TTT_ENABLED": "true",
        "MODEL_CONFIG_MODULES": "architects_2025",
        "ARCHITECTS_2025_MODEL_PATH": "/kaggle/input/models/dfranzen/wb55l_nemomini_fulleval/transformers/default/1",
        "GROUP_SIZE": "1",
        "ARCHITECTS_TASK_GROUP_SIZE": "1",
        "ARCHITECTS_GROUP_ITEMIZED_TEST_ITEMS": "true",
        "ARCHITECTS_LOAD_MODE": "unsloth_4bit",
        "ARCHITECTS_FAST_BACKEND": "unsloth",
        "ARCHITECTS_LOCAL_FILES_ONLY": "true",
        "ARCHITECTS_MAX_SEQ_LENGTH": "8192",
        "ARCHITECTS_MAX_TARGET_LENGTH": "1024",
        "ARCHITECTS_MAX_GENERATION_LENGTH": "1024",
        "ARCHITECTS_TRAIN_AUGS": "10",
        "ARCHITECTS_INFER_AUGS": "1",
        "ARCHITECTS_MIN_PROB": "0.13",
        "ARCHITECTS_USE_TURBO": "true",
        "ARCHITECTS_USE_AUG_SCORE": "true",
        "ARCHITECTS_NUM_GUESSES": "2",
        "ARCHITECTS_PROB_BASELINE": "0.05",
        "ARCHITECTS_PERM_AUG": "rnd_all",
        "ARCHITECTS_LEARNING_RATE": "2e-4",
        "ARCHITECTS_EMBEDDING_LEARNING_RATE": "2e-5",
        "ARCHITECTS_WEIGHT_DECAY": "0.01",
        "ARCHITECTS_OPTIM": "adamw_8bit",
        "ARCHITECTS_LR_SCHEDULER_TYPE": "cosine",
        "ARCHITECTS_WARMUP_RATIO": "0.1",
        "ARCHITECTS_GRADIENT_ACCUMULATION_STEPS": "1",
        "ARCHITECTS_LORA_R": "4",
        "ARCHITECTS_LORA_ALPHA": "16",
        "ARCHITECTS_LORA_DROPOUT": "0",
        "ARCHITECTS_LORA_USE_RSLORA": "true",
        "ARCHITECTS_USE_GRADIENT_CHECKPOINTING": "true",
        "ARCHITECTS_GENERIC_TTT_ITEMS": "0",
        "ARCHITECTS_GENERIC_INF_ITEMS": "0",
        "ARCHITECTS_UNSLOTH_TEMP": str(output_dir / "unsloth_offload"),
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": str(gpu_id),
        "SE": "1",
        "SAVE_STEPS": "2000",
        "RELOAD_PATH": str(output_dir / "model_fine_tuned"),
        "WANDB_DISABLED": "true",
        "WANDB_MODE": "disabled",
        "TOKENIZERS_PARALLELISM": "false",
        "ARC_SKIP_GIT_CHANGES_ARCHIVE": "1",
    })
    return output_dir, env

publish("before_secondary", None)
stage_hard_stop = float(plan["stage_hard_stop"])
phases = list(plan.get("phases", []))
parallel_tasks = max(1, min(4, int(getattr(CFG, "ENSEMBLE_ARCHITECTS_PARALLEL_TASKS", 4))))
stop_launching = False
for wave_start in range(0, len(phases), parallel_tasks):
    if stop_launching:
        break
    records = []
    for gpu_id, phase in enumerate(phases[wave_start : wave_start + parallel_tasks]):
        phase_name = str(phase["name"])
        remaining = int(stage_hard_stop - time.time())
        required = int(plan["min_start_seconds"])
        if remaining <= required:
            print(
                "Stopping ARChitects launches for insufficient runway:",
                phase_name,
                remaining,
                required,
                flush=True,
            )
            stop_launching = True
            break
        output_dir, env = phase_environment(phase, remaining, gpu_id)
        submission_path = output_dir / "submission.json"
        print(
            "Starting ARChitects 2025 parent phase:",
            phase_name,
            "gpu=",
            gpu_id,
            "parent_tasks=",
            phase["task_count"],
            "target_queries=",
            phase["target_count"],
            "all_test_queries=",
            phase["test_item_count"],
            "remaining=",
            remaining,
            flush=True,
        )
        process = subprocess.Popen(
            [sys.executable, "-u", "-m", "src.main"],
            cwd=str(output_dir),
            env=env,
        )
        records.append({
            "phase": phase,
            "phase_name": phase_name,
            "submission_path": submission_path,
            "process": process,
            "signature": None,
        })

    while records:
        active = []
        for record in records:
            process = record["process"]
            submission_path = record["submission_path"]
            phase_name = record["phase_name"]
            if submission_path.is_file():
                stat = submission_path.stat()
                current = (stat.st_mtime_ns, stat.st_size)
                if current != record["signature"]:
                    publish("parent_commit", phase_name)
                    record["signature"] = current
            code = process.poll()
            if code is None:
                active.append(record)
                continue
            if submission_path.is_file():
                publish("phase_final", phase_name)
            print("ARChitects parent phase finished:", phase_name, "return_code=", code, flush=True)
        records = active
        if records:
            time.sleep(max(0.25, poll_seconds))

publish("secondary_finished", None)
'''
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(source),
    }


def _replace_once(source: str, old: str, new: str, *, label: str) -> str:
    if source.count(old) != 1:
        raise RuntimeError(f"Official ARChitects patch point changed: {label}")
    return source.replace(old, new, 1)


def _official_architects_runner_source() -> str:
    """Turn the official 2025 notebook into an isolated, subset-aware runner."""
    notebook_bytes = ARCHITECTS_OFFICIAL_NOTEBOOK.read_bytes()
    actual_sha256 = hashlib.sha256(notebook_bytes).hexdigest()
    if actual_sha256 != ARCHITECTS_OFFICIAL_SHA256:
        raise RuntimeError(
            "Official ARChitects notebook hash changed: "
            f"expected {ARCHITECTS_OFFICIAL_SHA256}, got {actual_sha256}"
        )
    notebook = json.loads(notebook_bytes)
    pieces: list[str] = []
    for index, cell in enumerate(notebook.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        source = _as_text(cell.get("source", []))
        if index == 2:
            source = _replace_once(
                source,
                "run_dir = '/kaggle/run'",
                'run_dir = os.environ.get("ARCHITECTS_RUN_DIR", "/kaggle/working/architects2025-official-run")',
                label="isolated run directory",
            )
            source = _replace_once(
                source,
                "os.chdir(run_dir)",
                '''os.chdir(run_dir)
import sys
if run_dir not in sys.path:
    sys.path.insert(0, run_dir)''',
                label="generated module import path",
            )
        elif index == 3:
            source = '''# ensemble-controlled early exit
import os
import time
notebook_beg_time = time.time()
architects_stage_hard_stop = float(
    os.environ.get("ARCHITECTS_STAGE_HARD_STOP", notebook_beg_time + 12*60*60)
)
notebook_max_time = architects_stage_hard_stop
def times_up1(trip=architects_stage_hard_stop): return time.time() > trip
def times_up2(trip=architects_stage_hard_stop): return time.time() > trip
'''
        elif index == 4:
            source = "# Exact official offline packages are installed by the ensemble supervisor.\n"
        elif source.startswith("%%writefile "):
            header, body = source.split("\n", 1)
            filename = header.removeprefix("%%writefile ").strip()
            if filename == "kaggle_tools.py":
                body = _replace_once(
                    body,
                    "import os\n",
                    '''import os
ERROR_PATH = os.environ.get("ARCHITECTS_ERROR_PATH", "/kaggle/working/architects2025-official/ERROR")
SUBMISSION_PATH = os.environ.get("ARCHITECTS_OUTPUT_PATH", "/kaggle/working/architects2025-official/submission.json")
''',
                    label="isolated error paths",
                )
                body = body.replace("'/kaggle/working/ERROR'", "ERROR_PATH")
                body = body.replace("'/kaggle/working/submission.json'", "SUBMISSION_PATH")
            source = (
                "from pathlib import Path\n"
                f"Path({filename!r}).write_text({body!r}, encoding='utf-8')\n"
            )
        elif index == 11:
            source = _replace_once(
                source,
                "size_model_path = '/kaggle/input/lladamix1400k-l45-m20-k1-gg2m-3uof4lei-size230k-4b/transformers/default/1'",
                'size_model_path = os.environ["ARCHITECTS_SIZE_MODEL_PATH"]',
                label="size model path",
            )
            source = _replace_once(
                source,
                "base_model_path = '/kaggle/input/lladamix1400k-l45-m20-k1-gg2m-3uof4lei-s175k-4bit/transformers/default/1'",
                'base_model_path = os.environ["ARCHITECTS_BASE_MODEL_PATH"]',
                label="TTT model path",
            )
        elif index == 12:
            source = '''# load only the unresolved 2026 parent-task subset
import os
from arc_loader import ArcDataset
architects_input_dir = os.environ["ARCHITECTS_INPUT_DIR"]
all_datasets = ArcDataset.load_from_contest(path=architects_input_dir)
original_dataset = all_datasets.get("test") or all_datasets.get("evaluation")
if original_dataset is None:
    raise FileNotFoundError(f"No ARC challenge subset found in {architects_input_dir}")
fake_test_set = False
dataset = original_dataset
print(
    "Official ARChitects 2025 subset:",
    len(dataset.challenge),
    "parent task(s),",
    len(dataset.keys),
    "test item(s)",
)
'''
        elif index == 18:
            source = _replace_once(
                source,
                "    # configuration\n    gpus = 4",
                '''    # configuration (official 2025 four-L4, single-task TTT path)
    print("ARChitects official 2025: 4 L4 GPUs, 128 TTT steps per parent task")
    gpus = 4''',
                label="official runtime banner",
            )
        elif index == 19:
            source = _replace_once(
                source,
                "    submission_file = '/kaggle/working/submission.json'",
                '    submission_file = os.environ["ARCHITECTS_OUTPUT_PATH"]',
                label="isolated submission path",
            )
        pieces.append(f"# upstream cell {index}\n{source.rstrip()}\n")
    runner = "\n".join(pieces) + "\n"
    if "ttt_steps=128" not in runner or "gpus = 4" not in runner:
        raise RuntimeError("Official ARChitects runtime settings were not preserved")
    if "%%writefile" in runner or "!pip install" in runner:
        raise RuntimeError("Official ARChitects runner still contains notebook magics")
    compile(runner, "architects-2025-official-runner.py", "exec")
    return runner


def _architects_official_supervisor_cell() -> dict:
    runner_source = _official_architects_runner_source()
    source = r'''import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import settings as CFG
from qwen_drm_ensemble import (
    atomic_write_json,
    combine_fallback_candidate_maps,
    load_json,
    merge_qwen_with_fallback_candidates,
    remap_taskwise_fallback_candidates,
)

WORKING = Path("/kaggle/working")
PLAN_PATH = WORKING / "secondary_fallback_plan.json"
PRIMARY_PATH = WORKING / "qwen_submission.json"
SLOT_REPORT_PATH = WORKING / "qwen_slot_report.json"
FINAL_PATH = WORKING / "submission.json"
CANDIDATE_PATH = WORKING / "pre_drm_fallback_candidates.json"
STATS_PATH = WORKING / "secondary_merge_stats.json"
RUN_ROOT = WORKING / "architects2025-official"
RUNNER_PATH = RUN_ROOT / "architects_2025_official_runner.py"
VENV_PATH = RUN_ROOT / "venv"
OFFICIAL_RUNNER_SOURCE = __OFFICIAL_RUNNER_SOURCE__

plan = load_json(PLAN_PATH)
primary = load_json(PRIMARY_PATH)
challenges = load_json(CFG.challenges_path())
slot_report = load_json(SLOT_REPORT_PATH)["slots"]
revision = 0

def committed_candidate_maps():
    maps = []
    committed = 0
    for phase in plan.get("phases", []):
        submission_path = Path(phase["output_dir"]) / "submission.json"
        completion_path = Path(phase["output_dir"]) / "official_run_complete.json"
        manifest_path = Path(phase["manifest_path"])
        if (
            not submission_path.is_file()
            or not completion_path.is_file()
            or not manifest_path.is_file()
        ):
            continue
        try:
            maps.append(remap_taskwise_fallback_candidates(load_json(submission_path), manifest_path))
            committed += 1
        except Exception as exc:
            print("Ignoring incomplete official ARChitects output:", submission_path, exc, flush=True)
    return maps, committed

def publish(trigger: str):
    global revision
    maps, committed = committed_candidate_maps()
    combined = combine_fallback_candidate_maps(maps)
    merged, stats = merge_qwen_with_fallback_candidates(
        primary, combined, challenges, slot_report
    )
    revision += 1
    stats.update({
        "kind": "architects_2025_official_llada",
        "revision": revision,
        "trigger": trigger,
        "committed_phase_count": committed,
        "candidate_item_count": len(combined),
        "published_unix": time.time(),
    })
    atomic_write_json(CANDIDATE_PATH, combined)
    atomic_write_json(FINAL_PATH, merged)
    atomic_write_json(STATS_PATH, stats)
    print("Published official ARChitects 2025 fallback:", stats, flush=True)

phases = list(plan.get("phases", []))
stage_hard_stop = float(plan["stage_hard_stop"])
for phase in phases:
    phase_output = Path(phase["output_dir"])
    for stale_name in ("submission.json", "ERROR", "official_run_complete.json"):
        (phase_output / stale_name).unlink(missing_ok=True)
publish("before_secondary")

def bounded_setup_timeout() -> int:
    return max(1, int(stage_hard_stop - time.time() - 60))

run_allowed = bool(
    SECONDARY_PREFLIGHT_OK
    and SECONDARY_RUNTIME_READY
    and len(phases) == 1
    and int(stage_hard_stop - time.time()) > int(plan["min_start_seconds"])
)
if not run_allowed:
    print(
        "Skipping official ARChitects 2025; preserving NVARC output.",
        "preflight=", SECONDARY_PREFLIGHT_OK,
        "runtime=", SECONDARY_RUNTIME_READY,
        "phase_count=", len(phases),
        "seconds=", int(stage_hard_stop - time.time()),
        flush=True,
    )
else:
    phase = phases[0]
    output_dir = Path(phase["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    RUNNER_PATH.write_text(OFFICIAL_RUNNER_SOURCE, encoding="utf-8")

    install_marker = RUN_ROOT / "official_packages_installed"
    official_python = VENV_PATH / "bin" / "python"
    install_ok = install_marker.is_file() and official_python.is_file()
    if not install_ok:
        print("Creating an isolated official ARChitects Python environment...", flush=True)
        try:
            venv_result = subprocess.run(
                [sys.executable, "-m", "venv", "--system-site-packages", str(VENV_PATH)],
                check=False,
                timeout=bounded_setup_timeout(),
            )
            install_ok = venv_result.returncode == 0 and official_python.is_file()
        except subprocess.TimeoutExpired:
            install_ok = False
            print("Official ARChitects venv setup hit the stage deadline.", flush=True)
        requirements = [
            "transformers==4.51.3", "peft==0.15.2", "bitsandbytes==0.46.0",
            "trl==0.19.0", "flash_attn==2.7.4.post1", "diskcache==5.6.3",
            "pyarrow==21.0.0", "huggingface_hub==0.35.3",
            "nvidia-cuda-nvrtc-cu12==12.4.127",
            "nvidia-cuda-runtime-cu12==12.4.127",
            "nvidia-cuda-cupti-cu12==12.4.127", "nvidia-cudnn-cu12==9.1.0.70",
            "nvidia-cublas-cu12==12.4.5.8", "nvidia-cufft-cu12==11.2.1.3",
            "nvidia-curand-cu12==10.3.5.147", "nvidia-cusolver-cu12==11.6.1.9",
            "nvidia-cusparse-cu12==12.3.1.170", "nvidia-nvjitlink-cu12==12.4.127",
        ]
        command = [
            str(official_python), "-m", "pip", "install", "--no-index",
            f"--find-links={architects_wheelhouse}", *requirements,
        ]
        if install_ok:
            print("Installing the official ARChitects 2025 offline environment...", flush=True)
            try:
                install_result = subprocess.run(
                    command,
                    check=False,
                    timeout=bounded_setup_timeout(),
                )
                install_ok = install_result.returncode == 0
            except subprocess.TimeoutExpired:
                install_ok = False
                print("Official ARChitects package install hit the stage deadline.", flush=True)
        if install_ok:
            install_marker.touch()
        else:
            print("Official ARChitects package install failed; keeping NVARC output.", flush=True)

    if install_ok and time.time() < stage_hard_stop:
        submission_path = output_dir / "submission.json"
        error_path = output_dir / "ERROR"
        completion_path = output_dir / "official_run_complete.json"
        env = os.environ.copy()
        env.update({
            "ARCHITECTS_RUN_DIR": str(RUN_ROOT / "run"),
            "ARCHITECTS_INPUT_DIR": str(Path(phase["challenge_path"]).parent),
            "ARCHITECTS_OUTPUT_PATH": str(submission_path),
            "ARCHITECTS_ERROR_PATH": str(error_path),
            "ARCHITECTS_SIZE_MODEL_PATH": str(architects_size_model),
            "ARCHITECTS_BASE_MODEL_PATH": str(architects_base_model),
            "ARCHITECTS_STAGE_HARD_STOP": str(stage_hard_stop),
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "TOKENIZERS_PARALLELISM": "false",
            "WANDB_DISABLED": "true",
            "WANDB_MODE": "disabled",
        })
        print(
            "Starting official ARChitects 2025 LLaDA fallback:",
            "parent_tasks=", phase["task_count"],
            "target_queries=", phase["target_count"],
            "all_test_queries=", phase["test_item_count"],
            "ttt_steps_per_parent=128",
            "gpus=4",
            flush=True,
        )
        process = subprocess.Popen(
            [str(official_python), "-u", str(RUNNER_PATH)],
            cwd=str(RUN_ROOT),
            env=env,
            start_new_session=True,
        )
        while process.poll() is None and time.time() < stage_hard_stop:
            time.sleep(2)
        if process.poll() is None:
            print("Stopping ARChitects at the DRM reserve boundary.", flush=True)
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
        code = process.wait()
        if code == 0 and submission_path.is_file() and not error_path.exists():
            atomic_write_json(
                completion_path,
                {"return_code": code, "completed_unix": time.time()},
            )
            publish("official_run_complete")
        else:
            print(
                "Official ARChitects produced no committable replacement; keeping NVARC output.",
                "return_code=", code,
                "submission_exists=", submission_path.is_file(),
                "error_exists=", error_path.exists(),
                flush=True,
            )

publish("secondary_finished")
'''.replace("__OFFICIAL_RUNNER_SOURCE__", repr(runner_source))
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(source),
    }


def _prepare_drm_after_secondary_cell(kind: str) -> dict:
    source = r'''import json
import os
import time
from pathlib import Path

import settings as CFG
from qwen_drm_ensemble import (
    atomic_write_json,
    limit_fallback_items,
    load_json,
    prioritize_fallback_items,
    refresh_slot_report_after_fallback,
    write_itemized_fallback_challenges,
    write_itemized_fallback_solutions,
)

WORKING = Path("/kaggle/working")
PRIMARY_PATH = WORKING / "qwen_submission.json"
FINAL_PATH = WORKING / "submission.json"
ORIGINAL_REPORT_PATH = WORKING / "qwen_slot_report.json"
PLAN_PATH = WORKING / "drm_priority_plan.json"
REMAINING_ROOT = WORKING / "drm-after-codet5-remaining"
OUTPUT_ROOT = WORKING / "drm-output"

challenges = load_json(CFG.challenges_path())
primary = load_json(PRIMARY_PATH)
merged = load_json(FINAL_PATH) if FINAL_PATH.is_file() else primary
original_report = load_json(ORIGINAL_REPORT_PATH)["slots"]
slot_report = refresh_slot_report_after_fallback(primary, merged, challenges, original_report)
atomic_write_json(WORKING / "drm_after_codet5_slot_report.json", {"slots": slot_report})
priority = prioritize_fallback_items(slot_report)
allowed = None if CFG.is_rerun() else getattr(CFG, "EVAL_ONLY_KEYS", None)
queues = {
    name: limit_fallback_items(priority[name], allowed)
    for name in ("both_missing", "missing_second", "missing_first", "invalid")
}
solutions = None
if not CFG.is_rerun() and os.path.exists(CFG.solutions_path()):
    solutions = load_json(CFG.solutions_path())

phases = []
for index, name in enumerate(("both_missing", "missing_second", "missing_first", "invalid")):
    targets = queues[name]
    if not targets:
        continue
    phase_root = REMAINING_ROOT / f"priority_{index}_{name}"
    filename = "arc-agi_test_challenges.json" if CFG.is_rerun() else "arc-agi_evaluation_challenges.json"
    challenge_path = phase_root / filename
    manifest = write_itemized_fallback_challenges(
        challenges,
        targets,
        challenge_path,
        manifest_destination=phase_root / "item_manifest.json",
        synthetic_prefix=f"drm_{index}_{name}",
    )
    if solutions is not None:
        write_itemized_fallback_solutions(
            solutions,
            manifest,
            challenge_path.with_name("arc-agi_evaluation_solutions.json"),
        )
    phases.append({
        "index": index,
        "name": name,
        "task_ids": manifest["order"],
        "task_count": len(manifest["order"]),
        "challenge_path": str(challenge_path),
        "manifest_path": manifest["manifest_path"],
        "output_dir": str(OUTPUT_ROOT / f"priority_{index}_{name}"),
    })

clock_path = Path(getattr(CFG, "ENSEMBLE_CLOCK_PATH", WORKING / "ensemble_clock.json"))
clock = load_json(clock_path) if clock_path.is_file() else {}
hard_stop = float(clock.get("hard_stop") or (time.time() + 3600))
final_buffer = int(getattr(CFG, "ENSEMBLE_FINAL_BUFFER_SECONDS", 600))
remaining_seconds = max(0, int(hard_stop - time.time() - final_buffer))
plan = {
    "format_version": 2,
    "status": "ready" if phases and remaining_seconds > 180 else "skipped",
    "priority_order": ["both_missing", "missing_second", "missing_first", "invalid"],
    "phases": phases,
    "group_size": 1,
    "gpu_count": 4,
    "hard_stop": hard_stop,
    "final_buffer_seconds": final_buffer,
    "remaining_seconds_after_secondary": remaining_seconds,
}
atomic_write_json(PLAN_PATH, plan)
print("DRM-after-CodeT5 plan:", json.dumps(plan, indent=2))

for key in (
    "DRM_CHALLENGES_PATH", "DRM_DEADLINE_SECONDS", "DRM_SUBMISSION_PATH",
    "DRM_OUTPUT_DIR", "DRM_SCORE_REPORT_PATH", "DRM_PUBLIC_MAX_TASKS",
    "DRM_TTT_TASK_EPOCHS_PER_PARENT", "DRM_TTT_MAX_STEPS",
    "DRM_TTT_AUGMENTATION_POOL_PER_PARENT", "DRM_TTT_BATCH_SIZE",
    "DRM_MAX_GROUP_SIZE", "DRM_TASK_GROUP_SIZE", "DRM_AIRV_TASK_IDS",
    "DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM", "DRM_EVAL_BATCH_SIZE",
    "DRM_BALANCE_COHORT_COSTS", "DRM_CODE_DATASET_SLUG", "DRM_HYDRA_OVERRIDES",
):
    os.environ.pop(key, None)

if phases and remaining_seconds > 180:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    os.environ.update({
        "DRM_PRIORITY_PLAN_PATH": str(PLAN_PATH),
        "DRM_CHALLENGES_PATH": phases[0]["challenge_path"],
        "DRM_OUTPUT_DIR": str(OUTPUT_ROOT),
        "DRM_TASK_GROUP_SIZE": "1",
        "DRM_MAX_GROUP_SIZE": "1",
        "DRM_NUM_GPUS": "auto",
        "DRM_BALANCE_COHORT_COSTS": "false",
        "DRM_PUBLIC_MAX_TASKS": "0",
        "DRM_TTT_TASK_EPOCHS_PER_PARENT": str(int(getattr(CFG, "ENSEMBLE_DRM_TTT_EPOCHS_PER_PARENT", 3500))),
        "DRM_TTT_MAX_STEPS": str(int(getattr(CFG, "ENSEMBLE_DRM_TTT_MAX_STEPS", 1750))),
        "DRM_TTT_SAMPLING_MODE": "materialized_epochs",
        "DRM_TTT_BUDGET_MODE": "per-cohort",
        "DRM_TTT_BATCH_SIZE": str(int(getattr(CFG, "ENSEMBLE_DRM_TTT_BATCH_SIZE", 12))),
        "DRM_TTT_AUGMENTATION_POOL_PER_PARENT": "0",
        "DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM": str(int(getattr(CFG, "ENSEMBLE_DRM_AIRV", 8))),
        "DRM_EVAL_BATCH_SIZE": str(int(getattr(CFG, "ENSEMBLE_DRM_EVAL_BATCH_SIZE", 32))),
        "DRM_TTT_EMA_RATE": "0.999",
        "DRM_LR_WARMUP_FRACTION": "0.14285714285714285",
        "DRM_HYDRA_OVERRIDES": (
            "augment_train=true augment_dihedral=true augment_color=true "
            "augment_translate=true optimizer=adam_atan2 lr=6e-5 "
            "lr_min_ratio=0.1 +lr_schedule=cosine"
        ),
        "DRM_SEED": "20260817",
        "DRM_EVAL_SEED": "20260817",
        "DRM_TTT_SNAPSHOT_EVERY": "0",
        "DRM_TTT_DETERMINISTIC": "true",
        "DRM_TTT_DETERMINISTIC_SDPA_BACKEND": "flash",
        "DRM_OOM_RETRIES": "3",
        "DRM_COMPILE": "false",
        "DRM_RESUME": "true",
        "DRM_DEADLINE_BUFFER_SECONDS": "90",
        "DRM_PROGRESS_INTERVAL_SECONDS": "60",
        "DRM_WHEELHOUSE_EXTRA_SLUGS": "arc2026-drm-wheelhouse-cp311",
        "DRM_CODE_DATASET_SLUG": "arc2026-drm-w1280-code-20260817",
        "WANDB_MODE": "disabled",
        "WANDB_DISABLED": "true",
    })
else:
    os.environ.pop("DRM_PRIORITY_PLAN_PATH", None)
    print("Skipping DRM after CodeT5: no item holes or insufficient time.")
'''
    label = "CodeT5" if kind == "codet5" else "ARChitects 2025"
    source = source.replace("CodeT5", label).replace("codet5", kind)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(source),
    }


def build_notebook(kind: str) -> dict:
    if kind not in {"codet5", "giotto", "architects"}:
        raise ValueError(f"Unknown secondary fallback kind: {kind}")
    source_nb = json.loads(SOURCE_NOTEBOOK.read_text(encoding="utf-8"))
    cells = [_clean_cell(cell) for cell in source_nb.get("cells", [])]
    cells[0] = {"cell_type": "markdown", "metadata": {}, "source": _lines(INTRO[kind])}
    cells[2]["source"] = _lines(_patch_variant_settings(_as_text(cells[2]["source"])))
    cells[7]["source"] = _lines(_patch_make_submission(_as_text(cells[7]["source"])))
    cells[9] = _module_writefile_cell()
    extension = [
        _run_qwen_cell(),
        _primary_handoff_cell(kind),
        _secondary_preflight_cell(kind),
    ]
    if kind in {"codet5", "architects"}:
        extension.append(_drm_preflight_cell())
    extraction_cell = _extract_solution_code_cell()
    if kind == "giotto":
        from kaggle_giotto_storage import patch_giotto_setup_cell

        extraction_cell["source"] = _lines(patch_giotto_setup_cell(_as_text(extraction_cell["source"])))
    extension.append(extraction_cell)
    extension.append(
        _architects_official_supervisor_cell()
        if kind == "architects"
        else _secondary_supervisor_cell(kind)
    )
    if kind in {"codet5", "architects"}:
        extension.extend([_prepare_drm_after_secondary_cell(kind), _drm_cell()])
    extension.append(_merge_cell())
    cells.extend(extension)
    notebook = {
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
    # All variants share the NVARC primary; reject accidental adapter saving
    # before packaging a notebook for the constrained Kaggle filesystem.
    from kaggle_ensemble_storage import audit_nvarc_storage_policy

    audit_nvarc_storage_policy(notebook)
    return notebook


def main() -> None:
    outputs = {
        CODET5_OUTPUT_NOTEBOOK: build_notebook("codet5"),
        GIOTTO_OUTPUT_NOTEBOOK: build_notebook("giotto"),
        ARCHITECTS_OUTPUT_NOTEBOOK: build_notebook("architects"),
    }
    for path, notebook in outputs.items():
        path.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
