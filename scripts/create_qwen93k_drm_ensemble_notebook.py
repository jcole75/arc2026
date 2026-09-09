#!/usr/bin/env python3
"""Build the Qwen 93k + width-1280 DRM safe-fallback Kaggle notebook.

Qwen runs first with the 29.03 notebook recipe. DRM then fills only those
attempt slots that Qwen left empty, or that a label-free occurrence filter
vacated. The helper uploads a kernel version but does not submit.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from create_drm_w1280_best_submission_notebook import build_code as build_drm_code  # noqa: E402
from kaggle_ensemble_storage import audit_nvarc_storage_policy, patch_drm_cell  # noqa: E402


SOURCE_NOTEBOOK = ROOT / "notebooks" / "qwen-4b-93k-final-l64-128-noemb-n4-2-kaggle.ipynb"
OUTPUT_NOTEBOOK = ROOT / "notebooks" / "arc2026-qwen93k-drm-w1280-ensemble-kaggle.ipynb"
ENSEMBLE_MODULE = ROOT / "src" / "modules" / "qwen_drm_ensemble.py"

ENSEMBLE_TOTAL_SECONDS = 12 * 3600
ENSEMBLE_DRM_RESERVE_SECONDS = int(3.5 * 3600)
ENSEMBLE_FINAL_BUFFER_SECONDS = 10 * 60


INTRO_MARKDOWN = """# ARC Prize 2026 — Qwen 93k + DRM W1280 safe ensemble

Sequential L4x4 ensemble. The 93k Qwen3-4B notebook (29.03) runs first with
its original LoRA 64/128, no embed/lm_head, train-aug 4 / eval-aug 2, and
`score_kgmon` recipe. Width-1280 DRM then runs one synthetic single-query
fallback task per NVARC hole: 1750 optimizer steps, batch 12, 3500 materialized
parent epochs, Adam-Atan2/cosine 6e-5 with 1/7 warmup, EMA 0.999, and AIRV-8.
The four L4s process independent item cohorts concurrently. Items missing both
attempts are queued first, then single-slot holes, then label-free invalid
outputs such as query copies. Already-answered sibling items are excluded.

NVARC_REQUIRE_UNSLOTH_UTILITY_SOURCE and `pip-install-unsloth-flash-patch`
are required so this kernel stays on the Unsloth L4 runtime.

Qwen already abstains when DFS cannot decode a valid grid under
`MAX_SCORE = -log(0.2)`. The ensemble keeps every real Qwen attempt_1,
treats a Qwen copy of the query input as replaceable, and preserves singleton
Qwen seconds. No primary grid is removed before a distinct valid replacement
is committed. After every completed DRM item, a supervisor atomically merges
new candidates into `submission.json`. DRM copy-input fallbacks are never
written into those slots.
"""


SETTINGS_TIME_BLOCK = """# Ensemble wall clock. Qwen keeps the 29.03 per-task recipe; DRM is reserved
# a later window so empty Qwen slots can still be filled.
ENSEMBLE_TOTAL_SECONDS = 12 * 3600
ENSEMBLE_DRM_RESERVE_SECONDS = int(3.5 * 3600)
ENSEMBLE_FINAL_BUFFER_SECONDS = 10 * 60
TOTAL_RUN_SECONDS = ENSEMBLE_TOTAL_SECONDS - ENSEMBLE_DRM_RESERVE_SECONDS
TIMEOUT_SAFETY_SECONDS = 10 * 60
ENSEMBLE_CLOCK_PATH = "/kaggle/working/ensemble_clock.json"
"""

SETTINGS_FILTER_BLOCK = """
# Extra label-free Qwen slot filter applied after decoding.
# attempt_1 stays at 1 so every decoded first grid is kept, except copy-input.
# A Qwen grid that equals the query input is vacated for DRM.
# attempt_2 at 1 preserves singleton seconds; only genuinely missing, invalid,
# placeholder, or copy-input candidates are vacated.
ENSEMBLE_QWEN_MIN_OCCURRENCES_ATTEMPT_1 = 1
ENSEMBLE_QWEN_MIN_OCCURRENCES_ATTEMPT_2 = 1
# The fallback contract is item-exact: one synthetic query per DRM cohort.
ENSEMBLE_DRM_GROUP_SIZE = 1
ENSEMBLE_DRM_TTT_MAX_STEPS = 1750
ENSEMBLE_DRM_TTT_EPOCHS_PER_PARENT = 3500
ENSEMBLE_DRM_TTT_BATCH_SIZE = 12
ENSEMBLE_DRM_AIRV = 8
ENSEMBLE_DRM_EVAL_BATCH_SIZE = 32
ENSEMBLE_DRM_PROGRESS_POLL_SECONDS = 1.0
"""


def _as_text(source) -> str:
    if isinstance(source, list):
        return "".join(source)
    return str(source)


def _lines(source: str) -> list[str]:
    if source.endswith("\n"):
        return source.splitlines(keepends=True)
    return [line + "\n" for line in source.splitlines()] or [""]


def _clean_cell(cell: dict) -> dict:
    cleaned = {
        "cell_type": cell["cell_type"],
        "metadata": {},
        "source": _lines(_as_text(cell.get("source", ""))),
    }
    if cell["cell_type"] == "code":
        cleaned["execution_count"] = None
        cleaned["outputs"] = []
    return cleaned


def _patch_settings(source: str) -> str:
    old_time = "TOTAL_RUN_SECONDS = 12 * 3600\nTIMEOUT_SAFETY_SECONDS = 10 * 60\n"
    if old_time not in source:
        raise RuntimeError("Could not find Qwen TOTAL_RUN_SECONDS assignment to patch")
    source = source.replace(old_time, SETTINGS_TIME_BLOCK, 1)

    marker = 'SELECTION_ALGORITHM = "score_kgmon"\n'
    last = source.rfind(marker)
    if last < 0:
        raise RuntimeError("Could not find Qwen SELECTION_ALGORITHM assignment to patch")
    insert_at = last + len(marker)
    source = source[:insert_at] + SETTINGS_FILTER_BLOCK + source[insert_at:]

    old_apply = """def apply_runtime_environment() -> None:
    for key, value in RUNTIME_ENV.items():
        if value is not None:
            os.environ.setdefault(key, str(value))
"""
    new_apply = """def persist_ensemble_clock() -> dict:
    payload = {
        "start": time.time(),
        "total_seconds": int(ENSEMBLE_TOTAL_SECONDS),
        "drm_reserve_seconds": int(ENSEMBLE_DRM_RESERVE_SECONDS),
        "hard_stop": time.time() + int(ENSEMBLE_TOTAL_SECONDS),
    }
    path = Path(ENSEMBLE_CLOCK_PATH)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload) + "\\n")
        return payload
    try:
        existing = json.loads(path.read_text())
    except Exception:
        path.write_text(json.dumps(payload) + "\\n")
        return payload
    if isinstance(existing, dict) and existing.get("hard_stop"):
        return existing
    path.write_text(json.dumps(payload) + "\\n")
    return payload


def apply_runtime_environment() -> None:
    for key, value in RUNTIME_ENV.items():
        if value is not None:
            os.environ.setdefault(key, str(value))
    persist_ensemble_clock()
"""
    if old_apply not in source:
        raise RuntimeError("Could not find apply_runtime_environment() to patch")
    if "import json" not in source.split("def ", 1)[0]:
        source = source.replace("import os\n", "import json\nimport os\n", 1)
    if "from pathlib import Path" not in source:
        source = source.replace("import time\n", "from pathlib import Path\nimport time\n", 1)
    source = source.replace(old_apply, new_apply, 1)

    old_rerun = '''def is_rerun() -> bool:
    return bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN"))
'''
    new_rerun = '''def is_rerun() -> bool:
    value = os.getenv("KAGGLE_IS_COMPETITION_RERUN")
    return str(value or "").strip().lower() in {"1", "true", "t", "yes", "y", "on"}
'''
    if old_rerun not in source:
        raise RuntimeError("Could not find Qwen rerun detector to patch")
    source = source.replace(old_rerun, new_rerun, 1)
    return source


def _patch_make_submission(source: str) -> str:
    """Make the Qwen exception fallback as atomic as its normal write."""
    old_fallback = '''        with open(CFG.SUBMISSION_PATH, "w") as f:
            json.dump(submission, f)
        print(f"*** Wrote fallback {CFG.SUBMISSION_PATH}.")
'''
    new_fallback = '''        tmp_path = f"{CFG.SUBMISSION_PATH}.tmp"
        with open(tmp_path, "w") as f:
            json.dump(submission, f)
        os.replace(tmp_path, CFG.SUBMISSION_PATH)
        print(f"*** Wrote fallback {CFG.SUBMISSION_PATH}.")
'''
    if old_fallback not in source:
        raise RuntimeError("Could not find Qwen fallback submission write to patch")
    return source.replace(old_fallback, new_fallback, 1)


def _module_writefile_cell() -> dict:
    module_source = ENSEMBLE_MODULE.read_text(encoding="utf-8")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines("%%writefile qwen_drm_ensemble.py\n" + module_source),
    }


def _drm_preflight_cell() -> dict:
    source = r"""import os
from pathlib import Path
import zipfile

import settings as CFG

CODE_SLUG = os.getenv("DRM_CODE_DATASET_SLUG", "arc2026-drm-w1280-code-20260817")
OWNER = (os.getenv("ARC_KAGGLE_DATASET_OWNER") or os.getenv("KAGGLE_USERNAME") or "jcole75").strip()
CANDIDATES = [
    Path("/kaggle/input") / CODE_SLUG,
    Path("/kaggle/input/datasets") / OWNER / CODE_SLUG,
]


def _find_drm_root(root: Path):
    if not root.exists():
        return None
    direct = root / "DenoisingRecursionModels"
    if (direct / "kaggle_drm_runner.py").is_file():
        return direct
    if (root / "kaggle_drm_runner.py").is_file():
        return root
    for runner in sorted(root.rglob("kaggle_drm_runner.py")):
        if runner.is_file():
            return runner.parent
    return None


def _preflight_code_dataset() -> Path:
    missing = []
    for dataset_root in CANDIDATES:
        if not dataset_root.exists():
            missing.append(str(dataset_root))
            continue
        names = sorted(path.name for path in dataset_root.iterdir())
        print("DRM code dataset:", dataset_root)
        print("DRM code entries:", names[:40])
        if (dataset_root / "drm.zip").is_file():
            with zipfile.ZipFile(dataset_root / "drm.zip") as archive:
                names = archive.namelist()
            if any(name.endswith("kaggle_drm_runner.py") for name in names):
                print("DRM runner found inside drm.zip")
                return dataset_root
        found = _find_drm_root(dataset_root / "drm") or _find_drm_root(dataset_root)
        if found is not None:
            print("DRM runner found at", found / "kaggle_drm_runner.py")
            return dataset_root
        raise FileNotFoundError(
            f"DRM dataset {dataset_root} is mounted but has no runner; entries={names[:40]}"
        )
    raise FileNotFoundError(f"DRM code dataset {CODE_SLUG!r} is not mounted; checked {missing}")


try:
    DRM_PREFLIGHT_ROOT = _preflight_code_dataset()
    DRM_PREFLIGHT_OK = True
except Exception as exc:
    DRM_PREFLIGHT_ROOT = None
    DRM_PREFLIGHT_OK = False
    print("DRM code preflight failed:", exc)
    print("DRM will be skipped if it cannot start; the committed NVARC submission remains live.")
"""
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(source),
    }


def _run_qwen_cell() -> dict:
    source = """import json
import time
from pathlib import Path
import subprocess
import sys

clock_path = Path("/kaggle/working/ensemble_clock.json")
if not clock_path.exists():
    start = time.time()
    clock_path.write_text(json.dumps({
        "start": start,
        "total_seconds": 12 * 3600,
        "drm_reserve_seconds": int(3.5 * 3600),
        "hard_stop": start + 12 * 3600,
    }) + "\\n")

print("Starting Qwen 93k primary solver...")
result = subprocess.run([sys.executable, "run_all.py"], check=False)
print("run_all.py return code:", result.returncode)
"""
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(source),
    }


def _handoff_cell() -> dict:
    source = r"""import json
import os
import time
from pathlib import Path

import settings as CFG
from qwen_drm_ensemble import (
    atomic_write_json,
    classify_qwen_slots,
    empty_submission,
    limit_fallback_items,
    load_json,
    load_qwen_occurrence_counts,
    prioritize_fallback_items,
    summarize_slot_report,
    write_itemized_fallback_challenges,
    write_itemized_fallback_solutions,
)

WORKING = Path("/kaggle/working")
QWEN_SUBMISSION = WORKING / "qwen_submission.json"
FINAL_SUBMISSION = WORKING / "submission.json"
REMAINING_DIR = WORKING / "drm-remaining"
DRM_OUTPUT = WORKING / "drm-output"
PLAN_PATH = WORKING / "drm_priority_plan.json"
CLOCK_PATH = Path(getattr(CFG, "ENSEMBLE_CLOCK_PATH", WORKING / "ensemble_clock.json"))

challenges = load_json(CFG.challenges_path())
if FINAL_SUBMISSION.is_file():
    qwen_submission = load_json(FINAL_SUBMISSION)
else:
    print("Qwen did not write submission.json; using empty placeholders.")
    qwen_submission = empty_submission(challenges)

atomic_write_json(QWEN_SUBMISSION, qwen_submission)
print("Saved Qwen backup:", QWEN_SUBMISSION)

occurrence_counts = load_qwen_occurrence_counts(CFG.OUTPUT_DIR)
slot_report = classify_qwen_slots(
    qwen_submission,
    challenges,
    occurrence_counts=occurrence_counts,
    min_occurrences_attempt_1=int(getattr(CFG, "ENSEMBLE_QWEN_MIN_OCCURRENCES_ATTEMPT_1", 1)),
    min_occurrences_attempt_2=int(getattr(CFG, "ENSEMBLE_QWEN_MIN_OCCURRENCES_ATTEMPT_2", 1)),
)
summary = summarize_slot_report(slot_report)
priority = prioritize_fallback_items(slot_report)
print("Qwen slot summary:", json.dumps(summary, indent=2))
print(
    "DRM item priority counts:",
    json.dumps(
        {
            name: len(priority[name])
            for name in ("both_missing", "missing_second", "missing_first", "invalid")
        },
        indent=2,
    ),
)
atomic_write_json(WORKING / "qwen_slot_report.json", {"summary": summary, "slots": slot_report})

# Keep the exact NVARC submission live until a distinct valid fallback is
# available. In particular, a query-copy candidate is not vacated early.
atomic_write_json(FINAL_SUBMISSION, qwen_submission)

allowed = None if CFG.is_rerun() else getattr(CFG, "EVAL_ONLY_KEYS", None)
priority_queues = {
    name: limit_fallback_items(priority[name], allowed)
    for name in ("both_missing", "missing_second", "missing_first", "invalid")
}
solutions = None
if not CFG.is_rerun() and os.path.exists(CFG.solutions_path()):
    solutions = load_json(CFG.solutions_path())

REMAINING_DIR.mkdir(parents=True, exist_ok=True)
phases = []
for index, name in enumerate(("both_missing", "missing_second", "missing_first", "invalid")):
    targets = priority_queues[name]
    if not targets:
        continue
    phase_root = REMAINING_DIR / f"priority_{index}_{name}"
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
    phases.append(
        {
            "index": index,
            "name": name,
            "task_ids": manifest["order"],
            "task_count": len(manifest["order"]),
            "target_count": len(targets),
            "challenge_path": str(challenge_path),
            "manifest_path": manifest["manifest_path"],
            "output_dir": str(DRM_OUTPUT / f"priority_{index}_{name}"),
        }
    )

clock = {}
if CLOCK_PATH.is_file():
    try:
        clock = json.loads(CLOCK_PATH.read_text())
    except Exception:
        clock = {}
hard_stop = float(clock.get("hard_stop") or (time.time() + 3.5 * 3600))
final_buffer = int(getattr(CFG, "ENSEMBLE_FINAL_BUFFER_SECONDS", 600))
remaining_seconds = max(0, int(hard_stop - time.time() - final_buffer))
group_size = int(getattr(CFG, "ENSEMBLE_DRM_GROUP_SIZE", 1))
plan = {
    "format_version": 1,
    "status": "ready" if phases and remaining_seconds > 90 else "skipped",
    "priority_order": ["both_missing", "missing_second", "missing_first", "invalid"],
    "phases": phases,
    "group_size": group_size,
    "gpu_count": 4,
    "hard_stop": hard_stop,
    "final_buffer_seconds": final_buffer,
    "remaining_seconds_after_qwen": remaining_seconds,
}
atomic_write_json(PLAN_PATH, plan)
print("DRM progressive plan:", json.dumps(plan, indent=2))

for key in (
    "DRM_CHALLENGES_PATH",
    "DRM_DEADLINE_SECONDS",
    "DRM_SUBMISSION_PATH",
    "DRM_OUTPUT_DIR",
    "DRM_SCORE_REPORT_PATH",
    "DRM_PUBLIC_MAX_TASKS",
    "DRM_TTT_TASK_EPOCHS_PER_PARENT",
    "DRM_TTT_MAX_STEPS",
    "DRM_TTT_AUGMENTATION_POOL_PER_PARENT",
    "DRM_TTT_BATCH_SIZE",
    "DRM_MAX_GROUP_SIZE",
    "DRM_TASK_GROUP_SIZE",
    "DRM_AIRV_TASK_IDS",
    "DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM",
    "DRM_EVAL_BATCH_SIZE",
    "DRM_BALANCE_COHORT_COSTS",
    "DRM_CODE_DATASET_SLUG",
    "DRM_HYDRA_OVERRIDES",
):
    os.environ.pop(key, None)

if phases and remaining_seconds > 90:
    DRM_OUTPUT.mkdir(parents=True, exist_ok=True)
    os.environ["DRM_PRIORITY_PLAN_PATH"] = str(PLAN_PATH)
    os.environ["DRM_CHALLENGES_PATH"] = phases[0]["challenge_path"]
    os.environ["DRM_OUTPUT_DIR"] = str(DRM_OUTPUT)
    os.environ["DRM_TASK_GROUP_SIZE"] = str(group_size)
    os.environ["DRM_MAX_GROUP_SIZE"] = str(group_size)
    os.environ["DRM_NUM_GPUS"] = "auto"
    os.environ["DRM_BALANCE_COHORT_COSTS"] = "false"
    os.environ["DRM_PUBLIC_MAX_TASKS"] = "0"
    os.environ["DRM_TTT_TASK_EPOCHS_PER_PARENT"] = str(
        int(getattr(CFG, "ENSEMBLE_DRM_TTT_EPOCHS_PER_PARENT", 3500))
    )
    os.environ["DRM_TTT_MAX_STEPS"] = str(
        int(getattr(CFG, "ENSEMBLE_DRM_TTT_MAX_STEPS", 1750))
    )
    os.environ["DRM_TTT_SAMPLING_MODE"] = "materialized_epochs"
    os.environ["DRM_TTT_BUDGET_MODE"] = "per-cohort"
    os.environ["DRM_TTT_BATCH_SIZE"] = str(
        int(getattr(CFG, "ENSEMBLE_DRM_TTT_BATCH_SIZE", 12))
    )
    os.environ["DRM_TTT_AUGMENTATION_POOL_PER_PARENT"] = "0"
    os.environ["DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM"] = str(
        int(getattr(CFG, "ENSEMBLE_DRM_AIRV", 8))
    )
    os.environ["DRM_EVAL_BATCH_SIZE"] = str(
        int(getattr(CFG, "ENSEMBLE_DRM_EVAL_BATCH_SIZE", 32))
    )
    os.environ["DRM_TTT_EMA_RATE"] = "0.999"
    os.environ["DRM_LR_WARMUP_FRACTION"] = "0.14285714285714285"
    os.environ["DRM_HYDRA_OVERRIDES"] = (
        "augment_train=true augment_dihedral=true augment_color=true "
        "augment_translate=true optimizer=adam_atan2 lr=6e-5 "
        "lr_min_ratio=0.1 +lr_schedule=cosine"
    )
    os.environ["DRM_SEED"] = "20260817"
    os.environ["DRM_EVAL_SEED"] = "20260817"
    os.environ["DRM_TTT_SNAPSHOT_EVERY"] = "0"
    os.environ["DRM_TTT_DETERMINISTIC"] = "true"
    os.environ["DRM_TTT_DETERMINISTIC_SDPA_BACKEND"] = "flash"
    os.environ["DRM_OOM_RETRIES"] = "3"
    os.environ["DRM_COMPILE"] = "false"
    os.environ["DRM_RESUME"] = "true"
    os.environ["DRM_DEADLINE_BUFFER_SECONDS"] = "90"
    os.environ["DRM_PROGRESS_INTERVAL_SECONDS"] = "60"
    os.environ["DRM_WHEELHOUSE_EXTRA_SLUGS"] = "arc2026-drm-wheelhouse-cp311"
    os.environ["DRM_CODE_DATASET_SLUG"] = "arc2026-drm-w1280-code-20260817"
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["WANDB_DISABLED"] = "true"
    os.environ["WANDB_SILENT"] = "true"
    os.environ["WANDB_ANONYMOUS"] = "never"
else:
    os.environ.pop("DRM_PRIORITY_PLAN_PATH", None)
    print("Skipping DRM: no prioritized Qwen holes or insufficient remaining time.")
"""
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(source),
    }


def _drm_cell() -> dict:
    drm_code = build_drm_code()
    if 'if __name__ == "__main__":' not in drm_code:
        raise RuntimeError("Expected DRM notebook entrypoint")
    old_entrypoint = """if __name__ == "__main__":
    # Raising SystemExit(0) marks a Kaggle notebook cell as failed even though
    # the runner succeeded, so invoke the pipeline directly in notebook form.
    main()
"""
    new_entrypoint = r"""def ensemble_drm_main() -> int:
    from qwen_drm_ensemble import (
        atomic_write_json,
        combine_fallback_candidate_maps,
        load_json,
        merge_qwen_with_fallback_candidates,
        remap_itemized_fallback_candidates,
    )
    import settings as CFG
    import time as ensemble_time

    working = Path("/kaggle/working")
    final_submission = working / "submission.json"
    primary_path = working / "qwen_submission.json"
    slot_report_path = working / "qwen_slot_report.json"
    output_root = working / "drm-output"
    progress_path = working / "ensemble_merge_stats.json"
    pre_drm_candidates_path = working / "pre_drm_fallback_candidates.json"
    plan_path = Path(os.environ["DRM_PRIORITY_PLAN_PATH"])

    plan = load_json(plan_path)
    challenges = load_json(CFG.challenges_path())
    primary_qwen = load_json(primary_path)
    saved_report = load_json(slot_report_path)
    slot_report = saved_report["slots"]
    output_root.mkdir(parents=True, exist_ok=True)

    revision = 0

    def publish_progress(trigger: str, phase_name: str | None) -> dict:
        nonlocal revision
        candidate_maps = []
        if pre_drm_candidates_path.is_file():
            try:
                candidate_maps.append(load_json(pre_drm_candidates_path))
            except Exception as exc:
                print("Ignoring incomplete pre-DRM candidate snapshot:", exc, flush=True)
        committed_phase_count = 0
        for phase in plan.get("phases", []):
            phase_submission = Path(phase["output_dir"]) / "submission.json"
            manifest_path = Path(phase["manifest_path"])
            if not phase_submission.is_file() or not manifest_path.is_file():
                continue
            try:
                phase_payload = load_json(phase_submission)
                candidate_maps.append(
                    remap_itemized_fallback_candidates(phase_payload, manifest_path)
                )
                committed_phase_count += 1
            except Exception as exc:
                print("Ignoring incomplete DRM progress snapshot:", phase_submission, exc, flush=True)
        combined_candidates = combine_fallback_candidate_maps(candidate_maps)
        merged, stats = merge_qwen_with_fallback_candidates(
            primary_qwen,
            combined_candidates,
            challenges,
            slot_report,
        )
        revision += 1
        stats.update(
            {
                "progress_revision": revision,
                "trigger": trigger,
                "phase": phase_name,
                "drm_priority_submission_count": committed_phase_count,
                "drm_item_count_observed": len(combined_candidates),
                "published_unix": ensemble_time.time(),
            }
        )
        # submission.json is the Kaggle-scored artifact. Both writes are atomic,
        # so a hard timeout can only leave the previous complete revision.
        atomic_write_json(final_submission, merged)
        atomic_write_json(progress_path, stats)
        print(
            "Published progressive ensemble:",
            f"revision={revision}",
            f"trigger={trigger}",
            f"phase={phase_name}",
            f"DRM_items={len(combined_candidates)}",
            flush=True,
        )
        return stats

    publish_progress("before_drm", None)
    drm_root = copy_code_dataset()
    ensure_dependencies()
    checkpoint = resolve_checkpoint()
    runner = drm_root / "kaggle_drm_runner.py"
    if not runner.is_file():
        raise FileNotFoundError(runner)

    hard_stop = float(plan["hard_stop"])
    final_buffer = int(plan.get("final_buffer_seconds", 600))
    poll_seconds = float(getattr(CFG, "ENSEMBLE_DRM_PROGRESS_POLL_SECONDS", 1.0))
    last_phase = None
    for phase in plan.get("phases", []):
        phase_name = str(phase["name"])
        last_phase = phase_name
        remaining_seconds = max(
            0,
            int(hard_stop - ensemble_time.time() - final_buffer),
        )
        if remaining_seconds <= 180:
            print("Stopping before next DRM phase: insufficient wall time", flush=True)
            break

        phase_output = Path(phase["output_dir"])
        phase_output.mkdir(parents=True, exist_ok=True)
        phase_submission = phase_output / "submission.json"
        env = os.environ.copy()
        env.update(
            {
                "DRM_CHECKPOINT_PATH": str(checkpoint),
                "DRM_CHALLENGES_PATH": str(phase["challenge_path"]),
                "DRM_OUTPUT_DIR": str(phase_output),
                "DRM_SUBMISSION_PATH": str(phase_submission),
                "DRM_SCORE_REPORT_PATH": str(phase_output / "score_report.json"),
                "DRM_AIRV_TASK_IDS": ",".join(phase["task_ids"]),
                "DRM_DEADLINE_SECONDS": str(remaining_seconds),
                "DRM_DEADLINE_BUFFER_SECONDS": "90",
                "DRM_NUM_GPUS": "auto",
            }
        )
        print(
            "Starting DRM priority phase:",
            phase_name,
            f"tasks={phase['task_count']}",
            f"group_size={plan.get('group_size', 1)}",
            "GPUs=auto",
            f"deadline_seconds={remaining_seconds}",
            flush=True,
        )
        process = subprocess.Popen(
            [sys.executable, "-u", str(runner)],
            cwd=str(drm_root),
            env=env,
        )
        last_signature = None
        try:
            while process.poll() is None:
                if phase_submission.is_file():
                    stat = phase_submission.stat()
                    signature = (stat.st_mtime_ns, stat.st_size)
                    if signature != last_signature:
                        publish_progress("cohort_commit", phase_name)
                        last_signature = signature
                ensemble_time.sleep(max(0.25, poll_seconds))
        finally:
            if phase_submission.is_file():
                publish_progress("phase_final", phase_name)

        code = process.wait()
        report_path = phase_output / "run_report.json"
        report = load_json(report_path) if report_path.is_file() else {}
        print(
            "DRM priority phase finished:",
            phase_name,
            f"return_code={code}",
            f"status={report.get('status', 'unknown')}",
            f"completed={len(report.get('completed_cohorts', []))}",
            flush=True,
        )
        if code != 0 or report.get("status") == "partial":
            print("Stopping lower-priority DRM work; preserved completed cohorts.", flush=True)
            break

    publish_progress("drm_finished", last_phase)
    return 0


if os.getenv("DRM_PRIORITY_PLAN_PATH") and Path(os.environ["DRM_PRIORITY_PLAN_PATH"]).is_file():
    try:
        ensemble_drm_main()
    except Exception as exc:
        import traceback

        print("DRM failed; keeping the latest progressive submission.", exc)
        traceback.print_exc()
else:
    print("DRM skipped; Qwen submission remains in place.")
"""
    drm_code = drm_code.replace(old_entrypoint, new_entrypoint, 1)
    if "def ensemble_drm_main()" not in drm_code:
        raise RuntimeError("Failed to wrap DRM notebook entrypoint for ensemble use")
    drm_code = patch_drm_cell(drm_code)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(drm_code),
    }


def _merge_cell() -> dict:
    source = r"""import json
import os
from pathlib import Path

import settings as CFG
from qwen_drm_ensemble import (
    atomic_write_json,
    classify_qwen_slots,
    combine_fallback_candidate_maps,
    empty_submission,
    load_json,
    load_qwen_occurrence_counts,
    merge_qwen_with_fallback_candidates,
    remap_itemized_fallback_candidates,
)

WORKING = Path("/kaggle/working")
QWEN_BACKUP = WORKING / "qwen_submission.json"
SLOT_REPORT_PATH = WORKING / "qwen_slot_report.json"
DRM_OUTPUT = WORKING / "drm-output"
FINAL_SUBMISSION = WORKING / "submission.json"
PLAN_PATH = WORKING / "drm_priority_plan.json"
PRE_DRM_CANDIDATES = WORKING / "pre_drm_fallback_candidates.json"

challenges = load_json(CFG.challenges_path())
if QWEN_BACKUP.is_file():
    qwen_submission = load_json(QWEN_BACKUP)
elif FINAL_SUBMISSION.is_file():
    qwen_submission = load_json(FINAL_SUBMISSION)
else:
    qwen_submission = empty_submission(challenges)

saved_report = load_json(SLOT_REPORT_PATH) if SLOT_REPORT_PATH.is_file() else {}
slot_report = saved_report.get("slots") if isinstance(saved_report, dict) else None
if not slot_report:
    occurrence_counts = load_qwen_occurrence_counts(CFG.OUTPUT_DIR)
    slot_report = classify_qwen_slots(
        qwen_submission,
        challenges,
        occurrence_counts=occurrence_counts,
        min_occurrences_attempt_1=int(getattr(CFG, "ENSEMBLE_QWEN_MIN_OCCURRENCES_ATTEMPT_1", 1)),
        min_occurrences_attempt_2=int(getattr(CFG, "ENSEMBLE_QWEN_MIN_OCCURRENCES_ATTEMPT_2", 1)),
    )
plan = load_json(PLAN_PATH) if PLAN_PATH.is_file() else {"phases": []}
candidate_maps = []
if PRE_DRM_CANDIDATES.is_file():
    try:
        candidate_maps.append(load_json(PRE_DRM_CANDIDATES))
    except Exception as exc:
        print("Ignoring incomplete pre-DRM candidate snapshot:", exc)
committed_phase_count = 0
for phase in plan.get("phases", []):
    phase_submission = Path(phase["output_dir"]) / "submission.json"
    manifest_path = Path(phase["manifest_path"])
    if not phase_submission.is_file() or not manifest_path.is_file():
        continue
    try:
        candidate_maps.append(
            remap_itemized_fallback_candidates(load_json(phase_submission), manifest_path)
        )
        committed_phase_count += 1
    except Exception as exc:
        print("Ignoring incomplete final DRM snapshot:", phase_submission, exc)
combined_candidates = combine_fallback_candidate_maps(candidate_maps)
merged, stats = merge_qwen_with_fallback_candidates(
    qwen_submission,
    combined_candidates,
    challenges,
    slot_report,
)
stats["drm_priority_submission_count"] = committed_phase_count
stats["drm_item_count_observed"] = len(combined_candidates)
stats["trigger"] = "final_notebook_cell"
atomic_write_json(FINAL_SUBMISSION, merged)
atomic_write_json(WORKING / "ensemble_merge_stats.json", stats)
print("Wrote final submission:", FINAL_SUBMISSION)
print("Merge stats:", json.dumps(stats, indent=2))

if not CFG.is_rerun() and os.path.exists(CFG.solutions_path()):
    from arc_loader import ArcDataset
    data = ArcDataset.from_file(CFG.challenges_path()).load_replies(CFG.solutions_path())
    print("Visible ensemble score:", data.validate_submission(merged))
"""
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(source),
    }


def build_notebook() -> dict:
    if not SOURCE_NOTEBOOK.exists():
        raise FileNotFoundError(SOURCE_NOTEBOOK)
    if not ENSEMBLE_MODULE.exists():
        raise FileNotFoundError(ENSEMBLE_MODULE)

    source_nb = json.loads(SOURCE_NOTEBOOK.read_text(encoding="utf-8"))
    cells = [_clean_cell(cell) for cell in source_nb.get("cells", [])]
    if len(cells) < 10:
        raise RuntimeError(f"Unexpected Qwen source notebook cell count: {len(cells)}")
    cells[0] = {
        "cell_type": "markdown",
        "metadata": {},
        "source": _lines(INTRO_MARKDOWN),
    }
    cells[2]["source"] = _lines(_patch_settings(_as_text(cells[2]["source"])))
    cells[7]["source"] = _lines(_patch_make_submission(_as_text(cells[7]["source"])))
    cells[9] = _module_writefile_cell()
    cells.extend(
        [
            _run_qwen_cell(),
            _handoff_cell(),
            _drm_preflight_cell(),
            _drm_cell(),
            _merge_cell(),
        ]
    )
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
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
    audit_nvarc_storage_policy(notebook)
    return notebook


def main() -> None:
    notebook = build_notebook()
    OUTPUT_NOTEBOOK.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT_NOTEBOOK}")


if __name__ == "__main__":
    main()
