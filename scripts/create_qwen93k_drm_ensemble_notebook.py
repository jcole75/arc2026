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


SOURCE_NOTEBOOK = ROOT / "notebooks" / "qwen-4b-93k-final-l64-128-noemb-n4-2-kaggle.ipynb"
OUTPUT_NOTEBOOK = ROOT / "notebooks" / "arc2026-qwen93k-drm-w1280-ensemble-kaggle.ipynb"
ENSEMBLE_MODULE = ROOT / "src" / "modules" / "qwen_drm_ensemble.py"

ENSEMBLE_TOTAL_SECONDS = 12 * 3600
ENSEMBLE_DRM_RESERVE_SECONDS = int(3.5 * 3600)
ENSEMBLE_FINAL_BUFFER_SECONDS = 10 * 60


INTRO_MARKDOWN = """# ARC Prize 2026 — Qwen 93k + DRM W1280 safe ensemble

Sequential L4x4 ensemble. The 93k Qwen3-4B notebook (29.03) runs first with
its original LoRA 64/128, no embed/lm_head, train-aug 4 / eval-aug 2, and
`score_kgmon` recipe. On a hidden rerun, width-1280 DRM (11.53) jointly
adapts only Qwen-empty tasks in clean 15-30 parent groups at 3500
steps/cohort; AIRV and merge cover those empty slots. Already-answered
tasks are not padded into TTT. Interactive/editor runs jointly adapt the
whole `EVAL_ONLY_KEYS` group (four public tasks) with a scaled-down TTT
budget and one seed replica per GPU. wandb is not installed or upgraded.

NVARC_REQUIRE_UNSLOTH_UTILITY_SOURCE and `pip-install-unsloth-flash-patch`
are required so this kernel stays on the Unsloth L4 runtime.

Qwen already abstains when DFS cannot decode a valid grid under
`MAX_SCORE = -log(0.2)`. The ensemble keeps every real Qwen attempt_1,
treats a Qwen copy of the query input as empty, and optionally vacates
singleton attempt_2 grids so DRM can fill those holes. DRM copy-input
fallbacks are never written into those holes.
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
# attempt_2 at 2 vacates singleton seconds when decode sidecars exist.
ENSEMBLE_QWEN_MIN_OCCURRENCES_ATTEMPT_1 = 1
ENSEMBLE_QWEN_MIN_OCCURRENCES_ATTEMPT_2 = 2
# Interactive leftover TTT is scaled against this reference group size.
ENSEMBLE_INTERACTIVE_TTT_REFERENCE_GROUP = 30
ENSEMBLE_INTERACTIVE_TTT_MIN_EPOCHS = 50
# Hidden leftover TTT: clean groups, no pad. Cap 30, prefer 15-25.
ENSEMBLE_HIDDEN_TTT_TASKS_PER_GPU = 30
ENSEMBLE_HIDDEN_TTT_PREFERRED_GROUP = 25
ENSEMBLE_HIDDEN_TTT_MIN_SPLIT = 15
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

    old_apply = '''def apply_runtime_environment() -> None:
    for key, value in RUNTIME_ENV.items():
        if value is not None:
            os.environ.setdefault(key, str(value))
'''
    new_apply = '''def persist_ensemble_clock() -> dict:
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
'''
    if old_apply not in source:
        raise RuntimeError("Could not find apply_runtime_environment() to patch")
    if "import json" not in source.split("def ", 1)[0]:
        source = source.replace("import os\n", "import json\nimport os\n", 1)
    if "from pathlib import Path" not in source:
        source = source.replace("import time\n", "from pathlib import Path\nimport time\n", 1)
    source = source.replace(old_apply, new_apply, 1)
    return source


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
    source = r'''import os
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
    _preflight_code_dataset()
except Exception as exc:
    print("DRM code preflight failed:", exc)
    if CFG.is_rerun():
        print("Hidden rerun will still run Qwen and keep that submission if DRM cannot start.")
    else:
        raise
'''
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(source),
    }


def _run_qwen_cell() -> dict:
    source = '''import json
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
'''
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(source),
    }


def _handoff_cell() -> dict:
    source = r'''import json
import os
import shutil
import time
from pathlib import Path

import settings as CFG
from qwen_drm_ensemble import (
    apply_qwen_slot_filter,
    atomic_write_json,
    classify_qwen_slots,
    empty_submission,
    load_json,
    load_qwen_occurrence_counts,
    interactive_drm_replica_count,
    interactive_ttt_budget,
    plan_hidden_drm_tasks,
    remaining_task_ids,
    select_drm_adaptation_ids,
    summarize_slot_report,
    write_remaining_challenges,
)

WORKING = Path("/kaggle/working")
QWEN_SUBMISSION = WORKING / "qwen_submission.json"
FINAL_SUBMISSION = WORKING / "submission.json"
REMAINING_DIR = WORKING / "drm-remaining"
DRM_OUTPUT = WORKING / "drm-output"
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
    min_occurrences_attempt_2=int(getattr(CFG, "ENSEMBLE_QWEN_MIN_OCCURRENCES_ATTEMPT_2", 2)),
)
summary = summarize_slot_report(slot_report)
print("Qwen slot summary:", json.dumps(summary, indent=2))
atomic_write_json(WORKING / "qwen_slot_report.json", {"summary": summary, "slots": slot_report})

filtered_qwen = apply_qwen_slot_filter(qwen_submission, challenges, slot_report)
atomic_write_json(WORKING / "qwen_filtered_submission.json", filtered_qwen)
atomic_write_json(FINAL_SUBMISSION, filtered_qwen)

remaining_ids = remaining_task_ids(slot_report)
gpu_count = 1
try:
    import torch
    gpu_count = max(1, int(torch.cuda.device_count()) or 1)
except Exception:
    gpu_count = 1
if CFG.is_rerun():
    hidden_plan = plan_hidden_drm_tasks(
        all_task_ids=list(challenges),
        remaining_ids=remaining_ids,
        gpu_count=gpu_count,
        tasks_per_gpu=int(getattr(CFG, "ENSEMBLE_HIDDEN_TTT_TASKS_PER_GPU", 30)),
        preferred_group=int(getattr(CFG, "ENSEMBLE_HIDDEN_TTT_PREFERRED_GROUP", 25)),
        min_split=int(getattr(CFG, "ENSEMBLE_HIDDEN_TTT_MIN_SPLIT", 15)),
    )
    drm_ids = hidden_plan["ttt_ids"]
    airv_ids = hidden_plan["airv_ids"]
    print(
        "Hidden rerun: DRM TTT leftovers only;",
        f"{len(airv_ids)} Qwen-empty AIRV/TTT tasks,",
        f"{len(hidden_plan['groups'])} groups x up to {hidden_plan['group_size']},",
        f"{hidden_plan['wave_count']} wave(s)",
    )
else:
    drm_ids = select_drm_adaptation_ids(
        all_task_ids=list(challenges),
        remaining_ids=remaining_ids,
        interactive=True,
        eval_only_keys=getattr(CFG, "EVAL_ONLY_KEYS", None),
    )
    airv_ids = list(drm_ids)
    print("Interactive DRM adapts on the full EVAL_ONLY group:", drm_ids)
clock = {}
if CLOCK_PATH.is_file():
    try:
        clock = json.loads(CLOCK_PATH.read_text())
    except Exception:
        clock = {}
hard_stop = float(clock.get("hard_stop") or (time.time() + 3.5 * 3600))
remaining_seconds = max(0, int(hard_stop - time.time() - int(getattr(CFG, "ENSEMBLE_FINAL_BUFFER_SECONDS", 600))))
print(f"Remaining DRM wall seconds: {remaining_seconds}")
print(f"Qwen-empty task ids ({len(remaining_ids)}): {remaining_ids}")
print(f"DRM adaptation task ids ({len(drm_ids)}): {drm_ids}")
print(f"DRM AIRV task ids ({len(airv_ids)}): {airv_ids}")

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
    "DRM_MAX_GROUP_SIZE",
    "DRM_TASK_GROUP_SIZE",
    "DRM_AIRV_TASK_IDS",
    "DRM_BALANCE_COHORT_COSTS",
    "DRM_CODE_DATASET_SLUG",
):
    os.environ.pop(key, None)

if drm_ids and remaining_seconds > 90:
    if CFG.is_rerun():
        REMAINING_DIR.mkdir(parents=True, exist_ok=True)
        drm_challenges_path = REMAINING_DIR / "arc-agi_test_challenges.json"
        write_remaining_challenges(challenges, drm_ids, drm_challenges_path)
        os.environ["DRM_TASK_GROUP_SIZE"] = str(hidden_plan["group_size"])
        os.environ["DRM_MAX_GROUP_SIZE"] = str(hidden_plan["group_size"])
        os.environ["DRM_AIRV_TASK_IDS"] = ",".join(airv_ids)
        os.environ["DRM_BALANCE_COHORT_COSTS"] = "false"
        print(
            "DRM will TTT leftover-only groups of",
            hidden_plan["group_size"],
            "and AIRV only Qwen-empty tasks:",
            drm_challenges_path,
        )
    else:
        REMAINING_DIR.mkdir(parents=True, exist_ok=True)
        drm_challenges_path = REMAINING_DIR / "arc-agi_evaluation_challenges.json"
        write_remaining_challenges(challenges, drm_ids, drm_challenges_path)
        if os.path.exists(CFG.solutions_path()):
            solutions = load_json(CFG.solutions_path())
            remaining_solutions = {task_id: solutions[task_id] for task_id in drm_ids if task_id in solutions}
            if remaining_solutions:
                atomic_write_json(
                    drm_challenges_path.with_name("arc-agi_evaluation_solutions.json"),
                    remaining_solutions,
                )
        budget = interactive_ttt_budget(
            len(drm_ids),
            reference_group_size=int(getattr(CFG, "ENSEMBLE_INTERACTIVE_TTT_REFERENCE_GROUP", 30)),
            min_epochs=int(getattr(CFG, "ENSEMBLE_INTERACTIVE_TTT_MIN_EPOCHS", 50)),
        )
        os.environ["DRM_TTT_TASK_EPOCHS_PER_PARENT"] = str(budget["epochs"])
        os.environ["DRM_TTT_MAX_STEPS"] = str(budget["max_steps"])
        os.environ["DRM_TTT_AUGMENTATION_POOL_PER_PARENT"] = str(budget["aug_pool"])
        gpu_count = 1
        try:
            import torch
            gpu_count = max(1, int(torch.cuda.device_count()) or 1)
        except Exception:
            gpu_count = 1
        replica_count = interactive_drm_replica_count(len(drm_ids), gpu_count)
        os.environ["DRM_ENSEMBLE_REPLICAS"] = str(replica_count)
        os.environ["DRM_TASK_GROUP_SIZE"] = "all"
        print(
            "DRM interactive group TTT budget:",
            f"epochs={budget['epochs']} max_steps={budget['max_steps']} aug_pool={budget['aug_pool']}",
        )
        print(f"DRM interactive replicas: {replica_count} x joint group of {len(drm_ids)} on {gpu_count} GPUs")
        print("DRM will jointly adapt on the interactive EVAL_ONLY group at", drm_challenges_path)
    DRM_OUTPUT.mkdir(parents=True, exist_ok=True)
    os.environ["DRM_CHALLENGES_PATH"] = str(drm_challenges_path)
    os.environ["DRM_DEADLINE_SECONDS"] = str(remaining_seconds)
    os.environ["DRM_DEADLINE_BUFFER_SECONDS"] = "90"
    os.environ["DRM_SUBMISSION_PATH"] = str(DRM_OUTPUT / "submission.json")
    os.environ["DRM_OUTPUT_DIR"] = str(DRM_OUTPUT)
    os.environ["DRM_SCORE_REPORT_PATH"] = str(DRM_OUTPUT / "score_report.json")
    os.environ["DRM_PUBLIC_MAX_TASKS"] = "0"
    os.environ["DRM_RESUME"] = "true"
    os.environ["DRM_WHEELHOUSE_EXTRA_SLUGS"] = "arc2026-drm-wheelhouse-cp311"
    os.environ["DRM_CODE_DATASET_SLUG"] = "arc2026-drm-w1280-code-20260817"
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["WANDB_DISABLED"] = "true"
    os.environ["WANDB_SILENT"] = "true"
    os.environ["WANDB_ANONYMOUS"] = "never"
else:
    print("Skipping DRM: no empty Qwen slots or insufficient remaining time.")
'''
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
    drm_code = drm_code.replace(
        'if __name__ == "__main__":\n'
        "    # Raising SystemExit(0) marks a Kaggle notebook cell as failed even though\n"
        "    # the runner succeeded, so invoke the pipeline directly in notebook form.\n"
        "    main()\n",
        "def ensemble_drm_main() -> int:\n"
        "    drm_root = copy_code_dataset()\n"
        "    ensure_dependencies()\n"
        "    checkpoint = resolve_checkpoint()\n"
        "    os.environ['DRM_CHECKPOINT_PATH'] = str(checkpoint)\n"
        "    runner = drm_root / 'kaggle_drm_runner.py'\n"
        "    if not runner.is_file():\n"
        "        raise FileNotFoundError(runner)\n"
        "    replica_count = max(1, int(os.getenv('DRM_ENSEMBLE_REPLICAS', '1') or '1'))\n"
        "    print('Starting width-1280 DRM adaptation; replicas=', replica_count)\n"
        "    if replica_count <= 1:\n"
        "        subprocess.check_call([sys.executable, '-u', str(runner)], cwd=str(drm_root), env=os.environ.copy())\n"
        "        return 0\n"
        "    base_output = Path(os.environ['DRM_OUTPUT_DIR'])\n"
        "    base_seed = int(os.getenv('DRM_SEED', '0') or '0')\n"
        "    eval_seed = int(os.getenv('DRM_EVAL_SEED', '20260803') or '20260803')\n"
        "    procs = []\n"
        "    for replica in range(replica_count):\n"
        "        env = os.environ.copy()\n"
        "        env['CUDA_VISIBLE_DEVICES'] = str(replica)\n"
        "        env['DRM_NUM_GPUS'] = '1'\n"
        "        env['DRM_TASK_GROUP_SIZE'] = 'all'\n"
        "        env['DRM_SEED'] = str(base_seed + replica)\n"
        "        env['DRM_EVAL_SEED'] = str(eval_seed + replica)\n"
        "        replica_dir = base_output / f'replica_{replica}'\n"
        "        replica_dir.mkdir(parents=True, exist_ok=True)\n"
        "        env['DRM_OUTPUT_DIR'] = str(replica_dir)\n"
        "        env['DRM_SUBMISSION_PATH'] = str(replica_dir / 'submission.json')\n"
        "        env['DRM_SCORE_REPORT_PATH'] = str(replica_dir / 'score_report.json')\n"
        "        print(f'Launching DRM replica {replica} on GPU {replica}', flush=True)\n"
        "        procs.append(subprocess.Popen([sys.executable, '-u', str(runner)], cwd=str(drm_root), env=env))\n"
        "    codes = [proc.wait() for proc in procs]\n"
        "    if all(code != 0 for code in codes):\n"
        "        raise RuntimeError(f'Every DRM replica failed: {codes}')\n"
        "    print('DRM replica exit codes:', codes, flush=True)\n"
        "    return 0\n"
        "\n"
        "if os.getenv('DRM_CHALLENGES_PATH') and Path(os.environ['DRM_CHALLENGES_PATH']).is_file():\n"
        "    try:\n"
        "        ensemble_drm_main()\n"
        "    except Exception as exc:\n"
        "        import traceback\n"
        "        print('DRM failed; keeping the Qwen submission.', exc)\n"
        "        traceback.print_exc()\n"
        "else:\n"
        "    print('DRM skipped; Qwen submission remains in place.')\n",
    )
    if "def ensemble_drm_main()" not in drm_code:
        raise RuntimeError("Failed to wrap DRM notebook entrypoint for ensemble use")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(drm_code),
    }


def _merge_cell() -> dict:
    source = r'''import json
import os
from pathlib import Path

import settings as CFG
from qwen_drm_ensemble import (
    atomic_write_json,
    classify_qwen_slots,
    empty_submission,
    load_drm_replica_submissions,
    load_json,
    load_qwen_occurrence_counts,
    merge_qwen_with_drm,
    pool_drm_submissions,
)

WORKING = Path("/kaggle/working")
QWEN_FILTERED = WORKING / "qwen_filtered_submission.json"
QWEN_BACKUP = WORKING / "qwen_submission.json"
SLOT_REPORT_PATH = WORKING / "qwen_slot_report.json"
DRM_OUTPUT = WORKING / "drm-output"
DRM_SUBMISSION = DRM_OUTPUT / "submission.json"
FINAL_SUBMISSION = WORKING / "submission.json"

challenges = load_json(CFG.challenges_path())
if QWEN_FILTERED.is_file():
    qwen_submission = load_json(QWEN_FILTERED)
elif QWEN_BACKUP.is_file():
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
        min_occurrences_attempt_2=int(getattr(CFG, "ENSEMBLE_QWEN_MIN_OCCURRENCES_ATTEMPT_2", 2)),
    )
replica_submissions = load_drm_replica_submissions(DRM_OUTPUT)
if replica_submissions:
    drm_submission = pool_drm_submissions(replica_submissions, challenges)
    print(f"Pooled {len(replica_submissions)} DRM replica submissions")
elif DRM_SUBMISSION.is_file():
    drm_submission = load_json(DRM_SUBMISSION)
else:
    drm_submission = {}
merged, stats = merge_qwen_with_drm(qwen_submission, drm_submission, challenges, slot_report)
stats["drm_replica_count"] = len(replica_submissions)
atomic_write_json(FINAL_SUBMISSION, merged)
atomic_write_json(WORKING / "ensemble_merge_stats.json", stats)
print("Wrote final submission:", FINAL_SUBMISSION)
print("Merge stats:", json.dumps(stats, indent=2))

if not CFG.is_rerun() and os.path.exists(CFG.solutions_path()):
    from arc_loader import ArcDataset
    data = ArcDataset.from_file(CFG.challenges_path()).load_replies(CFG.solutions_path())
    print("Visible ensemble score:", data.validate_submission(merged))
'''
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
    cells[9] = _module_writefile_cell()
    cells.extend(
        [
            _drm_preflight_cell(),
            _run_qwen_cell(),
            _handoff_cell(),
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
    return notebook


def main() -> None:
    notebook = build_notebook()
    OUTPUT_NOTEBOOK.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT_NOTEBOOK}")


if __name__ == "__main__":
    main()
