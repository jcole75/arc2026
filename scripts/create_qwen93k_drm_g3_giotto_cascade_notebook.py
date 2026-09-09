#!/usr/bin/env python3
"""Build the canonical Qwen93k -> DRM-g3 -> Giotto Kaggle cascade."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys
import textwrap


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import create_nvarc93k_canonical_opencode_residual_notebook as canonical  # noqa: E402
import create_qwen93k_drm_ensemble_notebook as qwen_drm  # noqa: E402
import create_qwen93k_secondary_fallback_notebooks as secondary  # noqa: E402
from kaggle_ensemble_storage import audit_nvarc_storage_policy  # noqa: E402
from kaggle_giotto_storage import patch_giotto_setup_cell  # noqa: E402


OUTPUT_NOTEBOOK = ROOT / "notebooks" / "arc2026-qwen93k-drm-g3-giotto-cascade-kaggle.ipynb"
QWEN_DRM_MODULE = ROOT / "src" / "modules" / "qwen_drm_ensemble.py"
CASCADE_MODULE = ROOT / "src" / "modules" / "qwen_drm_giotto_cascade.py"

GIOTTO_REFERENCE_KERNEL = "jcole75/fork-of-refact-1e-colp-8-demor-4-cand-40v-2b-ba"
GIOTTO_REFERENCE_SHA256 = "ad36ef13f3b854fbbf028878d62b5475cdf8f7934c44c0054c6087de65b6cb3f"
THREE_MODEL_REFERENCE_KERNEL = "jcole75/fork-of-arc-2026-nvarc4b-codet5-large-drm-item-fal"
THREE_MODEL_REFERENCE_SHA256 = "cd72c54fb0e2ef0a40a365ad54fd1ad3b6c3d27f916e8d02bf7ad78b3f487512"

TOTAL_SECONDS = 12 * 3600
FINAL_BUFFER_SECONDS = 10 * 60
GIOTTO_RESERVE_SECONDS = 80 * 60
QWEN_DOWNSTREAM_RESERVE_SECONDS = 3 * 3600 + 15 * 60


INTRO = """# ARC Prize 2026 - canonical Qwen93k, DRM-g3, then Giotto

The scored-equivalent NVARC/Qwen93k primary runs first. A frozen,
label-free slot report then sends hard holes and probable invalids to the
best locally tested W1280 DRM configuration: parent-task groups of three,
1,750 optimizer updates per cohort, batch 12, cosine 6e-5 to 6e-6, 1/7
warmup, EMA 0.999, D4/color/translation, and AIRV-8.

The live submission is never pre-vacated. DRM's first priority pool combines
queries with two hard holes and queries whose second attempt is a hard hole.
DRM results merge only after a complete cohort writes an atomic submission.
Giotto then runs only for queries where the original Qwen output had two hard
holes. For those rows, DRM owns attempt_1 and Giotto owns attempt_2; a second
DRM grid remains as the temporary/final fallback if Giotto does not commit a
distinct grid.

The visible editor run performs a structural smoke only and starts none of
the three GPU solvers. The full cascade is enabled only by the competition
rerun environment.
"""


def _text(cell: dict) -> str:
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else str(source)


def _lines(source: str) -> list[str]:
    return source.splitlines(keepends=True)


def _code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(source),
    }


def _markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(source)}


def _replace_once(source: str, old: str, new: str, *, label: str) -> str:
    if source.count(old) != 1:
        raise RuntimeError(f"Patch point changed for {label}: count={source.count(old)}")
    return source.replace(old, new, 1)


def _early_clock_cell() -> dict:
    return _code(
        f"""import json
import os
import time
from pathlib import Path

CASCADE_CLOCK_PATH = Path("/kaggle/working/qwen_drm_giotto_clock.json")
CASCADE_TOTAL_SECONDS = {TOTAL_SECONDS}

if os.getenv("KAGGLE_IS_COMPETITION_RERUN"):
    if CASCADE_CLOCK_PATH.is_file():
        clock = json.loads(CASCADE_CLOCK_PATH.read_text())
        if (
            not isinstance(clock, dict)
            or int(clock.get("total_seconds", -1)) != CASCADE_TOTAL_SECONDS
            or float(clock.get("hard_stop", 0)) <= float(clock.get("start", 0))
        ):
            raise RuntimeError("existing cascade clock is invalid")
    else:
        started = time.time()
        clock = {{
            "format_version": 1,
            "start": started,
            "hard_stop": started + CASCADE_TOTAL_SECONDS,
            "total_seconds": CASCADE_TOTAL_SECONDS,
            "deadline_started_in_first_execution_cell": True,
            "policy": "canonical-qwen-then-drm-g3-then-giotto",
        }}
        temporary = CASCADE_CLOCK_PATH.with_name(CASCADE_CLOCK_PATH.name + ".tmp")
        temporary.write_text(json.dumps(clock, sort_keys=True) + "\\n")
        temporary.replace(CASCADE_CLOCK_PATH)
    print("Cascade deadline:", json.dumps(clock, sort_keys=True))
else:
    print("VISIBLE_SMOKE: hidden cascade clock not started")
"""
    )


def _guard_cell(
    runtime_hashes: dict[str, list[str]],
    normalized_settings_sha256: str,
) -> dict:
    cell = canonical._clock_and_visible_guard_cell(
        runtime_hashes,
        normalized_settings_sha256,
    )
    source = _text(cell)
    source = source.replace(
        "/kaggle/working/nvarc_opencode_clock.json",
        "/kaggle/working/qwen_drm_giotto_clock.json",
    )
    source = source.replace(
        "scored-equivalent-primary-then-residual-time-holes-only",
        "canonical-qwen-then-drm-g3-then-giotto",
    )
    source = source.replace(
        "NVARC or OpenCode",
        "Qwen, DRM, or Giotto",
    )
    source = source.replace(
        "hidden competition reruns use the scored-equivalent primary",
        "hidden competition reruns use the full staged cascade",
    )
    return _code(source)


def _module_cell(path: Path, target: str) -> dict:
    content = path.read_text(encoding="utf-8")
    return _code(f"%%writefile {target}\n{content}")


def _primary_execution_cell() -> dict:
    source = _text(canonical._primary_execution_cell())
    source = _replace_once(
        source,
        "import json\nimport subprocess\n",
        "import json\nimport os\nimport subprocess\n",
        label="primary os import",
    )
    source = _replace_once(
        source,
        '    run_all_path.write_text(patched)\n    return original\n',
        '''    deadline_marker = "    end_time = CFG.compute_end_time()\\n"
    if patched.count(deadline_marker) != 1:
        raise RuntimeError("run_all.py end-time marker changed")
    patched = patched.replace("import subprocess\\n", "import os\\nimport subprocess\\n", 1)
    patched = patched.replace(
        deadline_marker,
        "    end_time = min(CFG.compute_end_time(), float(os.environ[\\\"CASCADE_QWEN_HARD_STOP\\\"]))\\n",
        1,
    )
    run_all_path.write_text(patched)
    return original
''',
        label="primary deadline patch",
    )
    source = _replace_once(
        source,
        "else:\n    # In a rerun, replace any stale process receipt before starting the child.\n",
        f'''else:
    cascade_clock = json.loads(
        Path("/kaggle/working/qwen_drm_giotto_clock.json").read_text()
    )
    qwen_stage_hard_stop = float(cascade_clock["hard_stop"]) - {QWEN_DOWNSTREAM_RESERVE_SECONDS}
    os.environ["CASCADE_QWEN_HARD_STOP"] = str(qwen_stage_hard_stop)
    print(
        "Qwen stage deadline:",
        qwen_stage_hard_stop,
        "reserved downstream seconds:",
        {QWEN_DOWNSTREAM_RESERVE_SECONDS},
    )
    # In a rerun, replace any stale process receipt before starting the child.
''',
        label="primary stage deadline",
    )
    old_success = '''    success = bool(
        process_returncode == 0
        and starter_returncode == 0
        and process_error is None
        and candidate_report.get("valid") is True
        and int(candidate_report.get("usable_nonzero_grid_count", 0)) > 0
        and candidate_sha256 is not None
    )
    restored_last_valid = False
    if success:
        _atomic_write_bytes(last_valid_path, submission_path.read_bytes())
    elif last_valid_path.is_file():
'''
    new_success = '''    process_success = bool(
        process_returncode == 0
        and starter_returncode == 0
        and process_error is None
    )
    cascade_eligible = bool(
        candidate_report.get("valid") is True
        and candidate_sha256 is not None
    )
    restored_last_valid = False
    if cascade_eligible:
        # Any structurally valid Qwen result remains useful. Even an all-hole
        # result is a valid handoff because DRM can attempt the complete pool.
        _atomic_write_bytes(last_valid_path, submission_path.read_bytes())
    elif last_valid_path.is_file():
'''
    source = _replace_once(source, old_success, new_success, label="partial-valid handoff")
    source = source.replace('"status": "success" if success else "failed",', '''"status": (
            "success" if process_success and cascade_eligible
            else "partial_valid" if cascade_eligible
            else "failed"
        ),
        "cascade_eligible": cascade_eligible,
        "qwen_stage_hard_stop": qwen_stage_hard_stop,''')
    source = source.replace("if not success:", "if not cascade_eligible:")
    source = source.replace("OpenCode will not run", "DRM/Giotto will not run")
    source = source.replace(
        'else:\n        print("NVARC primary success receipt:", json.dumps(receipt, sort_keys=True))',
        '''else:
        print("NVARC primary handoff receipt:", json.dumps(receipt, sort_keys=True))''',
    )
    return _code(source)


def _hidden_drm_preflight_cell() -> dict:
    source = _text(qwen_drm._drm_preflight_cell())
    wrapped = """import settings as CFG

if CFG.is_rerun():
__BODY__
else:
    DRM_PREFLIGHT_ROOT = None
    DRM_PREFLIGHT_OK = False
    print("VISIBLE_SMOKE: DRM preflight skipped")
""".replace("__BODY__", textwrap.indent(source, "    "))
    return _code(wrapped)


def _drm_plan_cell() -> dict:
    return _code(
        f'''import json
import os
import time
from pathlib import Path

import settings as CFG
from qwen_drm_ensemble import (
    atomic_write_json,
    classify_qwen_slots,
    empty_submission,
    load_json,
    load_qwen_occurrence_counts,
    prioritize_fallback_items,
    summarize_slot_report,
    write_taskwise_fallback_challenges,
)
from qwen_drm_giotto_cascade import qwen_unanswered_base_keys

WORKING = Path("/kaggle/working")
FINAL_SUBMISSION = WORKING / "submission.json"
QWEN_SUBMISSION = WORKING / "qwen_submission.json"
SLOT_REPORT_PATH = WORKING / "qwen_slot_report.json"
PLAN_PATH = WORKING / "drm_priority_plan.json"
DRM_OUTPUT = WORKING / "drm-output"
REMAINING_ROOT = WORKING / "drm-remaining"
CLOCK_PATH = WORKING / "qwen_drm_giotto_clock.json"

if not CFG.is_rerun():
    atomic_write_json(
        WORKING / "cascade_visible_smoke_receipt.json",
        {{
            "format_version": 1,
            "status": "VISIBLE_FAST_COMPLETE",
            "gpu_solvers_started": [],
            "policy": "qwen-drm-g3-giotto",
        }},
    )
    os.environ.pop("DRM_PRIORITY_PLAN_PATH", None)
    print("VISIBLE_FAST_COMPLETE: Qwen, DRM, and Giotto were not started")
else:
    challenges = load_json(CFG.challenges_path())
    receipt_path = WORKING / "nvarc_primary_process_receipt.json"
    receipt = load_json(receipt_path) if receipt_path.is_file() else {{}}
    if receipt.get("cascade_eligible") is not True or not FINAL_SUBMISSION.is_file():
        if not FINAL_SUBMISSION.is_file():
            atomic_write_json(FINAL_SUBMISSION, empty_submission(challenges))
        print("No usable Qwen handoff; preserving a structural output.")
        os.environ.pop("DRM_PRIORITY_PLAN_PATH", None)
    else:
        qwen_submission = load_json(FINAL_SUBMISSION)
        atomic_write_json(QWEN_SUBMISSION, qwen_submission)
        atomic_write_json(FINAL_SUBMISSION, qwen_submission)

        occurrence_counts = load_qwen_occurrence_counts(CFG.OUTPUT_DIR)
        slot_report = classify_qwen_slots(
            qwen_submission,
            challenges,
            occurrence_counts=occurrence_counts,
            min_occurrences_attempt_1=1,
            min_occurrences_attempt_2=2,
        )
        summary = summarize_slot_report(slot_report)
        priority = prioritize_fallback_items(slot_report)
        unanswered = qwen_unanswered_base_keys(slot_report)
        atomic_write_json(
            SLOT_REPORT_PATH,
            {{
                "summary": summary,
                "slots": slot_report,
                "qwen_unanswered_base_keys": unanswered,
                "probable_invalid_policy": [
                    "malformed_grid",
                    "undecoded_placeholder",
                    "query_input_copy",
                    "singleton_attempt_2_when_occurrence_sidecars_exist",
                ],
            }},
        )
        print("Frozen Qwen slot report:", json.dumps(summary, indent=2))
        print("Qwen-unanswered query count:", len(unanswered))

        # Coalesce every targeted query from the same parent into its highest
        # priority phase. The DRM challenge keeps all sibling queries for
        # parent-task TTT, while the manifest permits only targeted rows back.
        phase_specs = (
            ("top2_holes", ("both_missing", "missing_second")),
            ("missing_first", ("missing_first",)),
            ("invalid", ("invalid",)),
        )
        task_phase = {{}}
        targets_by_task = {{}}
        for phase_name, queue_names in phase_specs:
            for queue_name in queue_names:
                for raw_target in priority[queue_name]:
                    target = dict(raw_target)
                    task_id = str(target["task_id"])
                    task_phase.setdefault(task_id, phase_name)
                    targets_by_task.setdefault(task_id, []).append(target)

        phases = []
        for phase_index, (phase_name, _queue_names) in enumerate(phase_specs):
            targets = [
                target
                for task_id, task_targets in targets_by_task.items()
                if task_phase[task_id] == phase_name
                for target in task_targets
            ]
            if not targets:
                continue
            phase_root = REMAINING_ROOT / f"priority_{{phase_index}}_{{phase_name}}"
            challenge_path = phase_root / "arc-agi_test_challenges.json"
            manifest = write_taskwise_fallback_challenges(
                challenges,
                targets,
                challenge_path,
                manifest_destination=phase_root / "fallback_manifest.json",
                synthetic_prefix=f"drm_{{phase_index}}_{{phase_name}}",
            )
            phases.append(
                {{
                    "index": phase_index,
                    "name": phase_name,
                    "challenge_path": str(challenge_path),
                    "manifest_path": manifest["manifest_path"],
                    "task_ids": manifest["order"],
                    "task_count": int(manifest["task_count"]),
                    "target_count": int(manifest["target_count"]),
                    "test_item_count": int(manifest["test_item_count"]),
                    "output_dir": str(DRM_OUTPUT / f"priority_{{phase_index}}_{{phase_name}}"),
                }}
            )

        clock = load_json(CLOCK_PATH)
        overall_hard_stop = float(clock["hard_stop"])
        drm_hard_stop = overall_hard_stop - {GIOTTO_RESERVE_SECONDS + FINAL_BUFFER_SECONDS}
        plan = {{
            "format_version": 3,
            "status": (
                "ready"
                if phases
                and globals().get("DRM_PREFLIGHT_OK") is True
                and drm_hard_stop - time.time() > 600
                else "skipped"
            ),
            "priority_order": [name for name, _queue_names in phase_specs],
            "phases": phases,
            "group_size": 3,
            "group_unit": "parent_tasks",
            "gpu_count": 4,
            "hard_stop": drm_hard_stop,
            "overall_hard_stop": overall_hard_stop,
            "giotto_reserve_seconds": {GIOTTO_RESERVE_SECONDS},
            "drm_runner_buffer_seconds": 120,
            "overall_final_buffer_seconds": {FINAL_BUFFER_SECONDS},
            "settings": {{
                "checkpoint": "w1280_step_1600000",
                "ttt_steps_per_cohort": 1750,
                "materialized_parent_epochs": 3500,
                "batch_size": 12,
                "airv": 8,
                "optimizer": "adam_atan2",
                "learning_rate": 6e-5,
                "schedule": "cosine",
                "lr_min_ratio": 0.1,
                "warmup_fraction": 1 / 7,
                "ema": 0.999,
                "support_aux": "none",
            }},
        }}
        atomic_write_json(PLAN_PATH, plan)
        print("DRM g3 plan:", json.dumps(plan, indent=2))

        for key in list(os.environ):
            if key.startswith("DRM_"):
                os.environ.pop(key, None)
        if plan["status"] == "ready":
            DRM_OUTPUT.mkdir(parents=True, exist_ok=True)
            os.environ.update(
                {{
                    "DRM_PRIORITY_PLAN_PATH": str(PLAN_PATH),
                    "DRM_CHALLENGES_PATH": phases[0]["challenge_path"],
                    "DRM_OUTPUT_DIR": str(DRM_OUTPUT),
                    "DRM_TASK_GROUP_SIZE": "3",
                    "DRM_MAX_GROUP_SIZE": "3",
                    "DRM_NUM_GPUS": "auto",
                    "DRM_BALANCE_COHORT_COSTS": "false",
                    "DRM_PUBLIC_MAX_TASKS": "0",
                    "DRM_TTT_TASK_EPOCHS_PER_PARENT": "3500",
                    "DRM_TTT_MAX_STEPS": "1750",
                    "DRM_TTT_SAMPLING_MODE": "materialized_epochs",
                    "DRM_TTT_BUDGET_MODE": "per-cohort",
                    "DRM_TTT_BATCH_SIZE": "12",
                    "DRM_TTT_AUGMENTATION_POOL_PER_PARENT": "0",
                    "DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM": "8",
                    "DRM_EVAL_BATCH_SIZE": "32",
                    "DRM_TTT_EMA_RATE": "0.999",
                    "DRM_LR_WARMUP_FRACTION": "0.14285714285714285",
                    "DRM_SUPPORT_AUX": "none",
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
                }}
            )
        else:
            os.environ.pop("DRM_PRIORITY_PLAN_PATH", None)
            print("DRM skipped; Qwen submission remains live.")
'''
    )


def _drm_runtime_cell() -> dict:
    source = _text(qwen_drm._drm_cell())
    source = source.replace(
        "remap_itemized_fallback_candidates",
        "remap_taskwise_fallback_candidates",
    )
    marker = "        combined_candidates = combine_fallback_candidate_maps(candidate_maps)\n"
    replacement = marker + '''        atomic_write_json(
            working / "drm_fallback_candidates.json",
            combined_candidates,
        )
'''
    if source.count(marker) != 1:
        raise RuntimeError("DRM progressive candidate marker changed")
    source = source.replace(marker, replacement, 1)
    source = _replace_once(
        source,
        '    final_buffer = int(plan.get("final_buffer_seconds", 600))\n',
        '    runner_buffer = int(plan.get("drm_runner_buffer_seconds", 120))\n',
        label="DRM runner buffer",
    )
    source = _replace_once(
        source,
        "            int(hard_stop - ensemble_time.time() - final_buffer),\n",
        "            int(hard_stop - ensemble_time.time() - runner_buffer),\n",
        label="DRM deadline runner buffer",
    )
    return _code(source)


def _giotto_plan_cell() -> dict:
    return _code(
        f'''import json
import os
import time
from pathlib import Path

import settings as CFG
from qwen_drm_ensemble import (
    atomic_write_json,
    load_json,
    prioritize_fallback_items,
    write_itemized_fallback_challenges,
)

WORKING = Path("/kaggle/working")
GIOTTO_PLAN_PATH = WORKING / "giotto_fallback_plan.json"

if not CFG.is_rerun():
    print("VISIBLE_SMOKE: Giotto plan skipped")
elif not (WORKING / "qwen_slot_report.json").is_file():
    atomic_write_json(
        GIOTTO_PLAN_PATH,
        {{"format_version": 2, "status": "skipped", "phases": []}},
    )
    print("Giotto plan skipped because the Qwen handoff is unavailable")
else:
    slot_payload = load_json(WORKING / "qwen_slot_report.json")
    slot_report = slot_payload["slots"]
    targets = prioritize_fallback_items(slot_report)["both_missing"]
    challenges = load_json(CFG.challenges_path())
    phases = []
    if targets:
        phase_root = WORKING / "giotto-remaining" / "qwen_unanswered"
        challenge_path = phase_root / "arc-agi_test_challenges.json"
        manifest = write_itemized_fallback_challenges(
            challenges,
            targets,
            challenge_path,
            manifest_destination=phase_root / "fallback_manifest.json",
            synthetic_prefix="giotto_qwen_unanswered",
        )
        phases.append(
            {{
                "name": "qwen_unanswered",
                "challenge_path": str(challenge_path),
                "manifest_path": manifest["manifest_path"],
                "task_ids": manifest["order"],
                "task_count": len(manifest["order"]),
                "target_count": len(targets),
                "output_dir": str(WORKING / "giotto-output" / "qwen_unanswered"),
            }}
        )
    clock = load_json(WORKING / "qwen_drm_giotto_clock.json")
    stage_hard_stop = float(clock["hard_stop"]) - {FINAL_BUFFER_SECONDS}
    plan = {{
        "format_version": 2,
        "status": "ready" if phases and stage_hard_stop - time.time() > 600 else "skipped",
        "phases": phases,
        "stage_hard_stop": stage_hard_stop,
        "final_buffer_seconds": {FINAL_BUFFER_SECONDS},
        "reference_kernel": {GIOTTO_REFERENCE_KERNEL!r},
        "reference_source_sha256": {GIOTTO_REFERENCE_SHA256!r},
        "slot_policy": "attempt_2_only_for_original_qwen_both_missing",
        "code_runtime_root": str(WORKING / "secondary-runtime"),
    }}
    atomic_write_json(GIOTTO_PLAN_PATH, plan)
    print("Giotto plan:", json.dumps(plan, indent=2))
'''
    )


def _giotto_runtime_setup_cell() -> dict:
    preflight = _text(secondary._secondary_preflight_cell("giotto"))
    extract = _text(secondary._extract_solution_code_cell())
    body = preflight + "\n" + extract
    wrapped = """import settings as CFG

if CFG.is_rerun():
__BODY__
else:
    SECONDARY_PREFLIGHT_OK = False
    SECONDARY_RUNTIME_READY = False
    print("VISIBLE_SMOKE: Giotto runtime extraction skipped")
""".replace("__BODY__", textwrap.indent(body, "    "))
    return _code(patch_giotto_setup_cell(wrapped))


def _giotto_supervisor_cell() -> dict:
    return _code(
        r'''import json
import os
from pathlib import Path
import subprocess
import sys
import time

import settings as CFG
from qwen_drm_ensemble import (
    atomic_write_json,
    load_json,
    remap_itemized_fallback_candidates,
)
from qwen_drm_giotto_cascade import merge_qwen_drm_giotto

WORKING = Path("/kaggle/working")
FINAL_PATH = WORKING / "submission.json"
QWEN_PATH = WORKING / "qwen_submission.json"
SLOT_REPORT_PATH = WORKING / "qwen_slot_report.json"
DRM_CANDIDATES_PATH = WORKING / "drm_fallback_candidates.json"
GIOTTO_CANDIDATES_PATH = WORKING / "giotto_fallback_candidates.json"
STATS_PATH = WORKING / "cascade_merge_stats.json"
PLAN_PATH = WORKING / "giotto_fallback_plan.json"


def publish(trigger: str, phase_name: str | None, giotto_candidates: dict) -> None:
    qwen = load_json(QWEN_PATH)
    challenges = load_json(CFG.challenges_path())
    slot_report = load_json(SLOT_REPORT_PATH)["slots"]
    drm = load_json(DRM_CANDIDATES_PATH) if DRM_CANDIDATES_PATH.is_file() else {}
    merged, stats = merge_qwen_drm_giotto(
        qwen,
        drm,
        giotto_candidates,
        challenges,
        slot_report,
    )
    stats.update(
        {
            "trigger": trigger,
            "phase": phase_name,
            "published_unix": time.time(),
        }
    )
    atomic_write_json(GIOTTO_CANDIDATES_PATH, giotto_candidates)
    atomic_write_json(FINAL_PATH, merged)
    atomic_write_json(STATS_PATH, stats)
    print("Published cascade merge:", json.dumps(stats, sort_keys=True), flush=True)


if not CFG.is_rerun():
    print("VISIBLE_SMOKE: Giotto execution skipped")
elif not QWEN_PATH.is_file() or not SLOT_REPORT_PATH.is_file():
    print("Giotto skipped because the Qwen handoff is unavailable")
else:
    plan = load_json(PLAN_PATH) if PLAN_PATH.is_file() else {"status": "skipped", "phases": []}
    giotto_candidates = (
        load_json(GIOTTO_CANDIDATES_PATH)
        if GIOTTO_CANDIDATES_PATH.is_file()
        else {}
    )
    publish("before_giotto", None, giotto_candidates)
    runtime_root = Path(plan.get("code_runtime_root", ""))
    runtime_ready = bool(
        plan.get("status") == "ready"
        and globals().get("SECONDARY_PREFLIGHT_OK") is True
        and globals().get("SECONDARY_RUNTIME_READY") is True
        and (runtime_root / "src" / "main.py").is_file()
    )
    if not runtime_ready:
        print("Giotto runtime or plan unavailable; preserving Qwen/DRM output")
    else:
        hard_stop = float(plan["stage_hard_stop"])
        for phase in plan.get("phases", []):
            remaining = int(hard_stop - time.time())
            if remaining <= 300:
                print("Giotto skipped for insufficient runway:", remaining)
                break
            phase_name = str(phase["name"])
            output_dir = Path(phase["output_dir"])
            output_dir.mkdir(parents=True, exist_ok=True)
            submission_path = output_dir / "submission.json"
            env = os.environ.copy()
            pythonpath = str(runtime_root)
            if env.get("PYTHONPATH"):
                pythonpath += os.pathsep + env["PYTHONPATH"]
            env.update(
                {
                    "PYTHONPATH": pythonpath,
                    "ARC_DATA_PATH": str(phase["challenge_path"]),
                    "DATA_PATH": str(phase["challenge_path"]),
                    "TEST_MODE": "false",
                    "DETECT_TEST_MODE_ID": "false",
                    "TOTAL_TIME_MINUTES": str(max(1, (remaining - 120) // 60)),
                    "BUFFER_TIME_MINUTES": "2",
                    "MODEL_TIME_LIMIT_PROPORTIONAL": "false",
                    "GLOBAL_TTT_ENABLED": "true",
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
                    "SE": "1",
                    "SAVE_STEPS": "2000",
                    "RELOAD_PATH": str(output_dir / "model_fine_tuned"),
                    "WANDB_DISABLED": "true",
                    "WANDB_MODE": "disabled",
                    "ARC_SKIP_GIT_CHANGES_ARCHIVE": "1",
                }
            )
            print(
                "Starting Giotto for original Qwen-unanswered items:",
                phase["task_count"],
                "remaining_seconds=",
                remaining,
                flush=True,
            )
            process = subprocess.Popen(
                [sys.executable, "-u", "-m", "src.main"],
                cwd=str(output_dir),
                env=env,
            )
            signature = None
            timed_out = False
            while process.poll() is None:
                if submission_path.is_file():
                    stat = submission_path.stat()
                    current = (stat.st_mtime_ns, stat.st_size)
                    if current != signature:
                        phase_map = remap_itemized_fallback_candidates(
                            load_json(submission_path),
                            phase["manifest_path"],
                        )
                        giotto_candidates.update(phase_map)
                        publish("giotto_commit", phase_name, giotto_candidates)
                        signature = current
                if time.time() >= hard_stop:
                    timed_out = True
                    process.terminate()
                    try:
                        process.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=20)
                    break
                time.sleep(2)
            if submission_path.is_file():
                phase_map = remap_itemized_fallback_candidates(
                    load_json(submission_path),
                    phase["manifest_path"],
                )
                giotto_candidates.update(phase_map)
                publish("giotto_final", phase_name, giotto_candidates)
            code = process.wait()
            print(
                "Giotto phase finished:",
                phase_name,
                "return_code=",
                code,
                "owned_timeout=",
                timed_out,
                flush=True,
            )
            if code != 0:
                break
    publish("cascade_finished", None, giotto_candidates)
'''
    )


def _final_validation_cell() -> dict:
    return _code(
        f'''import hashlib
import json
from pathlib import Path

import settings as CFG
from qwen_drm_ensemble import grids_equal, is_valid_arc_grid, load_json

WORKING = Path("/kaggle/working")
FINAL_PATH = WORKING / "submission.json"
challenges = load_json(CFG.challenges_path())
submission = load_json(FINAL_PATH)
if set(submission) != set(challenges):
    raise RuntimeError("final cascade task set does not match challenges")
grid_count = 0
for task_id, task in challenges.items():
    rows = submission.get(task_id)
    if not isinstance(rows, list) or len(rows) != len(task.get("test", [])):
        raise RuntimeError(f"final cascade row mismatch: {{task_id}}")
    for row in rows:
        if not isinstance(row, dict) or set(row) != {{"attempt_1", "attempt_2"}}:
            raise RuntimeError(f"final cascade attempt keys invalid: {{task_id}}")
        for attempt in ("attempt_1", "attempt_2"):
            if not is_valid_arc_grid(row[attempt]):
                raise RuntimeError(f"final cascade grid invalid: {{task_id}}/{{attempt}}")
            grid_count += 1

if CFG.is_rerun() and (WORKING / "qwen_submission.json").is_file():
    qwen = load_json(WORKING / "qwen_submission.json")
    report = load_json(WORKING / "qwen_slot_report.json")["slots"]
    for task_id, rows in report.items():
        for query_index, status in enumerate(rows):
            for attempt in status.get("kept", []):
                if not grids_equal(
                    submission[task_id][query_index][attempt],
                    qwen[task_id][query_index][attempt],
                ):
                    raise RuntimeError(
                        f"retained Qwen slot changed: {{task_id}}_{{query_index}}/{{attempt}}"
                    )

receipt = {{
    "format_version": 1,
    "status": "complete",
    "competition_rerun": bool(CFG.is_rerun()),
    "task_count": len(challenges),
    "query_count": sum(len(task.get("test", [])) for task in challenges.values()),
    "grid_count": grid_count,
    "submission_sha256": hashlib.sha256(FINAL_PATH.read_bytes()).hexdigest(),
    "canonical_qwen_source_sha256": {canonical.CANONICAL_SOURCE_SHA256!r},
    "giotto_reference_kernel": {GIOTTO_REFERENCE_KERNEL!r},
    "giotto_reference_source_sha256": {GIOTTO_REFERENCE_SHA256!r},
    "three_model_reference_kernel": {THREE_MODEL_REFERENCE_KERNEL!r},
    "three_model_reference_source_sha256": {THREE_MODEL_REFERENCE_SHA256!r},
}}
output = WORKING / "qwen_drm_g3_giotto_cascade_receipt.json"
temporary = output.with_name(output.name + ".tmp")
temporary.write_text(json.dumps(receipt, sort_keys=True) + "\\n")
temporary.replace(output)
print("Final cascade validation:", json.dumps(receipt, sort_keys=True))
'''
    )


def build_notebook() -> dict:
    source_sha256 = hashlib.sha256(canonical.CANONICAL_SOURCE_NOTEBOOK.read_bytes()).hexdigest()
    if source_sha256 != canonical.CANONICAL_SOURCE_SHA256:
        raise RuntimeError("canonical scored NVARC notebook hash mismatch")
    for path in (QWEN_DRM_MODULE, CASCADE_MODULE):
        if not path.is_file():
            raise FileNotFoundError(path)

    source = json.loads(canonical.CANONICAL_SOURCE_NOTEBOOK.read_text(encoding="utf-8"))
    normalized = copy.deepcopy(source)
    normalized_settings = canonical._normalized_settings_cell(source)
    normalized["cells"][2] = normalized_settings
    runtime_hashes = canonical._runtime_file_hashes(normalized)
    normalized_settings_sha256 = hashlib.sha256(
        _text(normalized_settings).encode()
    ).hexdigest()

    cells = copy.deepcopy(normalized["cells"][:2])
    cells.insert(0, _markdown(INTRO))
    cells.append(_early_clock_cell())
    cells.extend(copy.deepcopy(normalized["cells"][2:9]))
    cells.extend(
        [
            _guard_cell(runtime_hashes, normalized_settings_sha256),
            _module_cell(QWEN_DRM_MODULE, "qwen_drm_ensemble.py"),
            _module_cell(CASCADE_MODULE, "qwen_drm_giotto_cascade.py"),
            _primary_execution_cell(),
            _hidden_drm_preflight_cell(),
            _drm_plan_cell(),
            _drm_runtime_cell(),
            _giotto_plan_cell(),
            _giotto_runtime_setup_cell(),
            _giotto_supervisor_cell(),
            _final_validation_cell(),
        ]
    )
    metadata = copy.deepcopy(source["metadata"])
    metadata.setdefault("kaggle", {})["accelerator"] = "nvidiaL4"
    metadata["kaggle"]["isGpuEnabled"] = True
    metadata["kaggle"]["isInternetEnabled"] = False
    notebook = {
        "cells": cells,
        "metadata": metadata,
        "nbformat": source["nbformat"],
        "nbformat_minor": source["nbformat_minor"],
    }
    audit_nvarc_storage_policy(notebook)
    return notebook


def main() -> int:
    notebook = build_notebook()
    OUTPUT_NOTEBOOK.write_text(
        json.dumps(notebook, indent=1) + "\n",
        encoding="utf-8",
    )
    print("Wrote", OUTPUT_NOTEBOOK)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
