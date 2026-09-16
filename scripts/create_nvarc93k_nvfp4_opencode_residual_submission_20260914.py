#!/usr/bin/env python3
"""Combine the scored NVARC93K primary with the proven NVFP4 OpenCode filler.

The NVARC cells come from the already-audited canonical residual notebook.  The
OpenCode cell comes from the exact standalone notebook behind Kaggle submission
56135363 (public score 9.58).  Only its orchestration is changed: it inherits
the primary's startup clock, selects NVARC hole tasks, and starts from the full
NVARC checkpoint instead of an empty submission.
"""

from __future__ import annotations

import hashlib
import ast
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PRIMARY_NOTEBOOK = ROOT / "notebooks/arc2026-nvarc93k-canonical-opencode-residual-l4x4-kaggle.ipynb"
FILLER_NOTEBOOK = ROOT / "notebooks/arc2026-opencode-qwen38-l4x4-solver3-submission-20260909.ipynb"
OUTPUT_NOTEBOOK = ROOT / "notebooks/arc2026-nvarc93k-nvfp4-opencode-residual-20260914.ipynb"

PRIMARY_SHA256 = "804340d9eb6e7cacc0beb5fa0c5ae522447958e07e47de14180b228e14375f0b"
FILLER_SHA256 = "bc465a90c8a9ba85b55b9221ac51949bc1a6c1e0c189c86757677f0afe74a988"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def text(cell: dict) -> str:
    value = cell.get("source", "")
    return "".join(value) if isinstance(value, list) else str(value)


def lines(value: str) -> list[str]:
    return value.splitlines(keepends=True)


def minimal_handoff_module_cell(cell: dict) -> dict:
    """Retain only the two modules used by the NVARC handoff cells.

    The old residual notebook embedded six files, including its obsolete GGUF
    runner.  Keeping those unused files would push this combined notebook over
    Kaggle's source-size limit.
    """
    tree = ast.parse(text(cell))
    payload = None
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "embedded" for target in node.targets)
        ):
            payload = ast.literal_eval(node.value)
            break
    if not isinstance(payload, dict):
        raise RuntimeError("could not recover pinned handoff modules")
    names = ("src/modules/arc_tools.py", "src/modules/nvarc_opencode_ensemble.py")
    selected = {name: payload[name] for name in names}
    expected = {
        name: hashlib.sha256(content.encode()).hexdigest()
        for name, content in selected.items()
    }
    source = (
        "import hashlib\nfrom pathlib import Path\n\n"
        f"embedded = {selected!r}\n"
        f"expected = {expected!r}\n"
        "for relative, content in embedded.items():\n"
        "    if hashlib.sha256(content.encode()).hexdigest() != expected[relative]:\n"
        "        raise RuntimeError(f'pinned handoff module hash mismatch: {relative}')\n"
        "    destination = Path(relative)\n"
        "    destination.parent.mkdir(parents=True, exist_ok=True)\n"
        "    destination.write_text(content)\n"
        "print('Wrote minimal pinned NVARC handoff modules:', sorted(embedded))\n"
    )
    return {
        "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
        "source": lines(source),
    }


def attachment_path_compatible_cell(cell: dict) -> dict:
    """Accept both Kaggle competition mount layouts before reading inputs."""
    source = text(cell)
    marker = "import settings as CFG\n\n"
    resolver = r'''import settings as CFG

_challenge_filename = (
    "arc-agi_test_challenges.json"
    if CFG.is_rerun()
    else "arc-agi_evaluation_challenges.json"
)
_configured_challenges = Path(CFG.challenges_path())
if not _configured_challenges.is_file():
    _challenge_candidates = [
        Path("/kaggle/input/competitions/arc-prize-2026-arc-agi-2") / _challenge_filename,
        Path("/kaggle/input/arc-prize-2026-arc-agi-2") / _challenge_filename,
    ]
    _resolved_challenges = next(
        (candidate for candidate in _challenge_candidates if candidate.is_file()),
        None,
    )
    if _resolved_challenges is None:
        raise FileNotFoundError(
            f"required competition attachment is missing: {_challenge_filename}"
        )
    if CFG.is_rerun():
        CFG.TEST_CHALLENGES_PATH = str(_resolved_challenges)
    else:
        CFG.EVALUATION_CHALLENGES_PATH = str(_resolved_challenges)
    print("Resolved Kaggle competition mount:", _resolved_challenges)

'''
    if source.count(marker) != 1:
        raise RuntimeError("unexpected NVARC clock/visible-guard import layout")
    source = source.replace(marker, resolver, 1)
    # The visible structural runner is executed in a new Python process and
    # therefore cannot see the in-memory CFG adjustment above.  Its input is
    # the now-observed visible competition mount; the hidden primary never
    # installs this quota-saving runner.
    child_old = "challenges = json.loads(Path(CFG.challenges_path()).read_text())"
    child_new = (
        "challenges = json.loads(Path("
        "\"/kaggle/input/arc-prize-2026-arc-agi-2/"
        "arc-agi_evaluation_challenges.json\").read_text())"
    )
    if source.count(child_old) != 1:
        raise RuntimeError("unexpected visible structural runner challenge read")
    source = source.replace(child_old, child_new, 1)
    result = json.loads(json.dumps(cell))
    result["source"] = lines(source)
    return result


RESIDUAL_MAIN = r'''
def _retained_primary_slots(primary, candidate, slot_payload):
    slots = slot_payload.get("slots") if isinstance(slot_payload, dict) else None
    if not isinstance(slots, dict):
        raise RuntimeError("NVARC slot report is malformed")
    checked = 0
    for task_id, rows in slots.items():
        for test_index, status in enumerate(rows):
            kept = status.get("kept", []) if isinstance(status, dict) else []
            for attempt in kept:
                if attempt not in {"attempt_1", "attempt_2"}:
                    raise RuntimeError("NVARC slot report has an unknown attempt")
                if candidate[task_id][test_index][attempt] != primary[task_id][test_index][attempt]:
                    raise RuntimeError(
                        f"OpenCode changed retained NVARC slot {task_id}:{test_index}:{attempt}"
                    )
                checked += 1
    return checked


def _restore_primary_if_needed(primary, challenges, slot_payload):
    try:
        candidate = json.loads(ROOT_SUBMISSION.read_text())
        if not _valid_submission(candidate, challenges):
            raise RuntimeError("final submission lost full challenge shape")
        checked = _retained_primary_slots(primary, candidate, slot_payload)
        STATE["primary_integrity"] = {
            "retained_slots_checked": checked,
            "preserved": True,
            "primary_sha256": hashlib.sha256(
                (json.dumps(primary, sort_keys=True, separators=(",", ":")) + "\n").encode()
            ).hexdigest(),
        }
        return True
    except BaseException as exc:
        _atomic_submission(primary, challenges)
        STATE["primary_integrity"] = {
            "preserved": False,
            "restored_primary": True,
            "error": f"{type(exc).__name__}: {exc}",
        }
        return False


def main():
    primary = None
    challenges = None
    slot_payload = None
    try:
        challenge_path = _competition_file(HIDDEN_RERUN)
        challenges = _load_challenges(challenge_path)
        if not HIDDEN_RERUN:
            STATE["status"] = "visible_structural_preflight_only"
            STATE["competition"] = {
                "mode": "visible_evaluation_full",
                "path": str(challenge_path),
                "sha256": digest(challenge_path),
                "task_count": len(challenges),
                "query_labels_read": False,
            }
            return

        primary_path = Path("/kaggle/working/nvarc_submission.json")
        plan_path = Path("/kaggle/working/opencode_fallback_plan.json")
        slots_path = Path("/kaggle/working/nvarc_slot_report.json")
        for required in (primary_path, plan_path, slots_path):
            if not required.is_file():
                raise RuntimeError(f"required NVARC handoff is missing: {required.name}")
        primary = json.loads(primary_path.read_text())
        plan = json.loads(plan_path.read_text())
        slot_payload = json.loads(slots_path.read_text())
        if not _valid_submission(primary, challenges):
            raise RuntimeError("NVARC primary is not a full-shape submission")
        current = json.loads(ROOT_SUBMISSION.read_text())
        if current != primary:
            raise RuntimeError("root checkpoint differs from the audited NVARC handoff")

        jobs = plan.get("jobs") if isinstance(plan, dict) else None
        if not isinstance(jobs, list):
            raise RuntimeError("NVARC fallback plan has no jobs list")
        hole_ids = [str(job.get("task_id")) for job in jobs if isinstance(job, dict)]
        if len(hole_ids) != len(jobs) or len(set(hole_ids)) != len(hole_ids):
            raise RuntimeError("NVARC fallback task list is missing or duplicated")
        random.Random(20260909).shuffle(hole_ids)
        ordered_ids = hole_ids + [task_id for task_id in sorted(challenges) if task_id not in set(hole_ids)]
        ordered_path = WORK / "ordered_challenges.json"
        ordered_path.write_text(json.dumps({task_id: challenges[task_id] for task_id in ordered_ids}) + "\n")
        STATE["competition"] = {
            "mode": "hidden_test",
            "path": str(challenge_path),
            "sha256": digest(challenge_path),
            "task_count": len(challenges),
            "selected_task_ids": hole_ids,
            "selected_task_count": len(hole_ids),
            "selection": "explicit NVARC hole tasks only; shuffled with Python Random seed 20260909",
            "task_order_seed": 20260909,
            "ordered_challenges_sha256": digest(ordered_path),
            "query_labels_read": False,
            "generation_query_labels_read": False,
        }
        STATE["training_task_ids"] = []
        STATE["public_task_ids"] = hole_ids
        STATE["submission_policy"] = "preserve-all-valid-nvarc-fill-explicit-holes-only"
        if not hole_ids:
            STATE["status"] = "no_explicit_nvarc_holes"
            return
        if remaining() < 4200:
            STATE["status"] = "insufficient_residual_time_before_server_start"
            STATE["remaining_seconds_at_skip"] = remaining()
            return

        write_json("COMPETITION_INPUT.json", STATE["competition"])
        enforce_four_l4()
        bundle = unpack_embedded_bundle()
        prepare_runtime()
        proot_cpu_probe(bundle)
        model_root, site, runtime = prepare_assets()
        phase_deadline = STARTED + MAX_SECONDS - ARCHIVE_RESERVE
        start_server(model_root, site, runtime, phase_deadline)
        if remaining() < 4200:
            STATE["status"] = "insufficient_residual_time_after_server_ready"
            STATE["remaining_seconds_at_skip"] = remaining()
            return
        model_admission_request()
        budget = max(1, int(phase_deadline - now()))
        phase, phase_dir = run_runner(
            "competition", ordered_path, primary_path, hole_ids, 16, budget, challenges
        )
        STATE["phases"]["competition"]["prediction_bank"] = {
            "submission": str(phase_dir / "submission.json"),
            "records": str(phase_dir / "records.json"),
            "raw_runner_log": str(phase_dir / "runner.log"),
        }
        if not _restore_primary_if_needed(primary, challenges, slot_payload):
            raise RuntimeError("OpenCode output violated retained NVARC slots; primary restored")
        STATE["status"] = (
            "competition_predictions_banked" if phase.get("returncode") == 0
            else "competition_phase_incomplete"
        )
    except BaseException as exc:
        if primary is not None and challenges is not None:
            _atomic_submission(primary, challenges)
        STATE["status"] = "budget_censored" if STATE.get("watchdog_fired") else "error"
        STATE["error"] = f"{type(exc).__name__}: {exc}"
        write_json("ERROR.json", STATE)
    finally:
        archive_and_finish()
        if primary is not None and challenges is not None and slot_payload is not None:
            _restore_primary_if_needed(primary, challenges, slot_payload)
            write_json("FINAL_RECEIPT.json", STATE)
        print(json.dumps(STATE, indent=2, sort_keys=True))
        print("ARC_NVARC93K_NVFP4_OPENCODE_RESIDUAL_COMPLETE=true")
'''


def build() -> dict:
    if sha256(PRIMARY_NOTEBOOK) != PRIMARY_SHA256:
        raise RuntimeError("audited NVARC notebook hash changed")
    if sha256(FILLER_NOTEBOOK) != FILLER_SHA256:
        raise RuntimeError("deployment-tested OpenCode notebook hash changed")
    primary = json.loads(PRIMARY_NOTEBOOK.read_text())
    filler = json.loads(FILLER_NOTEBOOK.read_text())
    source = text(filler["cells"][1])
    old_clock = (
        'STARTED = time.time()\n'
        'HIDDEN_RERUN = os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower() in {"1", "true", "yes", "on"}\n'
    )
    new_clock = (
        'HIDDEN_RERUN = os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower() in {"1", "true", "yes", "on"}\n'
        'if HIDDEN_RERUN:\n'
        '    _shared_clock_path = Path("/kaggle/working/nvarc_opencode_clock.json")\n'
        '    if not _shared_clock_path.is_file():\n'
        '        raise RuntimeError("NVARC shared competition clock is missing")\n'
        '    _shared_clock = json.loads(_shared_clock_path.read_text())\n'
        '    STARTED = float(_shared_clock["start"])\n'
        'else:\n'
        '    STARTED = time.time()\n'
    )
    if source.count(old_clock) != 1:
        raise RuntimeError("unexpected OpenCode clock source")
    source = source.replace(old_clock, new_clock)
    start = source.rfind("\ndef main():")
    end = source.rfind("\nmain()")
    if start < 0 or end <= start:
        raise RuntimeError("unexpected OpenCode main layout")
    source = source[: start + 1] + RESIDUAL_MAIN.strip() + "\n\nmain()\n"

    # Keep every audited NVARC cell through its strict handoff validation and
    # replace only the obsolete GGUF residual cell.
    result = json.loads(json.dumps(primary))
    result["cells"] = result["cells"][:-1]
    result["cells"][11] = attachment_path_compatible_cell(result["cells"][11])
    result["cells"][14] = minimal_handoff_module_cell(result["cells"][14])
    result["cells"].append({
        "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
        "source": lines(source),
    })
    result.setdefault("metadata", {})["arc2026_ensemble"] = {
        "policy": "NVARC93K primary plus Qwen3.8-27B NVFP4 OpenCode explicit-hole filler",
        "primary_source_sha256": PRIMARY_SHA256,
        "filler_source_sha256": FILLER_SHA256,
        "filler_deployment_evidence": "Kaggle submission 56135363 public score 9.58",
        "clock": "single 43200-second startup-through-cleanup clock from first executable cell",
        "merge": "preserve every retained NVARC slot; fill explicit holes only",
    }
    return result


def main() -> int:
    notebook = build()
    OUTPUT_NOTEBOOK.write_text(json.dumps(notebook, indent=1) + "\n")
    print(OUTPUT_NOTEBOOK)
    print(sha256(OUTPUT_NOTEBOOK))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
