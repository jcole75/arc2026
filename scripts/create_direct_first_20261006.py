#!/usr/bin/env python3
"""Build the "27B answers first" variant of the 2026-10-05 submission notebook.

Holdout30 (NVARC-93k t16 top-2 + two uncapped xhigh 27B attempts, mean over attempt pairs): NVARC first with the
27B filling holes / replacing attempt 2 solves 18.8/50; the 27B's distinct answers first, then NVARC, solves 23.1
(oracle 25.4). See docs/experiments/score_limiters_20261004.md (2026-10-05 10:20).

Policy `direct_slot_policy = "direct_first"`: for every target query with at least one parsed 27B answer, the two
slots become the first two distinct grids of [27B attempt 1, 27B attempt 2, NVARC attempt 1, NVARC attempt 2].
Queries the 27B did not answer keep NVARC's slots unchanged. Integrity checks become provenance checks: every
published grid must be one of NVARC's or the 27B's answers for that query.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "notebooks/arc2026-nvarc-orig4b-t4v8-direct-v030-20261005.ipynb"
OUTPUT = ROOT / "notebooks/arc2026-nvarc-orig4b-direct-first-v030-20261006.ipynb"


def src(cell):
    return "".join(cell["source"])


def put(cell, text):
    cell["source"] = text.splitlines(keepends=True)


def once(text, old, new):
    if text.count(old) != 1:
        raise SystemExit(f"expected exactly one match for: {old[:80]!r} (found {text.count(old)})")
    return text.replace(old, new)


def cell_with(nb, needle):
    hits = [c for c in nb["cells"] if needle in src(c)]
    if len(hits) != 1:
        raise SystemExit(f"expected one cell containing {needle!r}, found {len(hits)}")
    return hits[0]


MERGE_OLD = '''        row = merged[task_id][index]
        for attempt in target["empty_slots"]:'''
MERGE_NEW = '''        row = merged[task_id][index]
        if SETTINGS.get("direct_slot_policy") == "direct_first":
            # 27B answers first, then NVARC's: holdout30 23.1/50 vs 18.8 for NVARC-first (2026-10-05).
            nvarc = [g for g in (row["attempt_1"], row["attempt_2"]) if _valid_grid(g) and g != [[0]]]
            order = []
            for grid in answers + nvarc:
                if grid not in order:
                    order.append(grid)
            for attempt, grid in zip(("attempt_1", "attempt_2"), order[:2]):
                if row[attempt] != grid:
                    if row[attempt] == [[0]]:
                        filled += 1
                    else:
                        replaced += 1
                    row[attempt] = grid
            continue
        for attempt in target["empty_slots"]:'''

GUARD_OLD = '''    challenge_data = _load_challenges(_competition_file(HIDDEN_RERUN))
    validate_slot_report(slots, challenge_data, baseline_submission=primary)'''
GUARD_NEW = '''    challenge_data = _load_challenges(_competition_file(HIDDEN_RERUN))
    validate_slot_report(slots, challenge_data, baseline_submission=primary)
    if SETTINGS["fallback_stage"] == "direct" and SETTINGS.get("direct_slot_policy") == "direct_first":
        # Provenance instead of retention: every published grid is NVARC's or the 27B's answer for that query.
        direct_path = WORK / "direct" / "submission.json"
        direct = json.loads(direct_path.read_text()) if direct_path.is_file() else {}
        retained = 0
        for task_id, rows in primary.items():
            for index, base in enumerate(rows):
                allowed = [base["attempt_1"], base["attempt_2"], [[0]]] + _direct_answers(direct.get(task_id), index)
                for attempt in ("attempt_1", "attempt_2"):
                    grid = candidate[task_id][index][attempt]
                    if grid not in allowed:
                        raise RuntimeError("published grid is neither an NVARC nor a direct answer")
                    retained += grid == base[attempt]
        return retained'''

CHECK_OLD = """            'real_nvarc_answers_preserved': bool(preserved) and all(preserved),
            'direct_filled_or_replaced_a_slot': bool(filled) or bool(replaced),"""
CHECK_NEW = """            'real_nvarc_answers_preserved': (bool(preserved) and all(preserved)) if not direct_first
                                            else provenance_ok,
            'direct_filled_or_replaced_a_slot': bool(filled) or bool(replaced) or (direct_first and moved),"""
CHECK_PRE_OLD = """    if direct_mode:
        replaced = [f'{task_id}_{index}:{attempt}' for task_id, rows in slots.items()"""
CHECK_PRE_NEW = """    direct_first = direct_mode and globals().get('SETTINGS', {}).get('direct_slot_policy') == 'direct_first'
    provenance_ok, moved = True, False
    if direct_first:
        direct_sub_path = run_directory / 'direct/submission.json'
        direct_sub = read(direct_sub_path) if direct_sub_path.is_file() else {}
        for task_id, rows in primary.items():
            for index, base in enumerate(rows):
                drows = direct_sub.get(task_id) or []
                drow = drows[index] if index < len(drows) else {}
                allowed = [base['attempt_1'], base['attempt_2'], [[0]], drow.get('attempt_1'), drow.get('attempt_2')]
                for attempt in ('attempt_1', 'attempt_2'):
                    provenance_ok &= submission[task_id][index][attempt] in allowed
                    moved |= submission[task_id][index][attempt] != base[attempt]
    if direct_mode:
        replaced = [f'{task_id}_{index}:{attempt}' for task_id, rows in slots.items()"""


def build(output: Path) -> dict:
    nb = json.loads(BASE.read_text())
    settings = cell_with(nb, "SETTINGS = {'model_dataset'")
    text = src(settings)
    text = once(text, "'run_id': 'nvarc_opencode_l4_readable_20260922_orig4b_direct_kgmon'",
                "'run_id': 'nvarc_opencode_l4_readable_20260922_orig4b_direct_first'")
    text = once(text, "'direct_min_useful_tokens': 49152}", "'direct_min_useful_tokens': 49152, 'direct_slot_policy': 'direct_first'}")
    put(settings, text)
    run = cell_with(nb, "def _merge_direct(primary, direct, targets, challenges):")
    text = src(run)
    text = once(text, MERGE_OLD, MERGE_NEW)
    text = once(text, GUARD_OLD, GUARD_NEW)
    text = once(text, '"policy": "fill-plan-empty-slots-and-replace-admitted-attempt-2-from-direct-answers"',
                '"policy": ("direct-answers-first-then-nvarc" if SETTINGS.get("direct_slot_policy") == "direct_first" '
                'else "fill-plan-empty-slots-and-replace-admitted-attempt-2-from-direct-answers")')
    put(run, text)
    acc = cell_with(nb, "def finish_inline_acceptance(")
    text = src(acc)
    text = once(text, CHECK_PRE_OLD, CHECK_PRE_NEW)
    text = once(text, CHECK_OLD, CHECK_NEW)
    put(acc, text)
    output.write_text(json.dumps(nb, indent=1) + "\n")
    for cell in (settings, run, acc):
        compile(src(cell).replace("%%", "#%%"), "cell", "exec")
    return {"output": str(output), "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=OUTPUT)
    print(json.dumps(build(ap.parse_args().output)))


if __name__ == "__main__":
    main()
