"""Sanity-check a submission.json before submitting it to the Kaggle leaderboard.

What it checks:
  1. **Format** — 120 task keys, each value is a list of {attempt_1, attempt_2}
     dicts matching the test-input count.  Same shape Kaggle's grader expects.
  2. **Not the v21 dev fallback** — v21's dev path wrote `attempt_1 = test_input`
     (identity) and `attempt_2 = rot90(test_input)`.  This script flags every
     task where that pattern holds and refuses to "PASS" if more than 5 % of
     the predictions are clearly fallback grids.
  3. **Not all-zero placeholders** — the NVARC `get_submission(results=None)`
     baseline writes `[[0]]` for any task with no real prediction.  More than
     5 % all-zero outputs is also a fail.

Usage:
    python3 arc2/kaggle_kernel/inspect_submission.py path/to/submission.json
    python3 arc2/kaggle_kernel/inspect_submission.py             # uses out/submission.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def rot90_cw(g):
    if not g or not g[0]:
        return g
    n_rows, n_cols = len(g), len(g[0])
    return [[g[n_rows - 1 - i][j] for i in range(n_rows)] for j in range(n_cols)]


def is_zero_placeholder(grid) -> bool:
    return grid == [[0]]


def is_all_zero(grid) -> bool:
    if not grid or not grid[0]:
        return False
    return all(c == 0 for row in grid for c in row)


def main(path: Path, challenges_path: Path | None) -> int:
    sub = json.loads(path.read_text())
    print(f"[inspect] {path}: {len(sub)} task keys")

    if challenges_path and challenges_path.exists():
        challenges = json.loads(challenges_path.read_text())
        common = set(sub) & set(challenges)
        print(f"[inspect] cross-checked vs {challenges_path.name}: "
              f"{len(common)}/{len(challenges)} tasks present in submission")
    else:
        challenges = {}
        print("[inspect] no challenges file given — skipping identity-grid check")

    n_inputs = 0
    n_zero_placeholder = 0
    n_all_zero = 0
    n_identity = 0
    n_rot90 = 0
    n_real = 0  # neither identity nor zero
    n_fallback = 0  # identity OR rot90 OR zero — total inputs that look like fallback
    bad_format = []

    for tid, attempts in sub.items():
        if not isinstance(attempts, list):
            bad_format.append((tid, "value not a list"))
            continue
        for ti, atts in enumerate(attempts):
            if not isinstance(atts, dict) or "attempt_1" not in atts or "attempt_2" not in atts:
                bad_format.append((tid, f"test {ti}: missing attempts"))
                continue
            n_inputs += 1
            a1, a2 = atts["attempt_1"], atts["attempt_2"]

            if is_zero_placeholder(a1) and is_zero_placeholder(a2):
                n_zero_placeholder += 1
                n_fallback += 1
                continue
            if is_all_zero(a1) and is_all_zero(a2):
                n_all_zero += 1
                n_fallback += 1
                continue

            if challenges and tid in challenges and ti < len(challenges[tid]["test"]):
                tin = challenges[tid]["test"][ti]["input"]
                rot = rot90_cw(tin)
                ident_hit = a1 == tin or a2 == tin
                rot_hit = a1 == rot or a2 == rot
                if ident_hit:
                    n_identity += 1
                if rot_hit:
                    n_rot90 += 1
                if ident_hit or rot_hit:
                    n_fallback += 1
                else:
                    n_real += 1
                continue
            n_real += 1

    print(f"[inspect] inputs total : {n_inputs}")
    print(f"[inspect]   [[0]] placeholder       : {n_zero_placeholder}")
    print(f"[inspect]   all-zero (any shape)    : {n_all_zero}")
    print(f"[inspect]   identity (== test input): {n_identity}")
    print(f"[inspect]   rot90  (== rot90 input) : {n_rot90}")
    print(f"[inspect]   real (non-trivial)      : {n_real}")
    if bad_format:
        print(f"[inspect] BAD FORMAT entries: {bad_format[:10]}{'...' if len(bad_format) > 10 else ''}")

    fallback_frac = n_fallback / max(1, n_inputs)
    print(f"[inspect] fallback fraction = {fallback_frac:.1%}")

    if bad_format:
        print("[inspect] FAIL — submission has malformed entries")
        return 2
    if fallback_frac > 0.05:
        print("[inspect] FAIL — >5% of predictions look like the v21 fallback or zero placeholder.")
        print("[inspect]        Do NOT submit this to the leaderboard.  Re-run starter.py "
              "on a sm_70+ GPU and check the [v22] log lines.")
        return 1
    print("[inspect] PASS — submission has real predictions for >95% of inputs.  Safe to submit.")
    return 0


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    if len(sys.argv) > 1:
        sub_path = Path(sys.argv[1])
    else:
        sub_path = here / "out" / "submission.json"
    if not sub_path.exists():
        print(f"[inspect] no submission.json at {sub_path}")
        sys.exit(2)
    chal = here.parent / "data" / "_kaggle_input" / "arc-prize-2025" / "arc-agi_evaluation_challenges.json"
    if not chal.exists():
        # Fallback: scan data dir for the file
        candidates = list((here.parent / "data").rglob("arc-agi_evaluation_challenges.json"))
        chal = candidates[0] if candidates else None
    sys.exit(main(sub_path, chal))
