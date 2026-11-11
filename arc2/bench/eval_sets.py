"""Tiered eval sets for ARC-AGI-2 local iteration.

Each tier is a list of task IDs from the public eval set. Tier-0 is for
"does it crash?" sanity. Tier-1 is the daily triage benchmark. Tier-2
is the full public eval (the number we report). Tier-3 adds ConceptARC
for the pre-Kaggle gate.

Stratified sampling philosophy: tier-1 should be PREDICTIVE of tier-2.
We pick 30 tasks that span the difficulty distribution so a candidate's
tier-1 accuracy is roughly proportional to its tier-2 accuracy. Selection
strategy: sort the 120 public eval tasks by difficulty (proxy = whether
the existing 32.48 % baseline got them right), pick every 4th task to
get a stratified sample of 30.

Statistical power notes (paired comparison vs current champion):
  - tier-0: 4 tasks × ~1.3 inputs ≈ 5 inputs → ±50pp CI. Sanity only.
  - tier-1: 30 tasks ≈ 40 inputs → ±10pp absolute, ~±2-3pp paired.
  - tier-2: 120 tasks ≈ 157 inputs → ±7pp absolute, **±2pp paired**.
  - tier-3: tier-2 + 160 ConceptARC ≈ 360 inputs → ±5pp absolute,
    ~±1.5pp paired.

Decision rules:
  - T0 fail (crash, 0/4) → reject candidate
  - T1 directional positive (≥+1pp paired vs champion) → promote to T2
  - T2 ≥ +1pp CI-clear paired → promote to T3
  - T3 ≥ champion → submit-eligible
"""
from __future__ import annotations

import json
from pathlib import Path

ARC2_ROOT = Path(__file__).resolve().parent.parent
EVAL_PATH = ARC2_ROOT / "data" / "_kaggle_input" / "arc-prize-2025" / "arc-agi_evaluation_challenges.json"


def all_tasks() -> list[str]:
    return sorted(json.loads(EVAL_PATH.read_text()).keys())


# ─── Tier 0 — NVARC's own dev tasks (smoke) ──────────────────────────────────
TIER0 = ["0934a4d8", "36a08778", "981571dc", "aa4ec2a5"]


# ─── Tier 1 — 30 stratified tasks from the 120 public eval ──────────────────
# Picked every 4th task in sort order. Rebuild this list once we have
# difficulty signal from a few candidates (see _stratify_by_difficulty below).
def _every_nth(seq: list, n: int) -> list:
    return [x for i, x in enumerate(seq) if i % n == 0]


TIER1 = _every_nth(all_tasks(), 4)  # 30 tasks


# ─── Tier 2 — full 120 public eval ──────────────────────────────────────────
TIER2 = all_tasks()  # 120 tasks


# ─── Tier 1A / Tier 1B — split-half consistency check ──────────────────────
# Same 120 public eval split deterministically into two random 60-task halves.
# A candidate that wins on T1A but not on T1B is overfit to the T1A subset
# (or got lucky from stochastic TTT). Real wins survive split-half.
def _split_halves() -> tuple[list[str], list[str]]:
    import random as _r
    keys = list(TIER2)
    rng = _r.Random(2026)  # fixed seed → deterministic split
    rng.shuffle(keys)
    half = len(keys) // 2
    return sorted(keys[:half]), sorted(keys[half:])


TIER1A, TIER1B = _split_halves()


# ─── Tier 3 — pre-Kaggle gate ───────────────────────────────────────────────
# ⚠️ ConceptARC is in our SFT training pool (build_pool.py:_load_concept_arc)
# so it's CONTAMINATED for evaluation. T3 used to include it; now T3 is just
# T2 + future held-out sources. Plug in NEW data here that's hold-out from
# our SFT pool (e.g. private-eval extracts, custom hand-authored test set).
TIER3 = list(TIER2)  # extensible: add held-out sources here


# ─── T1-HARD — currently-wrong tasks where improvement actually lives ──────
# Computed from the champion's outputs at arc2/data/_kaggle_inference_outputs/.
# A task is "currently wrong" if AT LEAST ONE of its test inputs was missed
# by the champion (using score_kgmon voting). These are the puzzles where
# a candidate has room to improve. Right-on-baseline puzzles can only stay
# right or regress — uninformative for measuring gain.
#
# T1_HARD design:
#   - 25 currently-wrong tasks (gain probes)
#   - 5 currently-right tasks (regression sentinels)
# Total = 30 tasks (~same wall as T1), but ~5× higher signal-to-noise on +pp gains.

CHAMPION_OUT = ARC2_ROOT / "data" / "_kaggle_inference_outputs"
SOL_PATH = ARC2_ROOT / "data" / "_kaggle_input" / "arc-prize-2025" / "arc-agi_evaluation_solutions.json"


def _classify_tasks_by_difficulty() -> tuple[list[str], list[str]]:
    """Return (wrong_tasks, right_tasks) based on champion's per-task accuracy.

    A task is 'wrong' if at least one of its test inputs is missed by the
    champion's submission (under score_kgmon voting). Otherwise 'right'.
    """
    if not CHAMPION_OUT.exists() or not SOL_PATH.exists():
        return [], []

    import sys
    sys.path.insert(0, str(ARC2_ROOT / "runner"))
    try:
        from arc_loader import ArcDataset
        from arc_decoder import ArcDecoder, score_kgmon
    except ImportError:
        return [], []

    dataset = ArcDataset.from_file(str(EVAL_PATH)).load_replies(str(SOL_PATH))
    split = dataset.split_multi_replies()
    dec = ArcDecoder(split, n_guesses=2)
    dec.load_decoded_results(str(CHAMPION_OUT))
    res = dec.run_selection_algo(selection_algorithm=score_kgmon)
    sub = dataset.get_submission(res)

    wrong, right = [], []
    for t in sorted(dataset.replies.keys()):
        if t not in sub:
            wrong.append(t)
            continue
        all_correct = True
        for i, true_g in enumerate(dataset.replies[t]):
            if not any(sub[t][i][k] == true_g for k in ("attempt_1", "attempt_2")):
                all_correct = False
                break
        (right if all_correct else wrong).append(t)

    return wrong, right


def _t1_hard() -> list[str]:
    """25 currently-wrong tasks + 5 currently-right sentinels."""
    wrong, right = _classify_tasks_by_difficulty()
    if not wrong:
        # Champion outputs not available — fall back to TIER1
        return TIER1
    # Stratified pick: every n-th from each list
    wrong_pick = [t for i, t in enumerate(wrong) if i % max(1, len(wrong) // 25) == 0][:25]
    right_pick = [t for i, t in enumerate(right) if i % max(1, len(right) // 5) == 0][:5]
    return sorted(set(wrong_pick + right_pick))


# Lazy: don't compute on import (slow). Computed on first get_tier("T1H").
_TIER1_HARD_CACHE: list[str] | None = None


def get_tier(name: str) -> list[str]:
    global _TIER1_HARD_CACHE
    if name in ("T1H", "T1_HARD", "1H"):
        if _TIER1_HARD_CACHE is None:
            _TIER1_HARD_CACHE = _t1_hard()
        return _TIER1_HARD_CACHE
    return {
        "T0": TIER0, "T1": TIER1, "T2": TIER2, "T3": TIER3,
        "0": TIER0, "1": TIER1, "2": TIER2, "3": TIER3,
    }[name]


if __name__ == "__main__":
    for n in ("T0", "T1", "T1H", "T2", "T3"):
        ts = get_tier(n)
        print(f"{n}: {len(ts)} tasks")
    print()
    wrong, right = _classify_tasks_by_difficulty()
    print(f"champion difficulty split: {len(wrong)} wrong / {len(right)} right "
          f"(of {len(wrong) + len(right)})")
    if wrong:
        print(f"  T1_HARD picks: {get_tier('T1H')}")
