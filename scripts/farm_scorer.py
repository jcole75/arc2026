#!/usr/bin/env python3
"""Idea-farm scorer (contract: docs/plans/idea_farm_contract_20261027.md).

Reads result rows (one JSON object per output) and scores every idea arm against the baseline arm, paired by block.
A block is one task and seed, run once by every arm active in it, in random order.

Rules (fixed before any run):
- A row with status "infra_failed" means the worker or server failed and retries ran out: the whole block is dropped
  for every arm. Any other status (ok, timeout, no_answer, error) is scored, and only correct=true counts as correct.
- A block counts for an idea only when both the idea and the baseline have every output of the task scored. A block
  that is still running or incomplete is skipped.
- Per block, d = (idea correct outputs - baseline correct outputs) / outputs in the task.
- Null: paired sign-flip permutation of the d values. Under "no effect" the arm labels inside a block are
  exchangeable, so each d is equally likely to have either sign. The percentile is the share of flipped means that
  are <= the observed mean, with ties counted half.
- Verdict: retire after RETIRE_BLOCKS blocks below the RETIRE_PCT percentile; candidate after CANDIDATE_BLOCKS
  blocks at or above CANDIDATE_PCT; otherwise running. The do-nothing arm is scored like any idea; it should
  look like an ordinary draw, and a do-nothing candidate means the setup is biased.

Usage: farm_scorer.py results.jsonl [more.jsonl ...] [--baseline baseline] [--noop noop] [--json out.json]
"""
import argparse
import collections
import json
import random
import sys

RETIRE_BLOCKS, RETIRE_PCT = 20, 0.25
CANDIDATE_BLOCKS, CANDIDATE_PCT = 40, 0.90
PERMUTATIONS = 20000


def load_rows(paths):
    rows = []
    for p in paths:
        with open(p) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def block_scores(rows):
    """block_id -> arm -> (correct outputs, scored outputs, expected outputs); infra-failed blocks removed."""
    failed = {r["block_id"] for r in rows if r.get("status") == "infra_failed"}
    per = collections.defaultdict(lambda: collections.defaultdict(dict))
    expected = {}
    for r in rows:
        b = r["block_id"]
        if b in failed:
            continue
        # the latest retry of an output wins
        key = r["test_index"]
        prev = per[b][r["arm"]].get(key)
        if prev is None or r.get("retry_index", 0) >= prev.get("retry_index", 0):
            per[b][r["arm"]][key] = r
        if r.get("n_outputs") is not None:
            expected[b] = int(r["n_outputs"])
    out = {}
    for b, arms in per.items():
        n = expected.get(b) or max(len(v) for v in arms.values())
        out[b] = {a: (sum(bool(x.get("correct")) for x in v.values()), len(v), n) for a, v in arms.items()}
    return out, failed


def percentile(diffs, rng, permutations=PERMUTATIONS):
    if not diffs:
        return None
    obs = sum(diffs) / len(diffs)
    below = ties = 0
    for _ in range(permutations):
        m = sum(d if rng.random() < 0.5 else -d for d in diffs) / len(diffs)
        if m < obs - 1e-12:
            below += 1
        elif abs(m - obs) <= 1e-12:
            ties += 1
    return (below + 0.5 * ties) / permutations


def verdict(n, pct):
    if pct is None:
        return "running"
    if n >= RETIRE_BLOCKS and pct < RETIRE_PCT:
        return "retire"
    if n >= CANDIDATE_BLOCKS and pct >= CANDIDATE_PCT:
        return "candidate"
    return "running"


def score(rows, baseline="baseline", noop="noop", seed=0, permutations=PERMUTATIONS):
    blocks, failed = block_scores(rows)
    rng = random.Random(seed)
    arms = sorted({a for v in blocks.values() for a in v} - {baseline})
    report = {"blocks_dropped_infra": len(failed), "arms": {}}
    for arm in arms:
        diffs, wins, ties, losses, skipped = [], 0, 0, 0, 0
        for b, v in sorted(blocks.items()):
            if arm not in v:
                continue
            if baseline not in v:
                skipped += 1
                continue
            (ci, si, ni), (cb, sb, nb) = v[arm], v[baseline]
            if si < ni or sb < nb:  # still running or incomplete
                skipped += 1
                continue
            d = (ci - cb) / ni
            diffs.append(d)
            wins += d > 0
            ties += d == 0
            losses += d < 0
        pct = percentile(diffs, rng, permutations)
        report["arms"][arm] = {
            "blocks": len(diffs), "skipped_incomplete": skipped,
            "mean_diff": round(sum(diffs) / len(diffs), 4) if diffs else None,
            "wins": wins, "ties": ties, "losses": losses,
            "percentile": None if pct is None else round(pct, 4),
            "verdict": verdict(len(diffs), pct),
            "control": arm == noop,
        }
    ideas = [a for a in arms if a != noop]
    report["family_wise_bar"] = round(1 - 0.05 / max(1, len(ideas)), 4)
    ctl = report["arms"].get(noop)
    report["calibration_warning"] = bool(ctl and ctl["verdict"] == "candidate")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="+")
    ap.add_argument("--baseline", default="baseline")
    ap.add_argument("--noop", default="noop")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    rep = score(load_rows(a.results), a.baseline, a.noop, a.seed)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(rep, fh, indent=1)
    print(f"blocks dropped (infra): {rep['blocks_dropped_infra']}  family-wise bar: {rep['family_wise_bar']}")
    for arm, r in sorted(rep["arms"].items(), key=lambda kv: -(kv[1]["percentile"] or 0)):
        tag = " (do-nothing control)" if r["control"] else ""
        print(f"{arm:24s} blocks {r['blocks']:4d}  diff {r['mean_diff']}  W/T/L {r['wins']}/{r['ties']}/{r['losses']}"
              f"  pct {r['percentile']}  {r['verdict']}{tag}")
    if rep["calibration_warning"]:
        print("WARNING: the do-nothing arm reads as a candidate; the setup is biased", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
