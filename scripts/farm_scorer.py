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
- Comparison unit: the block. Statistic: the mean of d over the arm's complete blocks (one-sided: higher is better).
- Repeated looks: verdicts are taken only at fixed looks, every LOOK_EVERY complete blocks (20, 40, 60, ...), using
  the blocks up to the latest look. Between looks the verdict stays "running".
- Verdict at a look: retire at >= RETIRE_BLOCKS blocks below the RETIRE_PCT percentile; candidate at >=
  CANDIDATE_BLOCKS blocks at or above CANDIDATE_PCT. A candidate is only a screening result: promotion needs the
  paired confirmation run on the 172 eval outputs. family_wise_bar (1 - 0.05 / ideas) is reported for reference.
- Multiple ideas and repeated looks (simulated 10-27, 6 looks to 120 blocks, 200-300 runs each, heterogeneous task
  difficulty): a no-effect idea ends as candidate 14%, retired 26%; a +10-point idea candidate 68%, retired 4%; a
  -10-point idea retired 85%. Screening stays lenient on purpose: the paired confirmation run on the untouched 172
  outputs is the multiplicity control, and every candidate must pass it.
- Ties: blocks with no difference count as d = 0; a farm of all ties reads the 50th percentile.
- Do-nothing calibration: the do-nothing arm is scored like any idea. At every look its percentile must stay inside
  [NOOP_LOW, NOOP_HIGH]; outside that, calibration_warning is set and the farm should pause for review. With the
  1-99 band a no-effect control pauses the farm falsely about 6% of the time over 6 looks (5-95 gave 23%).
- Infrastructure failures are kept, not hidden: status infra_retry marks a failed job that will be retried (its rows
  are not scored), infra_failed marks retries exhausted. Each such row names the arm whose job failed. The report
  gives each arm's failed jobs and rate next to the baseline's; an arm with INFRA_MIN_FAILS or more failures at more
  than INFRA_RATIO times the baseline rate is flagged infra_suspect (it may be crashing the server).

Usage: farm_scorer.py results.jsonl [more.jsonl ...] [--baseline baseline] [--noop noop] [--json out.json]
"""
import argparse
import collections
import json
import random
import sys

RETIRE_BLOCKS, RETIRE_PCT = 20, 0.15
CANDIDATE_BLOCKS, CANDIDATE_PCT = 40, 0.95
LOOK_EVERY = 20
NOOP_LOW, NOOP_HIGH = 0.01, 0.99
INFRA_MIN_FAILS, INFRA_RATIO = 3, 2.0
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


def infra_by_arm(rows):
    """arm -> (failed jobs, all jobs), counting each (block, arm, retry) job once."""
    jobs, failed = collections.defaultdict(set), collections.defaultdict(set)
    for r in rows:
        j = (r["block_id"], r.get("retry_index", 0))
        jobs[r["arm"]].add(j)
        if r.get("status") in ("infra_failed", "infra_retry"):
            failed[r["arm"]].add(j)
    return {a: (len(failed[a]), len(jobs[a])) for a in jobs}


def block_scores(rows):
    """block_id -> arm -> (correct outputs, scored outputs, expected outputs); infra-failed blocks removed."""
    failed = {r["block_id"] for r in rows if r.get("status") == "infra_failed"}
    per = collections.defaultdict(lambda: collections.defaultdict(dict))
    expected = {}
    for r in rows:
        b = r["block_id"]
        if b in failed or r.get("status") == "infra_retry":  # a retried job's own rows are superseded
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
        look = (len(diffs) // LOOK_EVERY) * LOOK_EVERY
        pct = percentile(diffs[:look], rng, permutations) if look else None
        report["arms"][arm] = {
            "look_blocks": look,
            "blocks": len(diffs), "skipped_incomplete": skipped,
            "mean_diff": round(sum(diffs) / len(diffs), 4) if diffs else None,
            "wins": wins, "ties": ties, "losses": losses,
            "percentile": None if pct is None else round(pct, 4),
            "verdict": verdict(look, pct),
            "control": arm == noop,
        }
    ideas = [a for a in arms if a != noop]
    report["family_wise_bar"] = round(1 - 0.05 / max(1, len(ideas)), 4)
    ctl = report["arms"].get(noop)
    report["calibration_warning"] = bool(ctl and ctl["percentile"] is not None
                                         and not NOOP_LOW <= ctl["percentile"] <= NOOP_HIGH)
    infra = infra_by_arm(rows)
    fb, nb = infra.get(baseline, (0, 0))
    base_rate = fb / nb if nb else 0.0
    for arm, (f, n) in infra.items():
        rate = f / n if n else 0.0
        entry = report["arms"].setdefault(arm, {}) if arm != baseline else report.setdefault("baseline", {})
        entry["infra_failed_jobs"], entry["jobs"] = f, n
        entry["infra_suspect"] = bool(arm != baseline and f >= INFRA_MIN_FAILS and rate > INFRA_RATIO * max(base_rate, 1e-9))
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
    for arm, r in sorted(rep["arms"].items(), key=lambda kv: -(kv[1].get("percentile") or 0)):
        if "blocks" not in r:
            continue
        tag = " (do-nothing control)" if r["control"] else ""
        tag += " INFRA-SUSPECT" if r.get("infra_suspect") else ""
        print(f"{arm:24s} blocks {r['blocks']:4d}  diff {r['mean_diff']}  W/T/L {r['wins']}/{r['ties']}/{r['losses']}"
              f"  pct {r['percentile']}  {r['verdict']}{tag}")
    if rep["calibration_warning"]:
        print("WARNING: the do-nothing arm left its calibration band; pause the farm and review", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
