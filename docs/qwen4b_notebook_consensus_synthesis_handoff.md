# Qwen-4B-Only Consensus Synthesis Handoff

This describes how to adapt the consensus synthesis idea for a Qwen 4B-only
implementation of the original ARC notebook. The goal is to improve the final
two submitted attempts using only the candidate pool already produced by the
model, without using labels or task solutions.

The important distinction: this is not only reranking. It can synthesize a new
grid by taking a weighted per-pixel majority across same-shaped candidate grids.
That means it can sometimes create an exact answer that was not present in the
raw candidate pool.

## High-Level Behavior

For each task:

1. Collect all decoded candidate grids from the Qwen 4B run.
2. Drop invalid or undecodable outputs.
3. Dedupe identical grids while preserving vote counts and metadata.
4. Rank the unique candidates using notebook score, kgmon score, likelihood,
   vote count, or first-seen order.
5. Preserve the best original Qwen candidate as `attempt_1`.
6. Build one or more consensus grids by grouping candidates with the same output
   shape and taking a weighted pixel majority.
7. Insert the best consensus grid before fallback candidates, usually as
   `attempt_2`.
8. Dedupe again and emit the first two grids.

This should be implemented as a postprocessor after inference/decoding. It does
not require rerunning TTT or generation.

## Candidate Input Schema

Use whatever the notebook already stores, but normalize each decoded candidate
into a dict like this:

```python
{
    "grid": [[0, 1], [1, 0]],      # decoded output grid
    "score": 12.34,                # higher is better, if available
    "rank": 0,                     # lower is better, if available
    "aug_id": "rot90_color3",      # optional
    "sample_id": 17,               # optional
    "symbolic_rejected": False,    # optional, only for hard-safe filters
    "metadata": {...},             # optional raw notebook metadata
}
```

Useful score sources, in priority order:

1. Existing final notebook candidate score, if higher means better.
2. Qwen/kgmon selection score, if available.
3. Negative mean loss or logprob-derived score, if available.
4. Vote count after dedupe.
5. First-seen order as the final tie-breaker.

If the notebook uses lower-is-better scores, convert them once during
normalization:

```python
candidate["score"] = -loss
```

## Component 1: Validate and Dedupe Candidates

Validation should be conservative:

```python
def is_valid_grid(grid):
    if not isinstance(grid, list) or not grid:
        return False
    if not all(isinstance(row, list) and row for row in grid):
        return False
    width = len(grid[0])
    if any(len(row) != width for row in grid):
        return False
    for row in grid:
        for cell in row:
            if not isinstance(cell, int):
                return False
            if cell < 0 or cell > 9:
                return False
    return True
```

Dedupe by exact grid content. For every unique grid, keep:

```python
{
    "grid": grid,
    "first_seen": first_seen_index,
    "votes": number_of_raw_candidates_with_this_exact_grid,
    "scores": [score1, score2, ...],
    "best_score": max(scores) if scores else None,
    "samples": [raw_metadata1, raw_metadata2, ...],
    "symbolic_rejected": any(raw.symbolic_rejected),
}
```

Candidate key:

```python
def grid_key(grid):
    return tuple(tuple(int(x) for x in row) for row in grid)
```

Do not merge grids that are equivalent under rotations/color permutations at
this stage. Only exact decoded output equality should count as the same
candidate.

## Component 2: Qwen-Only Ranking

The mixed implementation had separate Qwen and CodeT5 source branches. For a
Qwen-only notebook, remove that complexity. There is one source pool:

```python
qwen_pool = [candidate for candidate in unique_candidates
             if not candidate.get("symbolic_rejected", False)]
```

Only exclude `symbolic_rejected` candidates if the rejection comes from hard-safe
zero-violation constraints. If symbolic filters are experimental or soft, keep
the candidates and apply a penalty instead of exclusion.

Rank candidates:

```python
def candidate_score(c):
    if c["best_score"] is not None:
        return c["best_score"]
    return float(c["votes"])

ranked = sorted(
    qwen_pool,
    key=lambda c: (-candidate_score(c), c["first_seen"]),
)
```

Assign normalized rank scores:

```python
denom = max(1, len(ranked) - 1)
for i, c in enumerate(ranked):
    c["rank_score"] = 1.0 - i / denom
```

For Qwen-only, the quality score can simply be:

```python
quality = c["rank_score"]
```

or, if the notebook score is well-calibrated:

```python
quality = 0.7 * c["rank_score"] + 0.3 * normalized_score
```

Start with pure rank score. It is robust across tasks because it avoids assuming
that raw scores are calibrated across different prompts and board sizes.

## Component 3: Candidate Weights

The consensus grid is a weighted pixel vote. Implement several weight modes so
they can be ablated:

```python
def candidate_weight(c, mode="rank"):
    if mode == "flat":
        return 1.0
    if mode == "votes":
        return float(max(1, c["votes"], len(c.get("samples", []))))
    if mode == "score":
        return max(0.01, c["rank_score"] + 0.01)
    # default: rank
    return math.exp(3.0 * c["rank_score"])
```

Recommended first-pass Qwen-only default:

```python
weight_mode = "rank"
```

Good ablations:

```python
weight_mode in ["rank", "votes", "flat", "score"]
```

## Component 4: Same-Shape Grouping

Only synthesize a consensus grid from candidates that have exactly the same
output shape. Do not take pixel majorities across different shapes.

```python
def shape(grid):
    return (len(grid), len(grid[0]))

groups = defaultdict(list)
for c in ranked:
    groups[shape(c["grid"])].append(c)
```

For each shape group:

1. Sort by quality/rank.
2. Keep only the top `top_k`.
3. Require `min_group_size`.

Recommended defaults:

```python
top_k = 4
min_group_size = 2
```

Recommended sweep:

```python
top_k in [4, 8, 16]
min_group_size in [2, 3]
```

The mixed implementation used `qwen_top_k=4`, so `4` is the closest faithful
translation. If the Qwen 4B notebook produces many good candidates per task,
`8` may be worth testing.

## Component 5: Pixel-Majority Consensus

For every same-shape group, build a new grid cell by cell:

```python
from collections import Counter

def synthesize_for_group(group, weight_mode):
    h, w = shape(group[0]["grid"])
    out = []
    cell_agreement = 0.0

    for r in range(h):
        row = []
        for col in range(w):
            counts = Counter()
            for c in group:
                color = int(c["grid"][r][col])
                counts[color] += candidate_weight(c, weight_mode)

            total = sum(counts.values()) or 1.0
            color, winning_weight = counts.most_common(1)[0]
            row.append(int(color))
            cell_agreement += float(winning_weight) / float(total)
        out.append(row)

    agreement = cell_agreement / max(1, h * w)
    weight_sum = sum(candidate_weight(c, weight_mode) for c in group)

    return {
        "grid": out,
        "agreement": agreement,
        "group_size": len(group),
        "shape": [h, w],
        "score": float(weight_sum * agreement / max(1, h * w)),
    }
```

Agreement is the average winning color share over all cells. For example:

- `agreement = 1.0` means every selected candidate agrees on every pixel.
- `agreement = 0.75` means the weighted majority is fairly strong on average.
- Low agreement means the synthesized grid is probably unstable.

After generating one consensus grid per shape group, dedupe identical consensus
grids and sort them:

```python
consensus = sorted(
    consensus,
    key=lambda row: (row["score"], row["agreement"], row["group_size"]),
    reverse=True,
)
```

## Component 6: Agreement Gate

In the mixed implementation, Qwen consensus was allowed if it existed. CodeT5
consensus had an agreement gate. For Qwen-only, start with one of these policies:

Policy A, faithful Qwen behavior:

```python
qwen_min_agreement = 0.0
```

Policy B, safer slot-2 behavior:

```python
qwen_min_agreement = 0.70
```

Policy C, conservative:

```python
qwen_min_agreement = 0.80
```

I would test all three on a validation set. If the first attempt is preserved
and consensus only affects `attempt_2`, a lower gate may be acceptable because
the second slot is supposed to add diversity.

## Component 7: Final Attempt Ordering

Preserve the best original Qwen prediction as `attempt_1`:

```python
slot1 = ranked[0]["grid"]
```

Build the final ordered grid list:

```python
eligible_consensus = [
    row for row in consensus
    if row["agreement"] >= qwen_min_agreement
]

ranked_grids = (
    [slot1]
    + [row["grid"] for row in eligible_consensus]
    + [c["grid"] for c in ranked[1:]]
    + [c["grid"] for c in vote_ranked_candidates]
)

ranked_grids = dedupe_grids(ranked_grids)
attempt_1 = ranked_grids[0] if len(ranked_grids) > 0 else [[0]]
attempt_2 = ranked_grids[1] if len(ranked_grids) > 1 else [[0]]
```

The `vote_ranked_candidates` fallback is usually the unique candidates sorted by
`(-votes, first_seen)`. This makes the function robust if scores are missing.

Why preserve `attempt_1`? The observed gains came from improving slot 2 while
avoiding losses. Keeping the best model-ranked candidate in slot 1 prevents
consensus from damaging strong first guesses.

## Complete Qwen-Only Pseudocode

```python
import math
from collections import Counter, defaultdict


def grid_key(grid):
    return tuple(tuple(int(x) for x in row) for row in grid)


def shape(grid):
    return (len(grid), len(grid[0]) if grid else 0)


def dedupe_grids(grids):
    out = []
    seen = set()
    for grid in grids:
        if not is_valid_grid(grid):
            continue
        key = grid_key(grid)
        if key in seen:
            continue
        seen.add(key)
        out.append(grid)
    return out


def build_unique_candidates(raw_predictions):
    grouped = {}
    first_seen = 0

    for pred in raw_predictions:
        grid = pred.get("grid")
        if hasattr(grid, "tolist"):
            grid = grid.tolist()
        if not is_valid_grid(grid):
            continue

        grid = [[int(x) for x in row] for row in grid]
        key = grid_key(grid)

        if key not in grouped:
            first_seen += 1
            grouped[key] = {
                "grid": grid,
                "first_seen": first_seen,
                "votes": 0,
                "scores": [],
                "best_score": None,
                "samples": [],
                "symbolic_rejected": False,
            }

        c = grouped[key]
        c["votes"] += 1

        score = pred.get("score")
        if score is not None and math.isfinite(float(score)):
            score = float(score)
            c["scores"].append(score)
            c["best_score"] = score if c["best_score"] is None else max(c["best_score"], score)

        if pred.get("symbolic_rejected"):
            c["symbolic_rejected"] = True

        c["samples"].append(pred)

    return list(grouped.values())


def candidate_score(c):
    if c["best_score"] is not None:
        return c["best_score"]
    return float(c["votes"])


def assign_rank_scores(candidates):
    ranked = sorted(candidates, key=lambda c: (-candidate_score(c), c["first_seen"]))
    denom = max(1, len(ranked) - 1)
    for i, c in enumerate(ranked):
        c["rank_score"] = 1.0 - i / denom
    return ranked


def candidate_weight(c, mode="rank"):
    if mode == "flat":
        return 1.0
    if mode == "votes":
        return float(max(1, c["votes"], len(c.get("samples", []))))
    if mode == "score":
        return max(0.01, c.get("rank_score", 0.0) + 0.01)
    return math.exp(3.0 * c.get("rank_score", 0.0))


def consensus_candidates(ranked, top_k=4, min_group_size=2, weight_mode="rank"):
    groups = defaultdict(list)
    for c in ranked:
        if is_valid_grid(c["grid"]):
            groups[shape(c["grid"])].append(c)

    out = []
    seen = set()

    for shp, group in groups.items():
        group = sorted(group, key=lambda c: c.get("rank_score", 0.0), reverse=True)[:top_k]
        if len(group) < min_group_size:
            continue

        h, w = shp
        grid = []
        cell_agreement = 0.0

        for r in range(h):
            row = []
            for col in range(w):
                counts = Counter()
                for c in group:
                    counts[int(c["grid"][r][col])] += candidate_weight(c, weight_mode)
                total = sum(counts.values()) or 1.0
                color, win_weight = counts.most_common(1)[0]
                row.append(int(color))
                cell_agreement += float(win_weight) / float(total)
            grid.append(row)

        key = grid_key(grid)
        if key in seen:
            continue
        seen.add(key)

        agreement = cell_agreement / max(1, h * w)
        weight_sum = sum(candidate_weight(c, weight_mode) for c in group)
        out.append({
            "grid": grid,
            "shape": [h, w],
            "group_size": len(group),
            "agreement": float(agreement),
            "score": float(weight_sum * agreement / max(1, h * w)),
        })

    return sorted(out, key=lambda r: (r["score"], r["agreement"], r["group_size"]), reverse=True)


def synthesize_qwen_only_attempts(
    raw_predictions,
    *,
    top_k=4,
    min_group_size=2,
    weight_mode="rank",
    min_agreement=0.0,
    exclude_symbolic_rejected=True,
):
    candidates = build_unique_candidates(raw_predictions)
    if not candidates:
        return [[[0]], [[0]]], {"enabled": False, "reason": "no_candidates"}

    if exclude_symbolic_rejected:
        pool = [c for c in candidates if not c.get("symbolic_rejected")]
        if not pool:
            pool = candidates
    else:
        pool = candidates

    ranked = assign_rank_scores(pool)
    vote_ranked = sorted(candidates, key=lambda c: (-c["votes"], c["first_seen"]))

    consensus = consensus_candidates(
        ranked,
        top_k=top_k,
        min_group_size=min_group_size,
        weight_mode=weight_mode,
    )
    eligible = [row for row in consensus if row["agreement"] >= min_agreement]

    slot1 = ranked[0]["grid"]
    ranked_grids = (
        [slot1]
        + [row["grid"] for row in eligible]
        + [c["grid"] for c in ranked[1:]]
        + [c["grid"] for c in vote_ranked]
    )
    ranked_grids = dedupe_grids(ranked_grids)

    while len(ranked_grids) < 2:
        ranked_grids.append([[0]])

    info = {
        "enabled": True,
        "candidate_count": len(candidates),
        "pool_count": len(pool),
        "consensus_count": len(consensus),
        "eligible_consensus_count": len(eligible),
        "best_consensus_agreement": consensus[0]["agreement"] if consensus else None,
        "best_consensus_group_size": consensus[0]["group_size"] if consensus else None,
        "slot2_source": "qwen_consensus" if eligible and ranked_grids[1] == eligible[0]["grid"] else "fallback",
        "top_k": top_k,
        "min_group_size": min_group_size,
        "weight_mode": weight_mode,
        "min_agreement": min_agreement,
    }
    return ranked_grids[:2], info
```

## Recommended First Experiment

Start with the closest Qwen-only translation of the existing implementation:

```python
top_k = 4
min_group_size = 2
weight_mode = "rank"
min_agreement = 0.0
exclude_symbolic_rejected = True
preserve_attempt_1 = True
```

Then run a small ablation:

```python
top_k in [4, 8, 16]
weight_mode in ["rank", "votes", "flat"]
min_agreement in [0.0, 0.7, 0.8, 0.9]
```

Metrics to report:

```text
top1 exact
top2 exact
top-max exact, including synthesized grids
pixel accuracy of best of top2
number of top2 gains
number of top2 losses
number of synthesized exact grids not present in original pool
slot2_source counts: qwen_consensus vs fallback
```

Top-max note: a pure reranker cannot improve top-max. Consensus synthesis can
improve top-max only when the pixel-majority grid is a new correct grid.

## Hard Filters vs Soft Filters

If symbolic filters exist in the notebook, use them carefully.

Safe as hard filters:

- Output colors subset of train-output colors plus test-input colors.
- If every train pair preserves area, require test output area equals test input
  area.
- If every train pair preserves shape, require test output shape equals test
  input shape.
- If train inputs have one shape, train outputs have one shape, and test input
  matches train-input shape, use the train-output shape.
- If all train boards and test input share one shape, require test output shares
  it.
- Giotto-style output-contained-in-input inclusion.
- Giotto-style input-contained-in-output inclusion.

Treat as soft penalties, not hard filters:

- Constant output shape.
- Fixed shape ratio.
- Fixed area ratio.
- Fixed width/height ratio.
- Constant output color set.
- Color count ratios.

For the consensus algorithm, the safest first implementation is:

1. Use only zero-violation filters as `symbolic_rejected=True`.
2. Exclude those from consensus groups.
3. Keep all other symbolic information as optional reranking penalties outside
   the consensus generator.

## Common Failure Modes

1. Mixing shapes in pixel voting.
   Never do this. Consensus must be same-shape only.

2. Replacing `attempt_1` with consensus.
   Do not do this in the first implementation. Preserve the best Qwen candidate
   as `attempt_1`.

3. Letting invalid decoded grids vote.
   Decode failures, ragged grids, and non-0..9 cells should be dropped.

4. Treating every augmentation as independent after color/geometric transforms
   were not inverted.
   Consensus must be done in the original output coordinate/color space.

5. Hard-filtering with unsafe symbolic rules.
   Unsafe hard filters can remove correct answers from the pool. Use soft
   penalties unless the rule has been validated.

6. Counting top-max incorrectly.
   If the synthesized consensus grid is exact, top-max should count it even if
   no raw candidate was exact.

## Validation Harness

For each task with known solution in validation:

```python
attempts, info = synthesize_qwen_only_attempts(raw_predictions, config)
attempt_1, attempt_2 = attempts

top1 = attempt_1 == solution
top2 = top1 or attempt_2 == solution
raw_topmax = any(c["grid"] == solution for c in raw_predictions if is_valid_grid(c["grid"]))
consensus_topmax = raw_topmax or any(row["grid"] == solution for row in generated_consensus_rows)
```

Store per-task diagnostics:

```python
{
    "task_key": task_key,
    "baseline_top2": baseline_top2,
    "consensus_top2": consensus_top2,
    "gain": consensus_top2 and not baseline_top2,
    "loss": baseline_top2 and not consensus_top2,
    "slot2_source": info["slot2_source"],
    "best_consensus_agreement": info["best_consensus_agreement"],
    "best_consensus_group_size": info["best_consensus_group_size"],
    "consensus_count": info["consensus_count"],
}
```

The most important safety check is gains versus losses. The method is attractive
when it adds second-slot solves with zero or very few losses.

## Minimal Integration Point

In the original notebook, insert this after all candidate generation and before
the final submission JSON is written:

```python
for task_id in task_ids:
    raw_predictions = all_candidates_by_task[task_id]

    # Existing notebook behavior:
    baseline_attempts = make_attempts_from_vote_or_score(raw_predictions)

    # New behavior:
    attempts, consensus_info = synthesize_qwen_only_attempts(
        raw_predictions,
        top_k=4,
        min_group_size=2,
        weight_mode="rank",
        min_agreement=0.0,
    )

    submission[task_id] = [{
        "attempt_1": attempts[0],
        "attempt_2": attempts[1],
    }]

    diagnostics[task_id]["consensus_synthesis"] = consensus_info
```

If you want a safer rollout, only use consensus for `attempt_2`:

```python
submission[task_id][0]["attempt_1"] = baseline_attempts[0]
submission[task_id][0]["attempt_2"] = attempts[1]
```

That preserves the original notebook's top candidate exactly while testing
whether consensus adds value in the second slot.

