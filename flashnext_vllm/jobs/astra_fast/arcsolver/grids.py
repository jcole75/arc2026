"""Grid validation, compact prompts, training feedback, and honest scoring."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path


def valid_grid(g):
    return (isinstance(g, list) and 1 <= len(g) <= 30
            and all(isinstance(r, list) and len(r) == len(g[0]) for r in g)
            and 1 <= len(g[0]) <= 30
            and all(type(v) is int and 0 <= v <= 9 for r in g for v in r))


def grid_text(g, compact=False):
    return "\n".join(("" if compact else " ").join(map(str, row)) for row in g)


def show(g, compact=False):
    return f"{len(g)} rows x {len(g[0])} columns\n" + grid_text(g, compact)


def prompt(task, compact=False):
    parts = ["Each character is one cell; each line is one row. Dimensions are explicit."] if compact else []
    for i, p in enumerate(task["train"]):
        parts += [f"Example {i}: input\n{show(p['input'],compact)}", f"output\n{show(p['output'],compact)}"]
    for i, p in enumerate(task["test"]):
        parts += [f"Test {i}: input\n{show(p['input'],compact)}"]
    return "\n\n".join(parts)


def feedback(expected, got):
    if not valid_grid(got):
        return "Invalid grid: return a rectangular list of integer colors 0 through 9, dimensions 1..30."
    if (len(expected), len(expected[0])) != (len(got), len(got[0])):
        return f"Wrong shape. Expected {len(expected)}x{len(expected[0])}; got {len(got)}x{len(got[0])}.\nGot:\n{grid_text(got)}"
    cells = [(r, c, expected[r][c], got[r][c]) for r in range(len(got))
             for c in range(len(got[0])) if got[r][c] != expected[r][c]]
    return (f"{len(cells)}/{len(got)*len(got[0])} cells differ. First (row, col, expected, got): {cells[:35]}\n"
            "Your output:\n" + grid_text(got))


def fallback(tasks):
    return {tid: [{"attempt_1": p["input"], "attempt_2": p["input"]} for p in t["test"]]
            for tid, t in tasks.items()}


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, separators=(",", ":")))
    tmp.replace(path)


def validate_submission(tasks, submission):
    assert set(tasks) == set(submission), "Submission task IDs do not match challenges"
    for tid, task in tasks.items():
        assert len(submission[tid]) == len(task["test"]), f"Wrong output count: {tid}"
        for row in submission[tid]:
            assert set(row) == {"attempt_1", "attempt_2"}, f"Wrong attempt keys: {tid}"
            assert all(valid_grid(g) for g in row.values()), f"Invalid grid: {tid}"


def rank_candidates(task, records):
    """Independent trajectories vote once each; repairs cannot manufacture votes."""
    rows = []
    for j, test in enumerate(task["test"]):
        groups = defaultdict(list)
        for rec in records:
            for p in rec.get("candidates", []):
                if j >= len(p.get("test", [])) or not valid_grid(p["test"][j]):
                    continue
                key = json.dumps(p["test"][j], separators=(",", ":"))
                groups[key].append((rec.get("seed", 0), p))
        def score(key):
            items = groups[key]
            verified = {seed for seed, p in items if p.get("n_ok") == len(task["train"])}
            best = max((p.get("n_ok", -1), p.get("cell_score", 0.0)) for _, p in items)
            # Fully verified programs first, then direct answers, then partial programs.
            direct = any(p.get("direct") for _, p in items)
            tier = 3 if verified else 2 if direct else 1
            return tier, len(verified), best, -min(len(p.get("code", "")) for _, p in items)
        keys = sorted(groups, key=score, reverse=True)
        grids = [json.loads(k) for k in keys[:2]]
        while len(grids) < 2:
            grids.append(test["input"])
        rows.append({"attempt_1": grids[0], "attempt_2": grids[1]})
    return rows


def score_submission(tasks, submission, solutions):
    validate_submission(tasks, submission)
    per = {}
    for tid, task in tasks.items():
        assert len(solutions[tid]) == len(task["test"])
        per[tid] = [sol in (row["attempt_1"], row["attempt_2"])
                    for sol, row in zip(solutions[tid], submission[tid])]
    correct = sum(sum(v) for v in per.values())
    total = sum(map(len, per.values()))
    return {"correct_outputs": correct, "total_outputs": total, "output_accuracy": correct / total,
            "task_average_accuracy": sum(sum(v)/len(v) for v in per.values()) / len(per),
            "fully_correct_tasks": sum(all(v) for v in per.values()), "total_tasks": len(per),
            "per_task": per}
