"""Second smoke baseline: predict an all-zero grid the same shape as the input.
Catches harness regressions that would mark the identity solver as 'correct'
on coincidentally-equal tasks."""
from __future__ import annotations


def solve(task: dict, ctx: dict) -> list[list[list[int]]]:
    out = []
    for tp in task["test"]:
        h = len(tp["input"])
        w = len(tp["input"][0]) if h else 0
        zero = [[0] * w for _ in range(h)]
        out.append([zero, zero])
    return out
