"""Trivial baseline: predict the test input unchanged. Floor of any meaningful
solver — should score 0% on essentially every task. Used to smoke-test
arc2/local_eval.py."""
from __future__ import annotations


def solve(task: dict, ctx: dict) -> list[list[list[int]]]:
    return [[tp["input"], tp["input"]] for tp in task["test"]]
