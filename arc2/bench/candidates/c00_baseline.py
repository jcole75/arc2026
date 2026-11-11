"""c00 — vanilla NVARC fork (current 32.48 % champion).

This candidate is identity — no patches. It exists so we can rerun the
champion on tier-1 with the same harness for paired comparison and verify
the bench framework reproduces our 32.48 %.
"""
NAME = "c00_baseline"
DESCRIPTION = "Identity candidate — vanilla arc2/runner/ unchanged"
HYPOTHESIS = "Reproduces the 32.48 % public-eval champion exactly"
EXPECTED_GAIN_PP = 0.0
HARDWARE = "4090"
EVAL_TIER = "T1"

PATCHES: list[tuple[str, str]] = []  # no changes
