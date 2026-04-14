from __future__ import annotations

"""
Shared ARC 1.5 task clusters for NVARC Qwen sweeps.

The default hard-task cluster below is the union of top-2 misses from the
full successful notebook-runner ARC 1.5 reports:
  - test_reports/nvarc_qwen_pipeline_grid_search_report_20260403_073410.json
  - test_reports/nvarc_qwen_pipeline_grid_search_report_20260403_180142.json
  - test_reports/nvarc_qwen_pipeline_grid_search_report_20260404_055750.json
  - test_reports/nvarc_qwen_pipeline_grid_search_report_20260404_123153.json

This replaces the earlier 11-task list that only captured the unattempted
subset from one run.
"""

ARC_15_NOTEBOOK_RUNNER_HARD_TASK_IDS: tuple[str, ...] = (
    "task_6",
    "task_15",
    "task_17",
    "task_18",
    "task_27",
    "task_28",
    "task_31",
    "task_32",
    "task_35",
    "task_37",
    "task_38",
    "task_39",
    "task_41",
    "task_44",
    "task_49",
    "task_50",
    "task_53",
    "task_54",
    "task_57",
    "task_58",
    "task_61",
    "task_62",
    "task_75",
    "task_76",
    "task_79",
    "task_80",
    "task_81",
    "task_82",
    "task_98",
)

ARC_15_NOTEBOOK_RUNNER_HARD_TASK_IDS_CSV = ",".join(ARC_15_NOTEBOOK_RUNNER_HARD_TASK_IDS)
