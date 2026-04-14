#!/usr/bin/env python3
"""
Run the NVARC Qwen grid on a known hard task cluster and a deterministic
control cluster drawn from the same sampled universe.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shlex
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modules.config.paths import get_data_path
from src.modules.data_loader import load_data
from src.modules.nvarc_qwen_task_clusters import ARC_15_NOTEBOOK_RUNNER_HARD_TASK_IDS_CSV


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare the known hard NVARC Qwen task cluster against a deterministic control slice."
    )
    parser.add_argument(
        "--hard-task-ids",
        default=ARC_15_NOTEBOOK_RUNNER_HARD_TASK_IDS_CSV,
        help="Comma-separated hard task IDs or full task keys.",
    )
    parser.add_argument(
        "--sampled-universe-size",
        type=int,
        default=100,
        help="Challenge-level sample size used to build the comparison universe.",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=42,
        help="Seed for the sampled universe.",
    )
    parser.add_argument(
        "--control-seed",
        type=int,
        default=42,
        help="Seed for selecting the deterministic control slice from the sampled universe.",
    )
    parser.add_argument(
        "--control-size",
        type=int,
        default=0,
        help="Number of control task keys. Defaults to the expanded hard-slice size.",
    )
    parser.add_argument(
        "--report-prefix-base",
        default="nvarc_qwen_hard_vs_control",
        help="Base prefix for emitted per-cohort reports and manifest JSON.",
    )
    parser.add_argument(
        "--title-base",
        default="NVARC Qwen: Hard Cluster vs Control",
        help="Base title prefix for the per-cohort grid reports.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the derived cohorts and underlying commands without running them.",
    )
    return parser


def _parse_task_list(raw: str) -> list[str]:
    return [part.strip() for part in str(raw or "").split(",") if part.strip()]


def _task_base(task_key: str) -> str:
    return str(task_key).rsplit("_", 1)[0]


def _filter_forwarded_args(extra_args: list[str]) -> list[str]:
    stripped: list[str] = []
    skip_next = False
    disallowed = {
        "--task-ids",
        "--num-tasks",
        "--sample-seed",
        "--report-prefix",
        "--title",
        "--run-title",
    }
    for index, token in enumerate(extra_args):
        if skip_next:
            skip_next = False
            continue
        if token in disallowed:
            skip_next = True
            continue
        if any(token.startswith(prefix + "=") for prefix in disallowed):
            continue
        stripped.append(token)
    return stripped


def _derive_cohorts(args: argparse.Namespace) -> tuple[list[str], list[str], str]:
    data_path = str(get_data_path())
    hard_requested = _parse_task_list(args.hard_task_ids)
    hard_expanded = sorted(load_data(data_path, task_ids=hard_requested).keys())
    if not hard_expanded:
        raise RuntimeError("Hard task list expanded to zero task keys.")

    universe = load_data(data_path, limit=args.sampled_universe_size, random_seed=args.sample_seed)
    universe_keys = sorted(universe.keys())
    if not universe_keys:
        raise RuntimeError("Sampled comparison universe is empty.")

    hard_bases = {_task_base(task_key) for task_key in hard_expanded}
    candidate_keys = [
        task_key
        for task_key in universe_keys
        if task_key not in hard_expanded and _task_base(task_key) not in hard_bases
    ]
    control_size = args.control_size if args.control_size > 0 else len(hard_expanded)
    if len(candidate_keys) < control_size:
        raise RuntimeError(
            f"Not enough eligible control tasks in sampled universe: need {control_size}, have {len(candidate_keys)}."
        )
    control_keys = sorted(random.Random(args.control_seed).sample(candidate_keys, control_size))
    return hard_expanded, control_keys, data_path


def _manifest_path(prefix_base: str) -> Path:
    return PROJECT_ROOT / "test_reports" / f"{prefix_base}_manifest.json"


def _run_cohort(
    *,
    cohort_name: str,
    task_ids: list[str],
    args: argparse.Namespace,
    forwarded_args: list[str],
) -> int:
    report_prefix = f"{args.report_prefix_base}_{cohort_name}"
    title = f"{args.title_base} [{cohort_name}]"
    run_title = f"{cohort_name} {{combo_id}}"
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "nvarc_qwen_grid_search.py"),
        "--task-ids",
        ",".join(task_ids),
        "--report-prefix",
        report_prefix,
        "--title",
        title,
        "--run-title",
        run_title,
        *forwarded_args,
    ]
    print(f"\n[{cohort_name}] task_ids={','.join(task_ids)}")
    print(f"[{cohort_name}] command={shlex.join(cmd)}")
    if args.dry_run:
        return 0
    return subprocess.run(cmd, check=False).returncode


def main() -> int:
    args, extra_args = _build_parser().parse_known_args()
    forwarded_args = _filter_forwarded_args(extra_args)
    hard_keys, control_keys, data_path = _derive_cohorts(args)

    manifest = {
        "data_path": data_path,
        "sampled_universe_size": args.sampled_universe_size,
        "sample_seed": args.sample_seed,
        "control_seed": args.control_seed,
        "hard_task_keys": hard_keys,
        "control_task_keys": control_keys,
        "forwarded_grid_args": forwarded_args,
    }
    manifest_path = _manifest_path(args.report_prefix_base)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Manifest written to {manifest_path}")

    hard_rc = _run_cohort(
        cohort_name="hard_cluster",
        task_ids=hard_keys,
        args=args,
        forwarded_args=forwarded_args,
    )
    if hard_rc != 0:
        return hard_rc

    control_rc = _run_cohort(
        cohort_name="control_cluster",
        task_ids=control_keys,
        args=args,
        forwarded_args=forwarded_args,
    )
    return control_rc


if __name__ == "__main__":
    raise SystemExit(main())
