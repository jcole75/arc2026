#!/usr/bin/env python3
"""
Single-task augmentation pipeline visualization.

Loads one task and renders the full augmentation pipeline (TTT and/or Inference)
based on current config settings. Produces an HTML report with side-by-side
original vs augmented views, decoder details, and brief stats.

Usage:
  python -m src.tests.test_single_task_augmentation_pipeline [--task-id ID] [--num-augs N] [--output-dir DIR]
"""

from __future__ import annotations

import sys
from pathlib import Path
import argparse

# Ensure project root on path for direct execution
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.modules.config import get_data_path
from src.modules.data_loader import load_data
from src.tests.test_augmentation_visualization import generate_augmentation_report


def main():
    ap = argparse.ArgumentParser(description='Single-task augmentation pipeline visualization')
    ap.add_argument('--task-id', type=str, default=None, help='Specific task ID to visualize (default: first loaded)')
    ap.add_argument('--num-augs', type=int, default=3, help='Augmentations per type to show (default: 3)')
    ap.add_argument('--output-dir', type=str, default='single_task_augmentation', help='Output directory for report')
    args = ap.parse_args()

    data_path = get_data_path()
    data = load_data(data_path, limit=None)
    if not data:
        print('❌ No tasks loaded')
        return 1

    # Restrict to a single task
    if args.task_id and args.task_id in data:
        sel = {args.task_id: data[args.task_id]}
    else:
        key = next(iter(data.keys()))
        sel = {key: data[key]}

    # Monkey call the report generator using 1 task
    # It will detect enabled augmentations and render both TTT and Inference pipelines
    # with the number of examples per type as requested.
    out = generate_augmentation_report(num_tasks=1, num_augs_per_type=args.num_augs, output_dir=args.output_dir, ensure_all_types=True)
    if not out:
        print('❌ Failed to generate single-task augmentation report')
        return 1
    print(f'🎉 Single-task augmentation report: {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
