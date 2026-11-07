#!/usr/bin/env python3
"""Export and push a Kaggle kernel bundle via the Kaggle CLI.

Usage:
    python tools/kaggle/push_kernel.py
    python tools/kaggle/push_kernel.py --notebook notebooks/baseline_submission.ipynb --accelerator l4x4
"""

from __future__ import annotations

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import get_config
from tools.kaggle.export_kernel import export_kernel_bundle
from tools.kaggle.upload_dataset import ensure_kaggle_credentials


def check_gpu_quota() -> dict[str, float]:
    """Check authoritative GPU quota balance from Kaggle."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        from kagglesdk.kaggle_object import TimeDeltaSerializer

        # Patch deserializer for whole-second durations in kagglesdk
        original = TimeDeltaSerializer._from_dict_value

        def compatible_duration(value: str) -> timedelta:
            raw = value.rstrip("s")
            if "." not in raw:
                return timedelta(seconds=int(raw))
            return original(value)

        TimeDeltaSerializer._from_dict_value = staticmethod(compatible_duration)
        try:
            api = KaggleApi()
            api.authenticate()
            resp = api.quota_view()
        finally:
            TimeDeltaSerializer._from_dict_value = staticmethod(original)

        quota = resp.gpu_quota
        if quota and quota.time_used is not None and quota.total_time_allowed is not None:
            used = quota.time_used.total_seconds() / 3600.0
            total = quota.total_time_allowed.total_seconds() / 3600.0
            rem = max(0.0, total - used)
            print(f"[push_kernel] Kaggle GPU Quota: {used:.1f}h used / {total:.1f}h total ({rem:.1f}h remaining)")
            return {"used_hours": used, "total_hours": total, "remaining_hours": rem}
    except Exception as exc:
        print(f"[push_kernel] Note: could not query GPU quota snapshot ({exc}). Proceeding with push.")
    return {}


def push_kernel(dist_dir: Path, kernel_id: str) -> None:
    """Execute kaggle kernels push for the bundle directory."""
    ensure_kaggle_credentials()
    check_gpu_quota()

    metadata_file = dist_dir / "kernel-metadata.json"
    if not metadata_file.exists():
        raise FileNotFoundError(f"Missing {metadata_file}. Run export_kernel first.")

    print(f"[push_kernel] Pushing kernel bundle from {dist_dir}...")
    cmd = [sys.executable, "-m", "kaggle", "kernels", "push", "-p", str(dist_dir)]
    subprocess.check_call(cmd)

    slug = kernel_id.split("/")[-1]
    owner = kernel_id.split("/")[0]
    url = f"https://www.kaggle.com/code/{owner}/{slug}"
    print(f"\n[push_kernel] Successfully pushed!")
    print(f"[push_kernel] Kernel URL: {url}")
    print(f"[push_kernel] To monitor status: python tools/kaggle/watch_submission.py\n")


def main() -> None:
    cfg = get_config()
    parser = argparse.ArgumentParser(description="Export and push a Kaggle kernel.")
    parser.add_argument("--notebook", default=cfg.kernel_notebook, help=f"Notebook to push (default: {cfg.kernel_notebook})")
    parser.add_argument("--kernel-id", default=cfg.kernel_id, help=f"Kernel ID (default: {cfg.kernel_id})")
    parser.add_argument("--title", default=cfg.kernel_title, help=f"Kernel title (default: {cfg.kernel_title})")
    parser.add_argument("--competition", default=cfg.competition_name, help=f"Competition slug (default: {cfg.competition_name})")
    parser.add_argument("--accelerator", default=cfg.kernel_accelerator, help=f"Accelerator (default: {cfg.kernel_accelerator})")
    parser.add_argument("--no-export", action="store_true", help="Skip re-exporting, push existing dist bundle directly")
    parser.add_argument("--dist-dir", default=None, help="Existing bundle directory if using --no-export")

    args = parser.parse_args()

    if args.no_export and args.dist_dir:
        dist = Path(args.dist_dir)
    else:
        nb_path = Path(args.notebook)
        if not nb_path.is_absolute():
            nb_path = PROJECT_ROOT / nb_path
        dist = export_kernel_bundle(
            notebook_path=nb_path,
            kernel_id=args.kernel_id,
            title=args.title,
            competition_source=args.competition,
            dataset_sources=cfg.dataset_sources,
            model_sources=cfg.model_sources,
            accelerator=args.accelerator,
            is_private=cfg.kernel_private,
            enable_gpu=cfg.kernel_enable_gpu,
            enable_internet=cfg.kernel_enable_internet,
        )

    push_kernel(dist, args.kernel_id)


if __name__ == "__main__":
    main()
