#!/usr/bin/env python3
"""Export and push a Kaggle kernel bundle."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

from export_kaggle_notebook import (
    DEFAULT_KERNEL_ID,
    DEFAULT_MODEL_AND_DATASET_SOURCES,
    DEFAULT_NOTEBOOK,
    export_kernel_bundle,
    load_dataset_id,
    normalize_kernel_accelerator,
    normalize_notebook_accelerator,
    resolve_model_sources,
)
from upload_to_kaggle import PROJECT_ROOT, ensure_kaggle_cli, setup_kaggle_credentials

DEFAULT_TITLE = "ARC Prize 2026 - Jack Cole"
DEFAULT_COMPETITION_SOURCE = "arc-prize-2026-arc-agi-2"


def _kernels_push_supports_accelerator() -> bool:
    try:
        result = subprocess.run(
            ["kaggle", "kernels", "push", "-h"],
            capture_output=True,
            text=True,
            check=True,
        )
    except subprocess.CalledProcessError:
        return False
    help_text = f"{result.stdout}\n{result.stderr}"
    return "--accelerator" in help_text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export and push a Kaggle kernel.")
    parser.add_argument("--source", default=DEFAULT_NOTEBOOK, help="Notebook or script to package.")
    parser.add_argument("--output-dir", default="dist/kaggle-kernels", help="Directory for exported Kaggle bundles.")
    parser.add_argument("--kernel-id", default=DEFAULT_KERNEL_ID, help="Kernel id.")
    parser.add_argument("--title", default=DEFAULT_TITLE, help="Kernel title.")
    parser.add_argument(
        "--competition-source",
        action="append",
        dest="competition_sources",
        help="Competition source slug. Repeat for multiple sources.",
    )
    parser.add_argument(
        "--dataset-source",
        action="append",
        dest="dataset_sources",
        help="Dataset source id in owner/slug form. Repeat for multiple sources.",
    )
    parser.add_argument(
        "--kernel-source",
        action="append",
        dest="kernel_sources",
        help="Kernel source id in owner/slug form. Repeat for multiple sources.",
    )
    parser.add_argument(
        "--model-source",
        action="append",
        dest="model_sources",
        help="Model source id in owner/model/framework/instance/version form. Repeat for multiple sources.",
    )
    parser.add_argument("--no-default-models", action="store_true", help="Do not attach the default model sources.")
    parser.add_argument("--machine-shape", default=None, help="Optional Kaggle machine shape override.")
    parser.add_argument("--no-default-datasets", action="store_true", help="Do not attach the default code/model datasets.")
    parser.add_argument("--cpu", action="store_true", help="Disable GPU in kernel metadata.")
    parser.add_argument("--tpu", action="store_true", help="Enable TPU in kernel metadata.")
    parser.add_argument("--offline", action="store_true", help="Disable internet access in kernel metadata.")
    parser.add_argument("--public", action="store_true", help="Push kernel as public.")
    parser.add_argument("--timeout", type=int, default=None, help="Optional Kaggle kernel push timeout.")
    parser.add_argument("--accelerator", default=None, help="Optional accelerator override for kaggle kernels push.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not setup_kaggle_credentials():
        return 1
    if not ensure_kaggle_cli():
        return 1

    source = (PROJECT_ROOT / args.source).resolve()
    if not source.exists():
        print(f"❌ Source not found: {source}")
        return 1

    effective_accelerator = normalize_kernel_accelerator(args.accelerator)
    effective_machine_shape = normalize_kernel_accelerator(args.machine_shape) or effective_accelerator
    bundle_path = export_kernel_bundle(
        source=source,
        output_dir=(PROJECT_ROOT / args.output_dir).resolve(),
        kernel_id=args.kernel_id,
        title=args.title,
        competition_sources=args.competition_sources or [DEFAULT_COMPETITION_SOURCE],
        dataset_sources=args.dataset_sources or ([] if args.no_default_datasets else [load_dataset_id(), *DEFAULT_MODEL_AND_DATASET_SOURCES]),
        kernel_sources=args.kernel_sources or [],
        model_sources=resolve_model_sources(args.model_sources, args.no_default_models),
        machine_shape=effective_machine_shape,
        notebook_accelerator=normalize_notebook_accelerator(effective_accelerator),
        enable_gpu=not args.cpu and not args.tpu,
        enable_tpu=args.tpu,
        enable_internet=not args.offline,
        is_private=not args.public,
    )

    metadata_file = bundle_path / "kernel-metadata.json"
    if metadata_file.exists():
        print(f"\n--- kernel-metadata.json ---\n{metadata_file.read_text()}----------------------------\n")

    cmd = ["kaggle", "kernels", "push", "-p", str(bundle_path)]
    if args.timeout is not None:
        cmd.extend(["-t", str(args.timeout)])
    if effective_accelerator:
        if _kernels_push_supports_accelerator():
            cmd.extend(["--accelerator", effective_accelerator])
        else:
            print(
                "❌ Installed Kaggle CLI does not support `kernels push --accelerator`; "
                "aborting so the kernel is not pushed with a stale runtime."
            )
            return 1

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as exc:
        print(f"❌ Kaggle kernel push failed with code {exc.returncode}")
        if exc.stderr:
            print(exc.stderr)
        if exc.stdout:
            print(exc.stdout)
        return 1

    stdout = result.stdout.strip()
    stderr = result.stderr.strip()
    if stdout:
        print(stdout)
    if stderr:
        print(stderr)
    combined = f"{stdout}\n{stderr}".lower()
    if "kernel push error" in combined:
        print("❌ Kaggle reported a kernel push error even though the CLI exited successfully.")
        return 1
    print(f"✓ Kernel pushed from {bundle_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
