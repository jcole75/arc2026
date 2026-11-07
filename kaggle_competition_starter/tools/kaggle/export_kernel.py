#!/usr/bin/env python3
"""Export a notebook or script into a clean Kaggle kernel bundle.

Usage:
    python tools/kaggle/export_kernel.py
    python tools/kaggle/export_kernel.py --notebook notebooks/baseline_submission.ipynb --accelerator l4x4
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import get_config

ACCELERATOR_ALIASES = {
    "l4": "NvidiaL4",
    "l4x4": "NvidiaL4",
    "nvidial4": "NvidiaL4",
    "l4x1": "NvidiaL4X1",
    "nvidial4x1": "NvidiaL4X1",
    "t4": "NvidiaTeslaT4",
    "t4x2": "NvidiaTeslaT4",
    "nvidiateslat4": "NvidiaTeslaT4",
    "p100": "NvidiaTeslaP100",
    "nvidiateslap100": "NvidiaTeslaP100",
    "a100": "NvidiaTeslaA100",
    "nvidiateslaa100": "NvidiaTeslaA100",
    "h100": "NvidiaH100",
    "none": None,
}


def normalize_accelerator(val: str | None) -> str | None:
    if not val:
        return None
    key = val.strip().lower().replace("-", "").replace("_", "")
    return ACCELERATOR_ALIASES.get(key, val)


def strip_notebook_outputs(nb_path: Path) -> dict[str, Any]:
    """Load notebook and strip outputs to keep upload compact."""
    raw = json.loads(nb_path.read_text(encoding="utf-8"))
    for cell in raw.get("cells", []):
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    return raw


def export_kernel_bundle(
    notebook_path: Path,
    kernel_id: str,
    title: str,
    competition_source: str | None,
    dataset_sources: list[str],
    model_sources: list[str],
    accelerator: str | None = "l4x4",
    is_private: bool = True,
    enable_gpu: bool = True,
    enable_internet: bool = False,
    output_dir: Path | None = None,
) -> Path:
    """Export a standalone bundle under dist/kaggle-kernels/<slug> ready for `kaggle kernels push`."""
    slug = kernel_id.split("/")[-1]
    dist_dir = output_dir or (PROJECT_ROOT / "dist" / "kaggle-kernels" / slug)
    dist_dir.mkdir(parents=True, exist_ok=True)

    code_filename = notebook_path.name
    target_code_file = dist_dir / code_filename

    if notebook_path.suffix == ".ipynb":
        cleaned_nb = strip_notebook_outputs(notebook_path)
        target_code_file.write_text(json.dumps(cleaned_nb, indent=1) + "\n", encoding="utf-8")
        kernel_type = "notebook"
    else:
        shutil.copy2(notebook_path, target_code_file)
        kernel_type = "script"

    norm_acc = normalize_accelerator(accelerator)

    metadata: dict[str, Any] = {
        "id": kernel_id,
        "title": title,
        "code_file": code_filename,
        "language": "python",
        "kernel_type": kernel_type,
        "is_private": is_private,
        "enable_gpu": enable_gpu,
        "enable_internet": enable_internet,
        "dataset_sources": sorted(list(set(dataset_sources))),
        "kernel_sources": [],
        "competition_sources": [competition_source] if competition_source else [],
        "model_sources": sorted(list(set(model_sources))),
    }

    if norm_acc:
        metadata["accelerator"] = norm_acc

    metadata_path = dist_dir / "kernel-metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"[export_kernel] Exported kernel bundle to {dist_dir}")
    print(f"  ID: {kernel_id}")
    print(f"  Title: {title}")
    print(f"  Accelerator: {norm_acc or 'None'}")
    print(f"  Datasets: {metadata['dataset_sources']}")
    if competition_source:
        print(f"  Competition: {competition_source}")
    return dist_dir


def main() -> None:
    cfg = get_config()
    parser = argparse.ArgumentParser(description="Export notebook into a Kaggle kernel bundle.")
    parser.add_argument("--notebook", default=cfg.kernel_notebook, help=f"Path to notebook (default: {cfg.kernel_notebook})")
    parser.add_argument("--kernel-id", default=cfg.kernel_id, help=f"Kaggle kernel ID (default: {cfg.kernel_id})")
    parser.add_argument("--title", default=cfg.kernel_title, help=f"Kernel title (default: {cfg.kernel_title})")
    parser.add_argument("--competition", default=cfg.competition_name, help=f"Competition slug (default: {cfg.competition_name})")
    parser.add_argument("--accelerator", default=cfg.kernel_accelerator, help=f"GPU Accelerator (default: {cfg.kernel_accelerator})")
    parser.add_argument("--dataset", action="append", default=[], help="Additional dataset slug to attach (repeatable)")
    parser.add_argument("--model", action="append", default=[], help="Additional model slug to attach (repeatable)")
    parser.add_argument("--internet", action="store_true", help="Enable internet access (default: false)")
    parser.add_argument("--out", default=None, help="Custom output directory")

    args = parser.parse_args()

    nb_path = Path(args.notebook)
    if not nb_path.is_absolute():
        nb_path = PROJECT_ROOT / nb_path

    datasets = list(cfg.dataset_sources) + args.dataset
    models = list(cfg.model_sources) + args.model

    export_kernel_bundle(
        notebook_path=nb_path,
        kernel_id=args.kernel_id,
        title=args.title,
        competition_source=args.competition,
        dataset_sources=datasets,
        model_sources=models,
        accelerator=args.accelerator,
        is_private=cfg.kernel_private,
        enable_gpu=cfg.kernel_enable_gpu,
        enable_internet=args.internet or cfg.kernel_enable_internet,
        output_dir=Path(args.out) if args.out else None,
    )


if __name__ == "__main__":
    main()
