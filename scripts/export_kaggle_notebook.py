#!/usr/bin/env python3
"""Export a notebook or script into a Kaggle kernel bundle."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
from typing import Any

from upload_to_kaggle import DEFAULT_DATASET_ID, PROJECT_ROOT


DEFAULT_NOTEBOOK = "notebooks/arc-2026-kaggle.ipynb"
DEFAULT_KERNEL_ID = "jcole75/arc2026"
DEFAULT_TITLE = "ARC Prize 2026 - Jack Cole"
DEFAULT_COMPETITION_SOURCE = "arc-prize-2026-arc-agi-2"
DEFAULT_NVARC_WHEELHOUSE_DATASET_SOURCE = "jcole75/arc2026-nvarc-wheelhouse"
DEFAULT_NVARC_WHEELHOUSE_OVERLAY_DATASET_SOURCE = "jcole75/arc2026-nvarc-wheelhouse-overlay"
DEFAULT_MODEL_AND_DATASET_SOURCES = [
    DEFAULT_NVARC_WHEELHOUSE_DATASET_SOURCE,
    DEFAULT_NVARC_WHEELHOUSE_OVERLAY_DATASET_SOURCE,
    "jcole75/codet5-large",
    "jcole75/codet5-large-v3",
    "jcole75/arc-1-5-json",
]
DEFAULT_MODEL_SOURCES = [
    "sorokin/qwen3_4b_grids15_sft139/Transformers/bfloat16/1",
]
KAGGLE_ACCELERATOR_ALIASES = {
    "p100": "NvidiaTeslaP100",
    "nvidiateslap100": "NvidiaTeslaP100",
    "t4": "NvidiaTeslaT4",
    "t4x2": "NvidiaTeslaT4",
    "nvidiateslat4": "NvidiaTeslaT4",
    "nvidiateslat4highmem": "NvidiaTeslaT4Highmem",
    "a100": "NvidiaTeslaA100",
    "nvidiateslaa100": "NvidiaTeslaA100",
    "l4": "NvidiaL4",
    "l4x4": "NvidiaL4",
    "nvidial4": "NvidiaL4",
    "l4x1": "NvidiaL4X1",
    "nvidial4x1": "NvidiaL4X1",
    "h100": "NvidiaH100",
    "nvidiah100": "NvidiaH100",
}
NOTEBOOK_ACCELERATOR_ALIASES = {
    "NvidiaTeslaP100": "nvidiaTeslaP100",
    "NvidiaTeslaT4": "nvidiaTeslaT4",
    "NvidiaTeslaT4Highmem": "nvidiaTeslaT4Highmem",
    "NvidiaTeslaA100": "nvidiaTeslaA100",
    "NvidiaL4": "nvidiaL4",
    "NvidiaL4X1": "nvidiaL4X1",
    "NvidiaH100": "nvidiaH100",
}


def _accelerator_key(value: str) -> str:
    return "".join(ch for ch in value if ch.isalnum()).lower()


def normalize_kernel_accelerator(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    return KAGGLE_ACCELERATOR_ALIASES.get(_accelerator_key(stripped), stripped)


def normalize_notebook_accelerator(value: str | None) -> str | None:
    normalized = normalize_kernel_accelerator(value)
    if normalized is None:
        return None
    return NOTEBOOK_ACCELERATOR_ALIASES.get(normalized, normalized)


def load_dataset_id() -> str:
    metadata_path = PROJECT_ROOT / "dataset-metadata.json"
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text())
            if metadata.get("id"):
                return str(metadata["id"])
        except json.JSONDecodeError:
            pass
    return DEFAULT_DATASET_ID


def resolve_model_sources(model_sources: list[str] | None, no_default_models: bool) -> list[str]:
    if model_sources:
        return model_sources
    if no_default_models:
        return []
    return list(DEFAULT_MODEL_SOURCES)


def strip_notebook_outputs(source_path: Path, notebook_accelerator: str | None = None) -> dict[str, Any]:
    notebook = json.loads(source_path.read_text())
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
    metadata = notebook.setdefault("metadata", {})
    kernelspec = metadata.get("kernelspec")
    if not isinstance(kernelspec, dict) or not kernelspec.get("name"):
        metadata["kernelspec"] = {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        }
    kaggle_meta = metadata.get("kaggle")
    if not isinstance(kaggle_meta, dict):
        kaggle_meta = {}
        metadata["kaggle"] = kaggle_meta
    if notebook_accelerator:
        kaggle_meta["accelerator"] = normalize_notebook_accelerator(notebook_accelerator)
    else:
        # Source notebooks can carry stale UI-only accelerator selections from
        # a previous interactive edit session. The pushed kernel metadata and
        # CLI accelerator flag control the actual runtime request.
        kaggle_meta.pop("accelerator", None)
    kaggle_meta["dataSources"] = []
    kaggle_meta["isInternetEnabled"] = False
    kaggle_meta["isGpuEnabled"] = True
    kaggle_meta["sourceType"] = "notebook"
    kaggle_meta["language"] = "python"
    return notebook


def export_kernel_bundle(  # noqa: PLR0913
    source: Path,
    output_dir: Path,
    kernel_id: str,
    title: str,
    competition_sources: list[str],
    dataset_sources: list[str],
    kernel_sources: list[str],
    model_sources: list[str],
    machine_shape: str | None,
    notebook_accelerator: str | None,
    enable_gpu: bool,
    enable_tpu: bool,
    enable_internet: bool,
    is_private: bool,
    docker_image: str | None = None,
    docker_image_pinning_type: str | None = None,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = output_dir / kernel_id.split("/", 1)[1]
    if bundle_path.exists():
        shutil.rmtree(bundle_path)
    bundle_path.mkdir(parents=True)

    suffix = source.suffix.lower()
    if suffix == ".ipynb":
        target_name = source.name
        notebook = strip_notebook_outputs(source, notebook_accelerator=notebook_accelerator)
        (bundle_path / target_name).write_text(json.dumps(notebook, indent=2) + "\n")
        kernel_type = "notebook"
    elif suffix == ".py":
        target_name = source.name
        shutil.copy2(source, bundle_path / target_name)
        kernel_type = "script"
    else:
        raise ValueError(f"Unsupported source type '{source.suffix}'. Expected .ipynb or .py")

    metadata = {
        "id": kernel_id,
        "title": title,
        "code_file": target_name,
        "language": "python",
        "kernel_type": kernel_type,
        "is_private": "true" if is_private else "false",
        "enable_gpu": "true" if enable_gpu else "false",
        "enable_tpu": "true" if enable_tpu else "false",
        "enable_internet": "true" if enable_internet else "false",
        "dataset_sources": dataset_sources,
        "competition_sources": competition_sources,
        "kernel_sources": kernel_sources,
        "model_sources": model_sources,
    }
    if machine_shape:
        metadata["machine_shape"] = machine_shape
    if docker_image:
        metadata["docker_image"] = docker_image
    if docker_image_pinning_type:
        metadata["docker_image_pinning_type"] = docker_image_pinning_type
    (bundle_path / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return bundle_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a Kaggle notebook/kernel bundle.")
    parser.add_argument("--source", default=DEFAULT_NOTEBOOK, help="Notebook or script to package.")
    parser.add_argument("--output-dir", default="dist/kaggle-kernels", help="Directory for exported Kaggle bundles.")
    parser.add_argument("--kernel-id", default=os.getenv("KAGGLE_KERNEL_ID", DEFAULT_KERNEL_ID), help="Kernel id.")
    parser.add_argument("--title", default=os.getenv("KAGGLE_KERNEL_TITLE", DEFAULT_TITLE), help="Kernel title.")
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
    parser.add_argument("--accelerator", default=None, help="Optional notebook-level Kaggle accelerator hint.")
    parser.add_argument("--docker-image", default=None, help="Optional Kaggle docker image digest to pin.")
    parser.add_argument(
        "--docker-image-pinning-type",
        choices=("original", "latest"),
        default=None,
        help="Optional Kaggle docker image pinning type.",
    )
    parser.add_argument(
        "--no-default-datasets",
        action="store_true",
        help="Do not attach the default code/model datasets.",
    )
    parser.add_argument("--cpu", action="store_true", help="Disable GPU in kernel metadata.")
    parser.add_argument("--tpu", action="store_true", help="Enable TPU in kernel metadata.")
    parser.add_argument("--offline", action="store_true", help="Disable internet access in kernel metadata.")
    parser.add_argument("--public", action="store_true", help="Export kernel metadata as public.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source = (PROJECT_ROOT / args.source).resolve()
    if not source.exists():
        print(f"❌ Source not found: {source}")
        return 1

    dataset_sources = args.dataset_sources or []
    if not args.no_default_datasets and not dataset_sources:
        dataset_sources = [load_dataset_id(), *DEFAULT_MODEL_AND_DATASET_SOURCES]
    competition_sources = args.competition_sources or [DEFAULT_COMPETITION_SOURCE]
    machine_shape = normalize_kernel_accelerator(args.machine_shape or args.accelerator)
    bundle_path = export_kernel_bundle(
        source=source,
        output_dir=(PROJECT_ROOT / args.output_dir).resolve(),
        kernel_id=args.kernel_id,
        title=args.title,
        competition_sources=competition_sources,
        dataset_sources=dataset_sources,
        kernel_sources=args.kernel_sources or [],
        model_sources=resolve_model_sources(args.model_sources, args.no_default_models),
        machine_shape=machine_shape,
        notebook_accelerator=args.accelerator,
        enable_gpu=not args.cpu and not args.tpu,
        enable_tpu=args.tpu,
        enable_internet=not args.offline,
        is_private=not args.public,
        docker_image=args.docker_image,
        docker_image_pinning_type=args.docker_image_pinning_type,
    )

    print(f"✓ Exported Kaggle bundle to {bundle_path}")
    print(f"Code file: {source.name}")
    print(f"Kernel id: {args.kernel_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
