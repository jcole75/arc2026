#!/usr/bin/env python3
"""Upload a DRM checkpoint or offline wheelhouse as a private Kaggle dataset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

from upload_to_kaggle import setup_kaggle_credentials


DEFAULT_MODEL_DATASET = "jcole75/arc2026-drm-model"
DEFAULT_WHEELHOUSE_DATASET = "jcole75/arc2026-drm-wheelhouse"


def _resolve_kaggle_command() -> list[str]:
    """Prefer the console script when Kaggle lacks a ``__main__`` module."""
    sibling = Path(sys.executable).with_name("kaggle")
    if sibling.is_file():
        return [str(sibling)]
    user_script = Path.home() / ".local" / "bin" / "kaggle"
    if user_script.is_file():
        return [str(user_script)]
    executable = shutil.which("kaggle")
    if executable:
        return [executable]
    return [sys.executable, "-m", "kaggle"]


KAGGLE_COMMAND = _resolve_kaggle_command()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def _metadata(dataset_id: str, *, kind: str) -> dict[str, Any]:
    if kind == "checkpoint":
        title = "ARC 2026 DRM Checkpoint"
        description = "Private pretrained DRM checkpoint for the ARC 2026 Kaggle runner."
        keywords = ["arc", "drm", "checkpoint"]
    else:
        title = "ARC 2026 DRM Wheelhouse"
        description = "Offline Python wheelhouse for the ARC 2026 DRM Kaggle runner."
        keywords = ["arc", "drm", "python", "wheels"]
    return {
        "id": dataset_id,
        "title": title,
        "subtitle": "",
        "description": description,
        "isPrivate": True,
        "licenses": [{"name": "CC0-1.0"}],
        "keywords": keywords,
    }


def _dataset_exists(dataset_id: str) -> bool:
    result = subprocess.run(
        [*KAGGLE_COMMAND, "datasets", "status", dataset_id],
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        return True
    combined = f"{result.stdout}\n{result.stderr}".lower()
    if "403" in combined or "forbidden" in combined:
        # Kaggle's status endpoint can return 403 for both a private dataset
        # and a slug that has not been created yet.  Resolve that ambiguity
        # through the authenticated "my datasets" listing before deciding
        # between create and version.
        slug = dataset_id.partition("/")[2] or dataset_id
        listing = subprocess.run(
            [
                *KAGGLE_COMMAND,
                "datasets",
                "list",
                "--mine",
                "--search",
                slug,
                "--csv",
            ],
            capture_output=True,
            text=True,
        )
        if listing.returncode != 0:
            detail = f"{listing.stdout}\n{listing.stderr}".strip()
            raise RuntimeError(
                f"Could not list authenticated Kaggle datasets for {dataset_id}: {detail}"
            )
        payload = listing.stdout.strip()
        if not payload or payload.lower().startswith("no datasets found"):
            return False
        rows = csv.DictReader(payload.splitlines())
        return any(row.get("ref") == dataset_id for row in rows)
    if "404" in combined or "not found" in combined:
        return False
    raise RuntimeError(
        f"Could not determine Kaggle dataset status for {dataset_id}: {combined.strip()}"
    )


def _upload(payload: Path, *, dataset_id: str, version_note: str, dir_mode: str = "tar") -> None:
    if _dataset_exists(dataset_id):
        command = [
            *KAGGLE_COMMAND,
            "datasets",
            "version",
            "-p",
            str(payload),
            "-m",
            version_note,
            "--dir-mode",
            dir_mode,
        ]
    else:
        command = [
            *KAGGLE_COMMAND,
            "datasets",
            "create",
            "-p",
            str(payload),
            "--dir-mode",
            dir_mode,
        ]
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def _stage_checkpoint(
    source: Path,
    payload: Path,
    dataset_id: str,
    *,
    config_name: str,
) -> None:
    if not source.is_file() or not source.name.startswith("step_"):
        raise ValueError(f"Expected a DRM step_* checkpoint file, got {source}")
    if source.stat().st_size <= 1024 * 1024:
        raise ValueError(f"DRM checkpoint is unexpectedly small: {source}")
    destination = payload / source.name
    _link_or_copy(source, destination)
    manifest = {
        "format_version": 1,
        "checkpoint": source.name,
        "kaggle_config_name": config_name,
        "bytes": source.stat().st_size,
        "sha256": _sha256(source),
    }
    (payload / "checkpoint_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (payload / "dataset-metadata.json").write_text(
        json.dumps(_metadata(dataset_id, kind="checkpoint"), indent=2) + "\n",
        encoding="utf-8",
    )


def _stage_wheelhouse(source: Path, payload: Path, dataset_id: str) -> None:
    wheels = sorted(source.glob("*.whl"))
    if not wheels:
        raise ValueError(f"No wheel files found under {source}")
    for wheel in wheels:
        # Keep wheels at the dataset root. ``--dir-mode zip`` would otherwise
        # turn a wheelhouse/ directory into wheelhouse.zip on Kaggle.
        _link_or_copy(wheel, payload / wheel.name)
    requirements = (
        Path(__file__).resolve().parent.parent
        / "drm"
        / "DenoisingRecursionModels"
        / "requirements-kaggle.txt"
    )
    shutil.copy2(requirements, payload / "requirements-kaggle.txt")
    (payload / "dataset-metadata.json").write_text(
        json.dumps(_metadata(dataset_id, kind="wheelhouse"), indent=2) + "\n",
        encoding="utf-8",
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="kind", required=True)

    checkpoint = subparsers.add_parser("checkpoint")
    checkpoint.add_argument("--source", type=Path, required=True)
    checkpoint.add_argument("--dataset-id", default=DEFAULT_MODEL_DATASET)
    checkpoint.add_argument(
        "--config-name",
        default=(
            "cfg_full_ttt_airv_support_w2048_c4_elastic_edit_attack_weight001_"
            "adamatan2_kaggle_eval"
        ),
        help="DRM evaluation config that is shape-compatible with this checkpoint.",
    )
    checkpoint.add_argument("--version-note", default="Update pretrained DRM checkpoint")

    wheelhouse = subparsers.add_parser("wheelhouse")
    wheelhouse.add_argument("--source", type=Path, default=Path("/tmp/arc2026-drm-wheelhouse"))
    wheelhouse.add_argument("--dataset-id", default=DEFAULT_WHEELHOUSE_DATASET)
    wheelhouse.add_argument("--version-note", default="Update DRM offline runtime wheelhouse")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    source = args.source.expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(source)
    if not setup_kaggle_credentials():
        return 1
    try:
        subprocess.run([*KAGGLE_COMMAND, "--version"], check=True)
    except (OSError, subprocess.CalledProcessError):
        print("Kaggle CLI is unavailable for this Python interpreter.", file=sys.stderr)
        return 1

    payload = Path(tempfile.mkdtemp(prefix=f"drm_{args.kind}_dataset_"))
    try:
        if args.kind == "checkpoint":
            _stage_checkpoint(
                source,
                payload,
                args.dataset_id,
                config_name=args.config_name,
            )
        else:
            _stage_wheelhouse(source, payload, args.dataset_id)
        _upload(
            payload,
            dataset_id=args.dataset_id,
            version_note=args.version_note,
        )
    finally:
        shutil.rmtree(payload, ignore_errors=True)
    print(f"Kaggle DRM {args.kind} dataset ready: {args.dataset_id}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
