#!/usr/bin/env python3
"""Export and push a Kaggle kernel bundle."""

from __future__ import annotations

import argparse
import copy
from datetime import timedelta, timezone
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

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
from upload_to_kaggle import PROJECT_ROOT, setup_kaggle_credentials


DEFAULT_TITLE = "ARC Prize 2026 - Jack Cole"
DEFAULT_COMPETITION_SOURCE = "arc-prize-2026-arc-agi-2"
DEFAULT_UNSLOTH_UTILITY_KERNEL_SOURCE = "sorokin/pip-install-unsloth-flash-patch"
DEFAULT_UNSLOTH_UTILITY_DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "320043e14c68293f1c946585b9257123385205a58af4b94b17d31868cae4e868"
)
KAGGLE_CMD = [sys.executable, "-m", "kaggle"]
_KAGGLE_CODE_URL_RE = re.compile(
    r"https?://(?:www\.)?kaggle\.com/code/"
    r"(?P<owner>[A-Za-z0-9][A-Za-z0-9_-]*)/"
    r"(?P<slug>[A-Za-z0-9][A-Za-z0-9_-]*)"
    r"(?=$|[\s/?#.,;:!)]|\x1b)",
    re.IGNORECASE,
)


def _fetch_gpu_quota_snapshot() -> dict[str, float | str | None]:
    """Read authoritative Kaggle GPU quota, including currently reserved time.

    Kaggle currently serializes exact whole-second durations without the
    fractional component expected by kagglesdk 0.1.x. Patch that deserializer
    only for this call and restore it immediately afterward.
    """
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kaggle_object import TimeDeltaSerializer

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
        response = api.quota_view()
    finally:
        TimeDeltaSerializer._from_dict_value = staticmethod(original)

    quota = response.gpu_quota
    if quota is None or quota.time_used is None or quota.total_time_allowed is None:
        raise RuntimeError("Kaggle returned no complete GPU quota record")
    used = quota.time_used.total_seconds() / 3600.0
    reserved = (
        quota.time_reserved.total_seconds() / 3600.0
        if quota.time_reserved is not None
        else 0.0
    )
    total = quota.total_time_allowed.total_seconds() / 3600.0
    refresh = response.quota_refresh_time
    if refresh is not None and refresh.tzinfo is None:
        refresh = refresh.replace(tzinfo=timezone.utc)
    return {
        "used_gpu_hours": used,
        "reserved_gpu_hours": reserved,
        "total_gpu_hours": total,
        "remaining_unreserved_gpu_hours": max(0.0, total - used - reserved),
        "refresh_at": refresh.isoformat() if refresh is not None else None,
    }


def _run_kaggle(args: list[str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run([*KAGGLE_CMD, *args], **kwargs)


def _resolve_pushed_kernel_id(
    requested_kernel_id: str,
    stdout: str | None,
    stderr: str | None,
) -> str:
    """Resolve the id that Kaggle actually assigned after a successful push.

    ``kernels push`` can accept a requested metadata id while deriving the
    remote slug from the human-readable title.  The CLI then prints a
    ``/code/<owner>/<slug>`` URL, but a later pull of the requested id fails.
    Prefer a URL on the success line, fall back to any code URL in the output,
    and retain the requested id for older/noisy CLI versions that print none.
    """
    output = f"{stdout or ''}\n{stderr or ''}"
    successful_lines = [
        line for line in output.splitlines() if "successfully pushed" in line.lower()
    ]
    for line in reversed(successful_lines):
        matches = list(_KAGGLE_CODE_URL_RE.finditer(line))
        if matches:
            match = matches[-1]
            return f"{match.group('owner')}/{match.group('slug')}"

    matches = list(_KAGGLE_CODE_URL_RE.finditer(output))
    if matches:
        match = matches[-1]
        return f"{match.group('owner')}/{match.group('slug')}"
    return requested_kernel_id


def _ensure_kaggle_module_cli() -> bool:
    try:
        result = _run_kaggle(["--version"], capture_output=True, text=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print(
            f"❌ Kaggle CLI module not available for {sys.executable}. "
            "Install with: python -m pip install --upgrade kaggle kagglesdk"
        )
        return False
    print(f"✓ {result.stdout.strip()} via {' '.join(KAGGLE_CMD)}")
    return True


def _kernels_push_supports_accelerator() -> bool:
    try:
        result = _run_kaggle(
            ["kernels", "push", "-h"],
            capture_output=True,
            text=True,
            check=True,
        )
    except subprocess.CalledProcessError:
        return False
    help_text = f"{result.stdout}\n{result.stderr}"
    return "--accelerator" in help_text


def _pull_remote_kernel_metadata(kernel_id: str) -> tuple[dict, str | None]:
    temp_dir = Path(tempfile.mkdtemp(prefix="arc2026_kernel_verify_"))
    try:
        _run_kaggle(
            ["kernels", "pull", kernel_id, "-p", str(temp_dir), "-m"],
            capture_output=True,
            text=True,
            check=True,
        )
        metadata_path = temp_dir / "kernel-metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(f"Remote pull did not create {metadata_path}")
        metadata = json.loads(metadata_path.read_text())
        notebook_accelerator = None
        code_file = metadata.get("code_file")
        if isinstance(code_file, str):
            notebook_path = temp_dir / code_file
            if notebook_path.exists():
                pulled_code = notebook_path.read_text()
                metadata["_pulled_code_text"] = pulled_code
                try:
                    notebook = json.loads(pulled_code)
                except json.JSONDecodeError:
                    # Kaggle can canonicalize a pushed script kernel to an
                    # ``.ipynb`` filename while returning the original plain
                    # Python source. In that case machine_shape is the only
                    # applicable accelerator metadata.
                    metadata["_pulled_code_is_plain_script"] = True
                else:
                    metadata["_pulled_notebook"] = notebook
                    kaggle_meta = notebook.get("metadata", {}).get("kaggle", {})
                    if isinstance(kaggle_meta, dict):
                        notebook_accelerator = kaggle_meta.get("accelerator")
        return metadata, notebook_accelerator
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def _metadata_bool(value: object) -> bool | None:
    """Normalize Kaggle's observed bool-or-lowercase-string serialization."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in {"true", "false"}:
        return value.lower() == "true"
    return None


def _metadata_sources(value: object) -> list[str] | None:
    """Normalize Kaggle's observed one-source string or source-list form."""
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return list(value)
    return None


def _notebook_with_canonical_sources(notebook: object) -> object:
    """Canonicalize only the known cell ``source`` string/list variation."""
    normalized = copy.deepcopy(notebook)
    if not isinstance(normalized, dict) or not isinstance(normalized.get("cells"), list):
        return normalized
    for cell in normalized["cells"]:
        if not isinstance(cell, dict) or "source" not in cell:
            continue
        source = cell["source"]
        if isinstance(source, list) and all(isinstance(part, str) for part in source):
            cell["source"] = "".join(source)
    return normalized


def _verify_remote_kernel_bundle(  # noqa: PLR0912
    bundle_path: Path,
    remote_metadata: dict,
    remote_notebook_accelerator: str | None,
    *,
    expected_kernel_id: str | None = None,
) -> list[str]:
    """Return fail-closed post-push verification errors for the pulled kernel.

    Kaggle may canonicalize the requested id from the pushed title.  When the
    caller obtained that canonical id from the CLI's success URL, use it for
    the identity check while retaining the exported metadata for every other
    field.
    """
    expected_metadata = json.loads((bundle_path / "kernel-metadata.json").read_text())
    errors: list[str] = []
    for key in ("id", "title", "language", "kernel_type"):
        expected_value = (
            expected_kernel_id if key == "id" and expected_kernel_id is not None else expected_metadata.get(key)
        )
        if remote_metadata.get(key) != expected_value:
            errors.append(
                f"{key}: expected {expected_value!r}, "
                f"got {remote_metadata.get(key)!r}"
            )
    for key in ("is_private", "enable_internet", "enable_gpu", "enable_tpu"):
        expected = _metadata_bool(expected_metadata.get(key))
        observed = _metadata_bool(remote_metadata.get(key))
        if observed is None or observed != expected:
            errors.append(f"{key}: expected {expected!r}, got {remote_metadata.get(key)!r}")
    for key in (
        "competition_sources",
        "dataset_sources",
        "kernel_sources",
        "model_sources",
    ):
        expected = _metadata_sources(expected_metadata.get(key))
        observed = _metadata_sources(remote_metadata.get(key))
        if observed is None or sorted(observed) != sorted(expected or []):
            errors.append(f"{key}: expected {expected!r}, got {remote_metadata.get(key)!r}")
    expected_shape = expected_metadata.get("machine_shape")
    observed_shape = remote_metadata.get("machine_shape")
    # Kaggle serializes a CPU notebook's absent machine shape as the string
    # "None" on pull.  This exception must not weaken GPU shape checks.
    cpu_shape_omitted = expected_shape is None and observed_shape in (None, "None")
    if observed_shape != expected_shape and not cpu_shape_omitted:
        errors.append(
            "machine_shape: "
            f"expected {expected_shape!r}, got {observed_shape!r}"
        )

    expected_docker = expected_metadata.get("docker_image")
    remote_docker = remote_metadata.get("docker_image")
    # A requested digest is part of the contract.  With no override, Kaggle
    # injects its selected base-image digest into pulled metadata.
    if expected_docker is not None and remote_docker != expected_docker:
        errors.append(
            f"docker_image: expected {expected_docker!r}, got {remote_docker!r}"
        )

    expected_pinning = expected_metadata.get("docker_image_pinning_type")
    remote_pinning = remote_metadata.get("docker_image_pinning_type")
    # Kaggle currently omits the input-only ``original`` pinning field on pull;
    # the exact digest check above still proves which immutable image was used.
    omitted_original_pin = (
        expected_pinning == "original"
        and remote_pinning is None
        and expected_docker is not None
        and remote_docker == expected_docker
    )
    if (
        expected_pinning is not None
        and remote_pinning != expected_pinning
        and not omitted_original_pin
    ):
        errors.append(
            "docker_image_pinning_type: "
            f"expected {expected_pinning!r}, got {remote_pinning!r}"
        )

    code_file = expected_metadata.get("code_file")
    local_code_path = bundle_path / str(code_file)
    if not local_code_path.is_file():
        errors.append(f"local exported code file missing: {code_file!r}")
        return errors
    if expected_metadata.get("kernel_type") == "notebook":
        try:
            local_notebook = json.loads(local_code_path.read_text())
        except json.JSONDecodeError as exc:
            errors.append(f"local exported notebook is invalid JSON: {exc}")
        else:
            remote_notebook = remote_metadata.get("_pulled_notebook")
            if remote_notebook is None:
                errors.append("pulled remote code is not a JSON notebook")
            elif _notebook_with_canonical_sources(remote_notebook) != (
                _notebook_with_canonical_sources(local_notebook)
            ):
                errors.append("pulled remote notebook differs from exported local notebook")
            expected_accelerator = (
                local_notebook.get("metadata", {}).get("kaggle", {}).get("accelerator")
            )
            if remote_notebook_accelerator != expected_accelerator:
                errors.append(
                    "notebook accelerator: "
                    f"expected {expected_accelerator!r}, got {remote_notebook_accelerator!r}"
                )
    elif remote_metadata.get("_pulled_code_text") != local_code_path.read_text():
        errors.append("pulled remote script differs from exported local script")
    return errors


def _needs_unsloth_utility_source(source: Path) -> bool:
    try:
        text = source.read_text(errors="ignore")
    except OSError:
        return False
    return (
        "NVARC_REQUIRE_UNSLOTH_UTILITY_SOURCE" in text
        and "pip-install-unsloth-flash-patch" in text
    )


def _with_required_kernel_sources(source: Path, kernel_sources: list[str]) -> list[str]:
    if not _needs_unsloth_utility_source(source):
        return kernel_sources
    if DEFAULT_UNSLOTH_UTILITY_KERNEL_SOURCE in kernel_sources:
        return kernel_sources
    print(f"Adding required kernel source: {DEFAULT_UNSLOTH_UTILITY_KERNEL_SOURCE}")
    return [*kernel_sources, DEFAULT_UNSLOTH_UTILITY_KERNEL_SOURCE]


def _resolve_docker_image_args(
    source: Path,
    docker_image: str | None,
    pinning_type: str | None,
) -> tuple[str | None, str | None]:
    if not _needs_unsloth_utility_source(source) or docker_image:
        return docker_image, pinning_type
    print(f"Pinning required utility-runtime Docker image: {DEFAULT_UNSLOTH_UTILITY_DOCKER_IMAGE}")
    return DEFAULT_UNSLOTH_UTILITY_DOCKER_IMAGE, pinning_type or "original"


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
    parser.add_argument("--public", action="store_true", help="Push kernel as public.")
    parser.add_argument(
        "--timeout",
        type=int,
        default=None,
        help="Optional maximum Kaggle kernel execution time in seconds.",
    )
    parser.add_argument("--accelerator", default=None, help="Optional accelerator override for kaggle kernels push.")
    parser.add_argument(
        "--min-remaining-gpu-hours",
        type=float,
        default=None,
        help=(
            "Fail before export/push unless authoritative unreserved GPU quota "
            "is at least this many hours."
        ),
    )
    return parser.parse_args()


def main() -> int:  # noqa: PLR0912
    args = parse_args()

    if not setup_kaggle_credentials():
        return 1
    if not _ensure_kaggle_module_cli():
        return 1

    minimum_quota = getattr(args, "min_remaining_gpu_hours", None)
    if minimum_quota is not None:
        if minimum_quota < 0:
            print("❌ --min-remaining-gpu-hours must be non-negative")
            return 1
        try:
            quota_snapshot = _fetch_gpu_quota_snapshot()
        except Exception as exc:
            print(f"❌ Could not verify authoritative Kaggle GPU quota: {exc}")
            return 1
        print("Kaggle GPU quota:", json.dumps(quota_snapshot, sort_keys=True))
        remaining = float(quota_snapshot["remaining_unreserved_gpu_hours"])
        if remaining < minimum_quota:
            print(
                "❌ Refusing GPU kernel push: "
                f"{remaining:.6f} unreserved hours remain, below required "
                f"{minimum_quota:.6f}."
            )
            return 1

    source = (PROJECT_ROOT / args.source).resolve()
    if not source.exists():
        print(f"❌ Source not found: {source}")
        return 1

    kernel_sources = _with_required_kernel_sources(source, args.kernel_sources or [])
    docker_image, docker_image_pinning_type = _resolve_docker_image_args(
        source,
        args.docker_image,
        args.docker_image_pinning_type,
    )

    if not args.cpu and not args.tpu:
        effective_machine_shape = normalize_kernel_accelerator(args.machine_shape)
        effective_accelerator = normalize_kernel_accelerator(args.accelerator) or effective_machine_shape
        effective_machine_shape = effective_machine_shape or effective_accelerator
    else:
        effective_machine_shape = None
        effective_accelerator = None
    bundle_path = export_kernel_bundle(
        source=source,
        output_dir=(PROJECT_ROOT / args.output_dir).resolve(),
        kernel_id=args.kernel_id,
        title=args.title,
        competition_sources=args.competition_sources or [DEFAULT_COMPETITION_SOURCE],
        dataset_sources=args.dataset_sources
        or (
            []
            if args.no_default_datasets
            else [load_dataset_id(), *DEFAULT_MODEL_AND_DATASET_SOURCES]
        ),
        kernel_sources=kernel_sources,
        model_sources=resolve_model_sources(args.model_sources, args.no_default_models),
        machine_shape=effective_machine_shape,
        notebook_accelerator=normalize_notebook_accelerator(effective_accelerator),
        enable_gpu=not args.cpu and not args.tpu,
        enable_tpu=args.tpu,
        enable_internet=not args.offline,
        is_private=not args.public,
        docker_image=docker_image,
        docker_image_pinning_type=docker_image_pinning_type,
    )

    metadata_file = bundle_path / "kernel-metadata.json"
    if metadata_file.exists():
        print(f"\n--- kernel-metadata.json ---\n{metadata_file.read_text()}----------------------------\n")

    cmd = ["kernels", "push", "-p", str(bundle_path)]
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
        result = _run_kaggle(cmd, capture_output=True, text=True, check=True)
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

    verification_kernel_id = _resolve_pushed_kernel_id(args.kernel_id, stdout, stderr)
    if verification_kernel_id != args.kernel_id:
        print(
            "Kaggle returned canonical kernel id "
            f"{verification_kernel_id}; using it for remote verification."
        )
    try:
        remote_metadata, remote_notebook_accelerator = _pull_remote_kernel_metadata(
            verification_kernel_id
        )
    except Exception as exc:
        print(f"❌ Could not verify pulled remote kernel after push: {exc}")
        return 1
    print(f"Remote machine_shape: {remote_metadata.get('machine_shape')}")
    print(f"Remote notebook accelerator: {remote_notebook_accelerator}")
    print(f"Remote is_private: {remote_metadata.get('is_private')}")
    print(f"Remote enable_internet: {remote_metadata.get('enable_internet')}")
    print(f"Remote docker_image: {remote_metadata.get('docker_image')}")
    verification_errors = _verify_remote_kernel_bundle(
        bundle_path,
        remote_metadata,
        remote_notebook_accelerator,
        expected_kernel_id=verification_kernel_id,
    )
    if verification_errors:
        print("❌ Pulled remote kernel does not match the exact exported bundle:")
        for error in verification_errors:
            print(f"  - {error}")
        print("Do not submit this version.")
        return 1

    print(f"✓ Kernel pushed from {bundle_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
