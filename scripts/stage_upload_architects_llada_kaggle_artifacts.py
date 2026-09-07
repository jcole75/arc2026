#!/usr/bin/env python3
"""Stage and optionally upload the exact private LLaDA Kaggle artifact package."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
MODEL = Path(
    "/media/jcole75/8T/1aaa-2026-arc-data/work/hf_models/Fraser__LLaDA-8B-Recursive-ARC"
)
ADAPTER = ROOT / "work/staging/architects_llada_nvarc_v2_step16_adapter_20260831"
RUNTIME = ROOT / "work/runtime/llada_ttt_local3090_transformers457_peft020"
DATASET_REF = "jcole75/architects-llada-recursive-nvarc-v2-step16"
DATASET_TITLE = "Architects LLaDA Recursive NVARC v2 Step16"
PACKAGE_PURPOSE = "exact offline Kaggle L4 deployability gate for LLaDA plus rebuilt-NVARC-v2 step16 adapter"
ADAPTER_SOURCE = "rebuilt balanced NVARC-v2 persistent step16 rsLoRA"
EXPECTED_MODEL_BYTES = 13_960_604_928
EXPECTED_MODEL_SHA256 = "1ebfe2c41adc724c0a164e5ea1efbaabc4c89a0da6c51e74e4d51502218219e0"
EXPECTED_ADAPTER_MANIFEST_SHA256 = (
    "532eed6991669395e2758c29b9937cad0cdb3a50c037282b712450fb1ad8c934"
)
EXPECTED_RUNTIME_RECEIPT_SHA256 = (
    "f0caa4bc7e7c95f39f7ca5ef24163db3d0233a89f63e3271b10a8efa2b2c6052"
)
MODEL_FILES = (
    "README.md",
    "chat_template.jinja",
    "config.json",
    "configuration_llada.py",
    "configuration_recursive.py",
    "model.safetensors",
    "modeling_llada.py",
    "modeling_recursive.py",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
)
ADAPTER_FILES = (
    "README.md",
    "SHA256SUMS",
    "adapter_config.json",
    "adapter_model.safetensors",
    "checkpoint_receipt.json",
)
SOURCE_FILES = {
    "source__run_architects_llada_ttt_curve.py": ROOT / "scripts/run_architects_llada_ttt_curve.py",
    "source__architects_llada_runner.py": ROOT / "src/modules/architects_llada_runner.py",
    "source__grid_utils.py": ROOT / "src/modules/grid_utils.py",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def link_or_copy(source: Path, target: Path) -> None:
    if target.exists():
        raise FileExistsError(target)
    try:
        os.link(source, target)
    except OSError:
        temporary = target.with_name(target.name + ".tmp")
        shutil.copy2(source, temporary)
        temporary.replace(target)


def normalized_tar(source: Path, target: Path) -> None:
    temporary = target.with_name(target.name + ".tmp")
    with tarfile.open(temporary, "w") as archive:
        for path in [source, *sorted(source.rglob("*"))]:
            relative = Path("overlay") if path == source else Path("overlay") / path.relative_to(source)
            info = archive.gettarinfo(str(path), arcname=str(relative))
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            info.mtime = 0
            if info.isfile():
                with path.open("rb") as handle:
                    archive.addfile(info, handle)
            else:
                archive.addfile(info)
    temporary.replace(target)


def payload_manifest(stage: Path) -> dict[str, Any]:
    files = {}
    for path in sorted(stage.iterdir()):
        if not path.is_file() or path.name in {
            "PACKAGE_MANIFEST.json",
            "SHA256SUMS",
            "READY",
            "dataset-metadata.json",
        }:
            continue
        files[path.name] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
    return {
        "format_version": 1,
        "dataset_ref": DATASET_REF,
        "visibility": "private",
        "purpose": PACKAGE_PURPOSE,
        "model": {
            "name": "Fraser/LLaDA-8B-Recursive-ARC",
            "model_safetensors_bytes": EXPECTED_MODEL_BYTES,
            "model_safetensors_sha256": EXPECTED_MODEL_SHA256,
            "license": "MIT",
        },
        "adapter": {
            "source": ADAPTER_SOURCE,
            "source_manifest_sha256": EXPECTED_ADAPTER_MANIFEST_SHA256,
        },
        "runtime": {
            "transformers": "4.57.0",
            "peft": "0.20.0",
            "source_receipt_sha256": EXPECTED_RUNTIME_RECEIPT_SHA256,
        },
        "contains_query_labels": False,
        "files": files,
    }


def verify_stage(stage: Path) -> dict[str, Any]:
    manifest = json.loads((stage / "PACKAGE_MANIFEST.json").read_text(encoding="utf-8"))
    metadata = json.loads((stage / "dataset-metadata.json").read_text(encoding="utf-8"))
    expected_identity = {
        "dataset_ref": DATASET_REF,
        "visibility": "private",
        "purpose": PACKAGE_PURPOSE,
        "contains_query_labels": False,
    }
    for key, expected in expected_identity.items():
        if manifest.get(key) != expected:
            raise ValueError(f"package identity or label-safety drift: {key}")
    if metadata.get("id") != DATASET_REF or metadata.get("title") != DATASET_TITLE:
        raise ValueError("Kaggle dataset metadata identity drift")
    if metadata.get("licenses") != [{"name": "MIT"}]:
        raise ValueError("Kaggle dataset license drift")
    expected_model = {
        "name": "Fraser/LLaDA-8B-Recursive-ARC",
        "model_safetensors_bytes": EXPECTED_MODEL_BYTES,
        "model_safetensors_sha256": EXPECTED_MODEL_SHA256,
        "license": "MIT",
    }
    if manifest.get("model") != expected_model:
        raise ValueError("packaged LLaDA model identity drift")
    expected_adapter = {
        "source": ADAPTER_SOURCE,
        "source_manifest_sha256": EXPECTED_ADAPTER_MANIFEST_SHA256,
    }
    if manifest.get("adapter") != expected_adapter:
        raise ValueError("packaged adapter provenance drift")
    expected_runtime = {
        "transformers": "4.57.0",
        "peft": "0.20.0",
        "source_receipt_sha256": EXPECTED_RUNTIME_RECEIPT_SHA256,
    }
    if manifest.get("runtime") != expected_runtime:
        raise ValueError("packaged runtime provenance drift")
    for name, expected in manifest["files"].items():
        path = stage / name
        if path.stat().st_size != expected["bytes"] or sha256(path) != expected["sha256"]:
            raise ValueError(f"payload verification failed: {name}")
    lines = (stage / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    expected_names = sorted(["PACKAGE_MANIFEST.json", *manifest["files"]])
    found_names = []
    for line in lines:
        digest, name = line.split("  ", 1)
        found_names.append(name)
        if sha256(stage / name) != digest:
            raise ValueError(f"SHA256SUMS verification failed: {name}")
    if sorted(found_names) != expected_names:
        raise ValueError("SHA256SUMS file list drift")
    return manifest


def stage_package(stage: Path) -> dict[str, Any]:
    if stage.exists():
        if (stage / "READY").is_file():
            return verify_stage(stage)
        raise FileExistsError(f"refusing nonterminal stage: {stage}")
    if not str(stage.resolve()).startswith("/media/jcole75/8T/"):
        raise ValueError("large Kaggle stage must reside on /media/jcole75/8T")
    if (MODEL / "model.safetensors").stat().st_size != EXPECTED_MODEL_BYTES:
        raise ValueError("model byte size drift")
    if sha256(MODEL / "model.safetensors") != EXPECTED_MODEL_SHA256:
        raise ValueError("model hash drift")
    if sha256(ADAPTER / "SHA256SUMS") != EXPECTED_ADAPTER_MANIFEST_SHA256:
        raise ValueError("adapter manifest drift")
    if sha256(RUNTIME / "receipt.json") != EXPECTED_RUNTIME_RECEIPT_SHA256:
        raise ValueError("runtime receipt drift")

    temporary = stage.with_name(stage.name + f".partial.{os.getpid()}")
    temporary.mkdir(parents=True)
    try:
        for name in MODEL_FILES:
            link_or_copy(MODEL / name, temporary / name)
        for name in ADAPTER_FILES:
            link_or_copy(ADAPTER / name, temporary / f"adapter__{name}")
        for name, source in SOURCE_FILES.items():
            link_or_copy(source, temporary / name)
        normalized_tar(RUNTIME / "overlay", temporary / "runtime_overlay.tar")
        link_or_copy(RUNTIME / "receipt.json", temporary / "runtime_receipt.json")
        atomic_json(
            temporary / "dataset-metadata.json",
            {
                "title": DATASET_TITLE,
                "id": DATASET_REF,
                "licenses": [{"name": "MIT"}],
            },
        )
        manifest = payload_manifest(temporary)
        atomic_json(temporary / "PACKAGE_MANIFEST.json", manifest)
        sum_names = sorted(["PACKAGE_MANIFEST.json", *manifest["files"]])
        (temporary / "SHA256SUMS").write_text(
            "".join(f"{sha256(temporary / name)}  {name}\n" for name in sum_names),
            encoding="utf-8",
        )
        (temporary / "READY").write_text(f"{time.time()}\n", encoding="utf-8")
        verify_stage(temporary)
        temporary.replace(stage)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return verify_stage(stage)


def upload(stage: Path) -> None:
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    manifest = verify_stage(stage)
    search = DATASET_REF.split("/", 1)[1]

    def current() -> Any | None:
        return next(
            (
                value
                for value in (api.dataset_list(search=search, mine=True) or [])
                if value is not None and value.ref == DATASET_REF
            ),
            None,
        )

    remote = current()
    created_now = remote is None
    if created_now:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "kaggle",
                "datasets",
                "create",
                "-p",
                str(stage),
                "-r",
                "skip",
            ],
            check=True,
        )
    mandatory_names = {
        "model.safetensors",
        "adapter__adapter_model.safetensors",
        "runtime_overlay.tar",
    }
    mandatory_bytes = sum(int(manifest["files"][name]["bytes"]) for name in mandatory_names)
    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline:
        remote = current()
        if remote is not None and int(remote.total_bytes) >= mandatory_bytes:
            break
        time.sleep(15)
    if remote is None or int(remote.total_bytes) < mandatory_bytes:
        raise RuntimeError("remote private dataset did not reach the mandatory payload byte floor")
    if remote.is_private is not True:
        raise RuntimeError("remote LLaDA dataset is not private")
    atomic_json(
        stage / "UPLOAD_RECEIPT.json",
        {
            "dataset_ref": DATASET_REF,
            "created_now": created_now,
            "remote_version": int(remote.current_version_number),
            "remote_total_bytes": int(remote.total_bytes),
            "mandatory_payload_bytes": mandatory_bytes,
            "remote_is_private": bool(remote.is_private),
            "file_level_verification": (
                "deferred_to_offline_kernel_mount because the list-files endpoint returns 403 "
                "for this account"
            ),
            "verified_at_unix": time.time(),
        },
    )


def main() -> int:
    global ADAPTER
    global ADAPTER_SOURCE
    global DATASET_REF
    global DATASET_TITLE
    global EXPECTED_ADAPTER_MANIFEST_SHA256
    global PACKAGE_PURPOSE

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-dir", type=Path, required=True)
    parser.add_argument("--adapter-dir", type=Path, default=ADAPTER)
    parser.add_argument("--adapter-manifest-sha256", default=EXPECTED_ADAPTER_MANIFEST_SHA256)
    parser.add_argument("--adapter-source", default=ADAPTER_SOURCE)
    parser.add_argument("--dataset-ref", default=DATASET_REF)
    parser.add_argument("--dataset-title", default=DATASET_TITLE)
    parser.add_argument("--purpose", default=PACKAGE_PURPOSE)
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    if args.dataset_ref.count("/") != 1 or not args.dataset_ref.startswith("jcole75/"):
        raise SystemExit("dataset ref must be an exact private jcole75 slug")
    ADAPTER = args.adapter_dir.resolve()
    EXPECTED_ADAPTER_MANIFEST_SHA256 = str(args.adapter_manifest_sha256)
    ADAPTER_SOURCE = str(args.adapter_source)
    DATASET_REF = str(args.dataset_ref)
    DATASET_TITLE = str(args.dataset_title)
    PACKAGE_PURPOSE = str(args.purpose)
    manifest = stage_package(args.stage_dir)
    print(json.dumps({"stage": str(args.stage_dir), "files": len(manifest["files"])}, sort_keys=True))
    if args.upload:
        upload(args.stage_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
