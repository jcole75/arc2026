#!/usr/bin/env python3
"""Derive the early-stop LLaDA package from the frozen step-8 package."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import time


ROOT = Path("/home/jcole75/arc2026")
SOURCE = Path(
    "/media/jcole75/8T/arc2026-kaggle-staging/"
    "architects-llada-recursive-nvarc-v2-seed20260901-step8"
)
DESTINATION = Path(
    "/media/jcole75/8T/arc2026-kaggle-staging/"
    "architects-llada-recursive-nvarc-v2-seed20260901-step8-earlystop"
)
RUNNER = ROOT / "scripts/run_architects_llada_ttt_curve.py"
DATASET_REF = (
    "jcole75/architects-llada-recursive-nvarc-v2-seed20260901-step8-earlystop"
)
DATASET_TITLE = "Architects LLaDA Recursive NVARC v2 Step8 Earlystop"
SOURCE_MANIFEST_SHA = "e93617ee0417cf5eb6ecae589d1f6bec9e2b280f95ae8908aa98548ed6c2eef7"
RUNNER_SHA = "95b1993592181470bd769423d1f1df197da886f1067b4faa946e347e37c287cd"
EARLY_STOP_ARCHIVE_MANIFEST_SHA = (
    "5e20b752a6471e327b2aad225b5617382feacd4b8bc5350063a86557d28cdfca"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def link_or_copy(source: Path, target: Path) -> None:
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def main() -> int:
    if sha256(SOURCE / "PACKAGE_MANIFEST.json") != SOURCE_MANIFEST_SHA:
        raise SystemExit("source package manifest drift")
    if sha256(RUNNER) != RUNNER_SHA:
        raise SystemExit("validated early-stop runner drift")
    if DESTINATION.exists():
        raise SystemExit(f"refusing existing destination: {DESTINATION}")

    temporary = DESTINATION.with_name(DESTINATION.name + f".partial.{os.getpid()}")
    temporary.mkdir(parents=True)
    try:
        source_manifest = json.loads(
            (SOURCE / "PACKAGE_MANIFEST.json").read_text(encoding="utf-8")
        )
        for name in sorted(source_manifest["files"]):
            if name == "source__run_architects_llada_ttt_curve.py":
                shutil.copy2(RUNNER, temporary / name)
            else:
                link_or_copy(SOURCE / name, temporary / name)

        manifest = source_manifest
        manifest["dataset_ref"] = DATASET_REF
        manifest["purpose"] = (
            "exact private offline Kaggle package for the independently replicated "
            "LLaDA seed20260901 step8 adapter with label-free zero-shot-agreement "
            "TTT early stopping"
        )
        manifest["early_stop"] = {
            "enabled_by_plan": True,
            "predicate": "all valid zero-shot candidates agree for every query",
            "fallback": "run the complete frozen TTT schedule on any disagreement",
            "same_host_validation_archive_manifest_sha256": (
                EARLY_STOP_ARCHIVE_MANIFEST_SHA
            ),
            "same_host_task85_saved_fraction": 0.5952781232376452,
            "semantic_outputs_preserved": True,
            "uses_query_labels": False,
        }
        manifest["files"]["source__run_architects_llada_ttt_curve.py"] = {
            "bytes": (temporary / "source__run_architects_llada_ttt_curve.py").stat().st_size,
            "sha256": RUNNER_SHA,
        }
        atomic_json(temporary / "PACKAGE_MANIFEST.json", manifest)
        atomic_json(
            temporary / "dataset-metadata.json",
            {
                "title": DATASET_TITLE,
                "id": DATASET_REF,
                "licenses": [{"name": "MIT"}],
            },
        )
        names = sorted(["PACKAGE_MANIFEST.json", *manifest["files"]])
        (temporary / "SHA256SUMS").write_text(
            "".join(f"{sha256(temporary / name)}  {name}\n" for name in names),
            encoding="utf-8",
        )
        (temporary / "READY").write_text(f"{time.time()}\n", encoding="utf-8")
        for line in (temporary / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split("  ", 1)
            if sha256(temporary / name) != digest:
                raise SystemExit(f"derived payload verification failed: {name}")
        temporary.replace(DESTINATION)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

    print(
        json.dumps(
            {
                "stage": str(DESTINATION),
                "package_manifest_sha256": sha256(
                    DESTINATION / "PACKAGE_MANIFEST.json"
                ),
                "sha256sums_sha256": sha256(DESTINATION / "SHA256SUMS"),
                "runner_sha256": sha256(
                    DESTINATION / "source__run_architects_llada_ttt_curve.py"
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
