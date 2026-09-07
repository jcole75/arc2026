#!/usr/bin/env python3
"""Create an immutable archive of the verified-stop counterfactual audit."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "eval_out/qwen38_verified_stop_counterfactual_20260902"
DEFAULT_DESTINATION = Path(
    "/media/jcole75/8T/arc2026-runs/qwen38_verified_stop_counterfactual_20260902"
)
PROVENANCE = (
    ROOT / "scripts/analyze_qwen38_verified_stop_counterfactual.py",
    ROOT / "scripts/eval_opencode_precommit_reconcile_arc2.py",
    ROOT / "src/modules/opencode_arc_runner.py",
    ROOT / "src/tests/test_eval_opencode_precommit_reconcile_arc2.py",
    ROOT / "docs/experiments/qwen38_natural_rl_token_efficiency_status_20260902.md",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION)
    args = parser.parse_args()

    source = args.source.resolve()
    destination = args.destination.resolve()
    report_path = source / "report.json"
    events_path = source / "source_events"
    if not report_path.is_file() or not events_path.is_dir():
        raise SystemExit("counterfactual source is incomplete")
    report = json.loads(report_path.read_text())
    if report.get("status") != "passed":
        raise SystemExit("refusing to archive a non-passing counterfactual")
    if destination.exists():
        raise SystemExit(f"destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = destination.with_name(f".{destination.name}.pending-{os.getpid()}")
    if pending.exists():
        shutil.rmtree(pending)
    pending.mkdir(parents=False)
    try:
        shutil.copy2(report_path, pending / "report.json")
        shutil.copytree(events_path, pending / "source_events")
        provenance_root = pending / "provenance"
        provenance_root.mkdir()
        provenance_rows = []
        for path in PROVENANCE:
            if not path.is_file():
                raise SystemExit(f"missing provenance file: {path}")
            target = provenance_root / path.name
            shutil.copy2(path, target)
            provenance_rows.append(
                {
                    "source": str(path),
                    "archive": str(target.relative_to(pending)),
                    "sha256": sha256(target),
                }
            )
        receipt = {
            "format_version": 1,
            "protocol": "qwen38-verified-stop-counterfactual-archive-v1",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "report_sha256": sha256(pending / "report.json"),
            "event_manifest_sha256": report["inputs"]["event_manifest_sha256"],
            "source_reference_archive": (
                "/media/jcole75/8T/arc2026-runs/"
                "qwen38_opencode_shortest120_timing_c8_gh200b_20260901"
            ),
            "provenance": provenance_rows,
        }
        write_json(pending / "ARCHIVE_RECEIPT.json", receipt)
        content_files = sorted(
            path
            for path in pending.rglob("*")
            if path.is_file() and path.name not in {"SHA256SUMS", "AUDIT_COMPLETE"}
        )
        sums = "".join(
            f"{sha256(path)}  {path.relative_to(pending)}\n" for path in content_files
        )
        (pending / "SHA256SUMS").write_text(sums)
        for line in sums.splitlines():
            expected, relative = line.split("  ", 1)
            if sha256(pending / relative) != expected:
                raise RuntimeError(f"archive verification failed: {relative}")
        write_json(
            pending / "AUDIT_COMPLETE",
            {
                "status": "passed",
                "sha256sums_sha256": sha256(pending / "SHA256SUMS"),
                "file_count": len(content_files),
            },
        )
        pending.replace(destination)
        for path in sorted(destination.rglob("*"), reverse=True):
            path.chmod(0o555 if path.is_dir() else 0o444)
        destination.chmod(0o555)
    except Exception:
        shutil.rmtree(pending, ignore_errors=True)
        raise
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
