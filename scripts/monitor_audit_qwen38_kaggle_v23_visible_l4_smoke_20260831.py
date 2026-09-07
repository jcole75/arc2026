#!/usr/bin/env python3
"""Freeze and independently audit the exact v23 Kaggle visible L4 smoke.

The monitor never submits or retries a kernel.  It waits for the already
pushed private version, pulls the exact saved source and visible output, runs
the preregistered host-side scorer, and makes one immutable local archive.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import time
from typing import Any


PROJECT = Path(__file__).resolve().parents[1]
KAGGLE_PYTHON = PROJECT / ".venv/bin/python"
SLUG = "jcole75/opencode-qwen3-8-l4x4-v23-coverage"
ROOT = PROJECT / "eval_out/qwen38_kaggle_v23_visible_l4_smoke_20260831"
ARCHIVE = Path(
    "/media/jcole75/8T/arc2026-runs/qwen38_kaggle_v23_visible_l4_smoke_20260831"
)
AUTHORIZATION = (
    PROJECT / "eval_out/qwen38_kaggle_v23_visible_smoke_push_authorization_20260831.json"
)
NOTEBOOK = (
    PROJECT
    / "notebooks/arc2026-opencode-qwen38-l4x4-standalone-v23-coverage-kaggle.ipynb"
)
PLAN = (
    PROJECT
    / "docs/experiments/qwen38_kaggle_v23_standard_noprecommit_1200_plan_20260830.json"
)
EVALUATOR = PROJECT / "scripts/evaluate_qwen38_kaggle_v23_actual_l4_gate.py"
SOLUTIONS = PROJECT / "data/arc-agi-2_evaluation_solutions.json"
EXPECTED_HASHES = {
    AUTHORIZATION: "1898ddd5c2d210094683113fe92d9bc8f0e3ac0a6e00d18fdc9e5d0a63da229b",
    NOTEBOOK: "edd5f5e4ad6cb882e276a9eec3b3aaa20d961245a3f73a2f16b26e34f02e3555",
    PLAN: "08b9113cf3b198c308ea094a1471a47c8de902b9e53067ca4b480f74d45a786b",
    EVALUATOR: "aa686c0b42a6dabc1f9b41cb6ff98cf32a9ba8f9e92b438c98a8520cdaa51247",
}
TERMINAL = {
    "COMPLETE",
    "ERROR",
    "FAILED",
    "CANCELLED",
    # Kaggle can leave an explicitly stopped session in this acknowledged
    # terminal handshake rather than subsequently returning CANCELLED.
    "CANCEL_ACKNOWLEDGED",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _command(args: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        args,
        cwd=PROJECT,
        check=False,
        text=True,
        capture_output=True,
    )
    if check and result.returncode:
        raise RuntimeError(
            f"command failed rc={result.returncode}: {args!r}\n"
            f"stdout={result.stdout}\nstderr={result.stderr}"
        )
    return result


def _status() -> tuple[str, str]:
    result = _command(
        [str(KAGGLE_PYTHON), "-m", "kaggle", "kernels", "status", SLUG]
    )
    text = (result.stdout + "\n" + result.stderr).strip()
    match = re.search(r'KernelWorkerStatus\.([A-Z_]+)|status\s+"([A-Z_]+)"', text)
    if not match:
        raise RuntimeError(f"could not parse Kaggle status: {text}")
    return next(group for group in match.groups() if group), text


def _cell_source_sha(notebook: dict[str, Any]) -> str:
    source = "".join(
        "".join(cell.get("source") or [])
        if isinstance(cell.get("source"), list)
        else str(cell.get("source") or "")
        for cell in notebook.get("cells") or []
    )
    return hashlib.sha256(source.encode()).hexdigest()


def _verify_remote_source(source_dir: Path) -> dict[str, Any]:
    metadata = json.loads((source_dir / "kernel-metadata.json").read_text())
    if metadata.get("id") != SLUG:
        raise RuntimeError("pulled kernel id mismatch")
    if metadata.get("machine_shape") != "NvidiaL4":
        raise RuntimeError("pulled kernel is not NvidiaL4")
    if metadata.get("is_private") is not True or metadata.get("enable_internet") is not False:
        raise RuntimeError("pulled kernel privacy/internet metadata mismatch")
    code_file = source_dir / str(metadata.get("code_file"))
    notebook = json.loads(code_file.read_text())
    kaggle = (notebook.get("metadata") or {}).get("kaggle") or {}
    if kaggle.get("accelerator") != "nvidiaL4" or kaggle.get("isInternetEnabled") is not False:
        raise RuntimeError("pulled notebook runtime metadata mismatch")
    arc = (notebook.get("metadata") or {}).get("arc2026_v23_coverage") or {}
    if arc.get("plan_sha256") != EXPECTED_HASHES[PLAN]:
        raise RuntimeError("pulled notebook plan hash mismatch")
    cell_sha = _cell_source_sha(notebook)
    if cell_sha != "6e64541f3c84cc23028712ae026ad194e81c3568187c95040eae9d5d07dc6fcf":
        raise RuntimeError("pulled notebook cell-source hash mismatch")
    return {
        "kernel_metadata": metadata,
        "code_file": str(code_file.relative_to(source_dir)),
        "notebook_sha256": _sha256(code_file),
        "cell_source_sha256": cell_sha,
        "arc2026_v23_coverage": arc,
    }


def _make_manifest(root: Path) -> str:
    rows = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        if path.name in {"SHA256SUMS", "AUDIT_COMPLETE.json"}:
            continue
        rows.append(f"{_sha256(path)}  ./{path.relative_to(root)}\n")
    manifest = root / "SHA256SUMS"
    manifest.write_text("".join(rows))
    return _sha256(manifest)


def _freeze_archive(root: Path, terminal_status: str, approved: bool) -> None:
    if ARCHIVE.exists():
        raise RuntimeError(f"immutable archive already exists: {ARCHIVE}")
    ARCHIVE.mkdir(parents=True)
    for item in root.iterdir():
        destination = ARCHIVE / item.name
        if item.is_dir():
            shutil.copytree(item, destination)
        else:
            shutil.copy2(item, destination)
    for source in (AUTHORIZATION, NOTEBOOK, PLAN, EVALUATOR, Path(__file__)):
        shutil.copy2(source, ARCHIVE / source.name)
    sums_sha = _make_manifest(ARCHIVE)
    _write_json(
        ARCHIVE / "AUDIT_COMPLETE.json",
        {
            "protocol": "qwen38-kaggle-v23-visible-l4-smoke-audit-complete-v1",
            "completed_at_unix": time.time(),
            "kernel_status": terminal_status,
            "quality_gate_approved": approved,
            "submission_authorized": False,
            "sha256sums_sha256": sums_sha,
        },
    )
    for path in sorted(ARCHIVE.rglob("*"), reverse=True):
        mode = path.stat().st_mode
        path.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    ARCHIVE.chmod(ARCHIVE.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def main() -> int:  # noqa: PLR0912
    if ARCHIVE.exists():
        raise SystemExit("immutable archive already exists")
    history: list[dict[str, Any]] = []
    if ROOT.exists():
        # Support a fail-closed restart when the status vocabulary changes
        # after a run has begun.  Never resume over partially pulled or scored
        # artifacts: only the append-only status history may already exist.
        existing = {path.name for path in ROOT.iterdir()}
        if existing.difference({"status_history.json"}):
            raise SystemExit(f"monitor root is not safely resumable: {sorted(existing)}")
        status_history = ROOT / "status_history.json"
        if status_history.is_file():
            loaded = json.loads(status_history.read_text())
            if not isinstance(loaded, list):
                raise SystemExit("status history is not a list")
            history = loaded
    for path, expected in EXPECTED_HASHES.items():
        actual = _sha256(path)
        if actual != expected:
            raise SystemExit(f"input hash mismatch for {path}: {actual}")
    authorization = json.loads(AUTHORIZATION.read_text())
    if not (
        authorization.get("approved") is True
        and authorization.get("decision") == "push_visible_smoke_only"
        and authorization.get("submission_authorized") is False
    ):
        raise SystemExit("visible-smoke-only authorization is not exact")

    ROOT.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + 4_200
    while True:
        status, raw = _status()
        history.append({"observed_unix": time.time(), "status": status, "raw": raw})
        _write_json(ROOT / "status_history.json", history)
        print(f"{time.strftime('%FT%TZ', time.gmtime())} status={status}", flush=True)
        if status in TERMINAL:
            break
        if time.monotonic() >= deadline:
            status = "MONITOR_TIMEOUT"
            break
        time.sleep(30)

    source_dir = ROOT / "remote_source"
    output_dir = ROOT / "visible_output"
    source_dir.mkdir()
    output_dir.mkdir()
    source_pull = _command(
        [
            str(KAGGLE_PYTHON),
            "-m",
            "kaggle",
            "kernels",
            "pull",
            SLUG,
            "-p",
            str(source_dir),
            "-m",
        ],
        check=False,
    )
    (ROOT / "source_pull.stdout.txt").write_text(source_pull.stdout)
    (ROOT / "source_pull.stderr.txt").write_text(source_pull.stderr)
    output_pull = _command(
        [
            str(KAGGLE_PYTHON),
            "-m",
            "kaggle",
            "kernels",
            "output",
            SLUG,
            "-p",
            str(output_dir),
        ],
        check=False,
    )
    (ROOT / "output_pull.stdout.txt").write_text(output_pull.stdout)
    (ROOT / "output_pull.stderr.txt").write_text(output_pull.stderr)

    approved = False
    audit_error = None
    try:
        if source_pull.returncode:
            raise RuntimeError("exact remote source pull failed")
        remote_identity = _verify_remote_source(source_dir)
        _write_json(ROOT / "remote_identity.json", remote_identity)
        if output_pull.returncode:
            raise RuntimeError("visible output pull failed")
        records = output_dir / "opencode_fallback_records.json"
        if not records.is_file():
            raise RuntimeError("visible output has no opencode_fallback_records.json")
        logs = sorted(output_dir.glob("*.log"))
        if not logs:
            raise RuntimeError("visible output has no kernel/runtime logs")
        combined_log = ROOT / "combined_kernel_logs.txt"
        combined_log.write_text(
            "".join(
                f"\n===== {path.name} =====\n{path.read_text(errors='replace')}\n"
                for path in logs
            )
        )
        report_path = ROOT / "ACTUAL_L4_GATE.json"
        evaluate = _command(
            [
                sys.executable,
                str(EVALUATOR),
                "--records",
                str(records),
                "--solutions",
                str(SOLUTIONS),
                "--kernel-log",
                str(combined_log),
                "--notebook",
                str(source_dir / remote_identity["code_file"]),
                "--output",
                str(report_path),
            ],
            check=False,
        )
        (ROOT / "evaluator.stdout.txt").write_text(evaluate.stdout)
        (ROOT / "evaluator.stderr.txt").write_text(evaluate.stderr)
        report = json.loads(report_path.read_text())
        approved = bool(status == "COMPLETE" and report.get("approved") is True)
    except Exception as exc:  # archive every terminal failure for diagnosis
        audit_error = f"{type(exc).__name__}: {exc}"
        _write_json(
            ROOT / "ACTUAL_L4_GATE.json",
            {
                "protocol": "qwen38-kaggle-v23-visible-actual-l4-gate-v1",
                "approved": False,
                "decision": "do_not_submit_v23",
                "submission_authorized": False,
                "audit_error": audit_error,
            },
        )
    _write_json(
        ROOT / "MONITOR_RESULT.json",
        {
            "protocol": "qwen38-kaggle-v23-visible-l4-smoke-monitor-v1",
            "kernel_status": status,
            "quality_gate_approved": approved,
            "submission_authorized": False,
            "audit_error": audit_error,
        },
    )
    _freeze_archive(ROOT, status, approved)
    print(f"archive={ARCHIVE} approved={approved} status={status}", flush=True)
    return 0 if approved else 2


if __name__ == "__main__":
    raise SystemExit(main())
