#!/usr/bin/env python3
"""Monitor, score, and immutably archive the exact LLaDA actual-L4 smoke."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
import stat
import subprocess
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
KAGGLE_PYTHON = ROOT / ".venv/bin/python"
SLUG = "jcole75/architects-llada-step16-positive2-actual-l4"
WORK = ROOT / "eval_out/architects_llada_actual_l4_smoke_20260831"
ARCHIVE = Path("/media/jcole75/8T/arc2026-runs/architects_llada_actual_l4_smoke_20260831")
NOTEBOOK = ROOT / "notebooks/architects-llada-nvarc-v2-step16-positive2-actual-l4.ipynb"
PLAN = (
    ROOT
    / "docs/experiments/architects_llada_nvarc_v2_step16_ttt_positive2_actual_l4_plan_20260831.json"
)
PUSH_RECEIPT = ROOT / "eval_out/architects_llada_actual_l4_smoke_push_receipt_20260831.json"
MERGE_ANALYZER = ROOT / "scripts/analyze_llada_deployable_two_attempt_merges.py"
SOLUTIONS = ROOT / "data/arc-agi-2_evaluation_solutions.json"
PRODUCTION = Path(
    "/media/jcole75/8T/arc2026-runs/gh200-experiment-archives/"
    "20260827T1047Z-gh200a-full30-pre32k-c8-complete/full30_pre32k"
)
TERMINAL = {"COMPLETE", "ERROR", "FAILED", "CANCELLED"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def command(args: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(args, cwd=ROOT, check=False, text=True, capture_output=True)
    if check and result.returncode:
        raise RuntimeError(
            f"command failed rc={result.returncode}: {args!r}\n"
            f"stdout={result.stdout}\nstderr={result.stderr}"
        )
    return result


def status() -> tuple[str, str]:
    result = command([str(KAGGLE_PYTHON), "-m", "kaggle", "kernels", "status", SLUG])
    raw = (result.stdout + "\n" + result.stderr).strip()
    match = re.search(r"KernelWorkerStatus\.([A-Z_]+)|status\s+\"([A-Z_]+)\"", raw)
    if not match:
        raise RuntimeError(f"could not parse Kaggle status: {raw}")
    return next(group for group in match.groups() if group), raw


def find_one(root: Path, name: str) -> Path:
    matches = sorted(root.rglob(name))
    if len(matches) != 1:
        raise RuntimeError(f"expected one {name}, found {len(matches)}")
    return matches[0]


def verify_remote_source(source_dir: Path) -> dict[str, Any]:
    metadata = json.loads((source_dir / "kernel-metadata.json").read_text())
    if metadata.get("id") != SLUG or metadata.get("machine_shape") != "NvidiaL4":
        raise RuntimeError("remote kernel identity or machine drift")
    if metadata.get("is_private") is not True or metadata.get("enable_internet") is not False:
        raise RuntimeError("remote privacy/offline drift")
    if "jcole75/architects-llada-recursive-nvarc-v2-step16" not in set(
        metadata.get("dataset_sources") or []
    ):
        raise RuntimeError("exact LLaDA package dataset is not attached")
    code_file = source_dir / str(metadata.get("code_file"))
    if sha256(code_file) != sha256(NOTEBOOK):
        raise RuntimeError("remote notebook SHA drift")
    return {"kernel_metadata": metadata, "notebook_sha256": sha256(code_file)}


def score_and_gate(visible: Path) -> dict[str, Any]:
    receipt_path = find_one(visible, "KAGGLE_RUN_RECEIPT.json")
    llada_run = find_one(visible, "run.json").parent
    receipt = json.loads(receipt_path.read_text())
    run = json.loads((llada_run / "run.json").read_text())
    if receipt.get("submission_authorized") is not False:
        raise RuntimeError("remote receipt does not forbid submission")
    if receipt.get("task_ids") != ["3dc255db", "c7f57c3e"] or receipt.get("query_count") != 2:
        raise RuntimeError("remote panel coverage drift")
    if receipt.get("used_gpu_indices") != [0] or len(receipt.get("gpu_inventory") or []) != 4:
        raise RuntimeError("remote GPU topology drift")
    if receipt.get("query_labels_used_for_training") is not False:
        raise RuntimeError("remote label-safety drift")
    task_reports = run.get("task_reports") or []
    checkpoint_complete = (
        len(task_reports) == 2
        and all(len(row.get("training") or []) == 64 for row in task_reports)
        and all(
            [item.get("step") for item in row.get("checkpoints") or []] == [0, 16, 64]
            and all(float(item.get("wall_seconds") or 0) > 0 for item in row.get("checkpoints") or [])
            for row in task_reports
        )
    )
    merge_dir = WORK / "merge_audit"
    merge_dir.mkdir()
    result = command(
        [
            str(KAGGLE_PYTHON),
            str(MERGE_ANALYZER),
            "--llada-run",
            str(llada_run),
            "--production-root",
            str(PRODUCTION),
            "--solutions",
            str(SOLUTIONS),
            "--plan",
            str(PLAN),
            "--output-dir",
            str(merge_dir),
        ]
    )
    (WORK / "merge_audit.stdout.txt").write_text(result.stdout)
    report = json.loads((merge_dir / "two_attempt_merge_report.json").read_text())
    policy = report["checkpoints"]["64"]["policies"]["production_1_llada_1"]
    passed = all(
        (
            policy["exact_top2_task_ids"] == ["3dc255db", "c7f57c3e"],
            policy["official_top2_points"] == 2.0,
            policy["query_hits_top2"] == 2,
            policy["lost_query_keys_vs_production_top2"] == [],
            int(run["cuda_peak_reserved_bytes"]) <= 24_696_061_952,
            float(run["wall_seconds"]) <= 1800,
            float(receipt["notebook_wall_seconds"]) <= 1800,
            checkpoint_complete,
        )
    )
    return {
        "protocol": "architects-llada-positive2-actual-l4-host-gate-v1",
        "approved": passed,
        "decision": "build_exact_handoff_schedule" if passed else "reject_llada_kaggle_lane",
        "selected_panel_is_unbiased": False,
        "purpose": "actual-L4 deployment regression and timing gate",
        "kernel_submission_authorized": False,
        "checkpoint_complete": checkpoint_complete,
        "run_wall_seconds": run["wall_seconds"],
        "notebook_wall_seconds": receipt["notebook_wall_seconds"],
        "cuda_peak_reserved_bytes": run["cuda_peak_reserved_bytes"],
        "fixed_merge_step64": policy,
        "remote_receipt": receipt,
    }


def make_manifest(root: Path) -> str:
    rows = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        if path.name in {"SHA256SUMS", "AUDIT_COMPLETE.json"}:
            continue
        rows.append(f"{sha256(path)}  ./{path.relative_to(root)}\n")
    manifest = root / "SHA256SUMS"
    manifest.write_text("".join(rows))
    return sha256(manifest)


def freeze(status_value: str, gate: dict[str, Any] | None, error: str | None) -> None:
    if ARCHIVE.exists():
        raise RuntimeError(f"immutable archive already exists: {ARCHIVE}")
    shutil.copytree(WORK, ARCHIVE)
    for source in (NOTEBOOK, PLAN, PUSH_RECEIPT, MERGE_ANALYZER, Path(__file__)):
        shutil.copy2(source, ARCHIVE / source.name)
    sums_sha = make_manifest(ARCHIVE)
    atomic_json(
        ARCHIVE / "AUDIT_COMPLETE.json",
        {
            "protocol": "architects-llada-positive2-actual-l4-audit-complete-v1",
            "completed_at_unix": time.time(),
            "kernel_status": status_value,
            "quality_gate_approved": bool(gate and gate.get("approved")),
            "audit_error": error,
            "submission_authorized": False,
            "sha256sums_sha256": sums_sha,
        },
    )
    for path in sorted(ARCHIVE.rglob("*"), reverse=True):
        path.chmod(path.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    ARCHIVE.chmod(ARCHIVE.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def main() -> int:
    if WORK.exists() or ARCHIVE.exists():
        raise SystemExit("monitor work/archive already exists")
    if not PUSH_RECEIPT.is_file():
        raise SystemExit("push receipt missing")
    WORK.mkdir(parents=True)
    history = []
    deadline = time.monotonic() + 4200
    while True:
        current, raw = status()
        history.append({"observed_unix": time.time(), "status": current, "raw": raw})
        atomic_json(WORK / "status_history.json", history)
        print(f"{time.strftime('%FT%TZ', time.gmtime())} status={current}", flush=True)
        if current in TERMINAL:
            break
        if time.monotonic() >= deadline:
            current = "MONITOR_TIMEOUT"
            break
        time.sleep(30)

    source_dir = WORK / "remote_source"
    visible = WORK / "visible_output"
    source_dir.mkdir()
    visible.mkdir()
    source_pull = command(
        [str(KAGGLE_PYTHON), "-m", "kaggle", "kernels", "pull", SLUG, "-p", str(source_dir), "-m"],
        check=False,
    )
    output_pull = command(
        [str(KAGGLE_PYTHON), "-m", "kaggle", "kernels", "output", SLUG, "-p", str(visible)],
        check=False,
    )
    (WORK / "source_pull.stdout.txt").write_text(source_pull.stdout)
    (WORK / "source_pull.stderr.txt").write_text(source_pull.stderr)
    (WORK / "output_pull.stdout.txt").write_text(output_pull.stdout)
    (WORK / "output_pull.stderr.txt").write_text(output_pull.stderr)
    gate = None
    error = None
    try:
        if current != "COMPLETE" or source_pull.returncode or output_pull.returncode:
            raise RuntimeError(
                f"kernel/pull failure status={current} source_rc={source_pull.returncode} "
                f"output_rc={output_pull.returncode}"
            )
        remote = verify_remote_source(source_dir)
        atomic_json(WORK / "remote_source_audit.json", remote)
        gate = score_and_gate(visible)
        atomic_json(WORK / "quality_gate.json", gate)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        (WORK / "AUDIT_ERROR.txt").write_text(error + "\n")
    freeze(current, gate, error)
    if error:
        raise SystemExit(error)
    return 0 if gate and gate["approved"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
