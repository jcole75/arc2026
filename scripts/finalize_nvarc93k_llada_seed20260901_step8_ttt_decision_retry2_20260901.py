#!/usr/bin/env python3
"""Seal the exact NVARC merge decision for the terminal retry2 TTT curve."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import stat
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
LLADA = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "architects_llada_seed20260901_step8_ttt_nvarc_confirm8_gh200b_retry2_20260901"
)
NVARC = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "nvarc93k_exact_kaggle_runtime_confirm8_local3090_20260901"
)
OUTPUT = Path(
    "/media/jcole75/8T/arc2026-runs/"
    "nvarc93k_llada_seed20260901_step8_ttt_confirm8_decision_retry2_layout2_20260901"
)
CHALLENGES = ROOT / (
    "dist/kaggle-datasets/arc2-holdout30-drm-test/"
    "arc-agi-2_evaluation_holdout30_challenges.json"
)
SOLUTIONS = ROOT / (
    "dist/kaggle-datasets/arc2-holdout30-drm-test/"
    "arc-agi-2_evaluation_holdout30_solutions.json"
)
TASKS = (
    "78332cb0,dd6b8c4b,7666fa5d,581f7754,53fb4810,446ef5d2,332f06d7,b6f77b65"
)
STEPS = (0, 5, 16, 32)
POLICIES = {
    "llada1": "fixed-second",
    "llada2": "fixed-second-llada2",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest(root: Path) -> None:
    subprocess.run(
        ["sha256sum", "-c", "--quiet", "SHA256SUMS"],
        cwd=root,
        check=True,
    )


def seal(root: Path) -> None:
    rows = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS":
            rows.append(f"{sha256(path)}  {path.relative_to(root)}\n")
    (root / "SHA256SUMS").write_text("".join(rows), encoding="utf-8")
    verify_manifest(root)
    for path in [*root.rglob("*"), root]:
        path.chmod(path.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    source_markers = {
        LLADA: "AUDIT_COMPLETE",
        NVARC: "CANONICAL_DEFAULT_DEPLOYABLE",
    }
    for source, marker_name in source_markers.items():
        if not (source / marker_name).is_file():
            raise FileNotFoundError(source / marker_name)
        verify_manifest(source)
    OUTPUT.mkdir(parents=True)
    source_dir = OUTPUT / "source"
    source_dir.mkdir()
    shutil.copy2(Path(__file__), source_dir / Path(__file__).name)
    shutil.copy2(
        ROOT / "scripts/audit_nvarc93k_llada_positive3_gate.py",
        source_dir / "audit_nvarc93k_llada_positive3_gate.py",
    )

    curve = {}
    for step in STEPS:
        for suffix, policy in POLICIES.items():
            key = f"{step}_{suffix}"
            audit = OUTPUT / f"step_{key}"
            command = [
                sys.executable,
                str(ROOT / "scripts/audit_nvarc93k_llada_positive3_gate.py"),
                "--nvarc-run",
                str(NVARC),
                "--llada-archive",
                str(LLADA),
                "--llada-run-subdir",
                "run/run",
                "--challenges",
                str(CHALLENGES),
                "--solutions",
                str(SOLUTIONS),
                "--task-ids",
                TASKS,
                "--llada-step",
                str(step),
                "--merge-policy",
                policy,
                "--allow-canonical-default-missing",
                "--output-dir",
                str(audit),
            ]
            subprocess.run(command, check=True)
            report_path = audit / "report.json"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            curve[key] = {
                "step": step,
                "llada_attempt": "attempt_1" if suffix == "llada1" else "attempt_2",
                "baseline_top2_points": report["baseline"]["official_top2_points"],
                "raw_llada_top2_points": report["raw_llada"]["official_top2_points"],
                "merged_top2_points": report["merged"]["official_top2_points"],
                "delta_official_top2_points": report["delta_official_top2_points"],
                "gained_query_keys": report["gained_query_keys"],
                "lost_query_keys": report["lost_query_keys"],
                "promotion_approved": report["promotion_gate"]["approved"],
                "report_sha256": sha256(report_path),
            }

    eligible = [key for key, row in curve.items() if row["promotion_approved"]]
    winner = max(
        eligible,
        key=lambda key: (
            curve[key]["delta_official_top2_points"],
            curve[key]["merged_top2_points"],
            -curve[key]["step"],
            curve[key]["llada_attempt"] == "attempt_1",
        ),
        default=None,
    )
    summary = {
        "status": "complete",
        "label_safe": True,
        "panel_is_unbiased": False,
        "configuration_selected_on_same_panel": True,
        "source_llada_archive": str(LLADA),
        "source_llada_sha256sums_sha256": sha256(LLADA / "SHA256SUMS"),
        "source_nvarc_archive": str(NVARC),
        "source_nvarc_sha256sums_sha256": sha256(NVARC / "SHA256SUMS"),
        "curve": curve,
        "winner": winner,
        "winner_step": None if winner is None else curve[winner]["step"],
        "winner_llada_attempt": None if winner is None else curve[winner]["llada_attempt"],
        "promote_to_kaggle_packaging": winner is not None,
        "promotion_rule": "positive NVARC top2 task-macro delta with zero lost query hits",
    }
    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (OUTPUT / "AUDIT_COMPLETE").touch()
    seal(OUTPUT)
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
