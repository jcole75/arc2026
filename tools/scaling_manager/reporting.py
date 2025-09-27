"""Helpers for summarising scaling run artefacts."""

from __future__ import annotations

import csv
import datetime as _dt
import tarfile
from pathlib import Path
from typing import Dict, List


def _extract_tarball(tar_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path) as archive:
        archive.extractall(dest_dir)


def _find_scaling_csv(base_dir: Path) -> Path | None:
    for candidate in base_dir.rglob("scaling_metrics.csv"):
        if candidate.is_file():
            return candidate
    return None


def load_scaling_rows(csv_path: Path) -> List[Dict[str, str]]:
    with csv_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader)


def auto_locate_scaling_csv(run_dir: Path) -> Path | None:
    tar_path = run_dir / "scaling_logs.tgz"
    extract_dir = run_dir / "scaling_logs"
    if tar_path.exists() and not extract_dir.exists():
        _extract_tarball(tar_path, extract_dir)
    if extract_dir.exists():
        csv_path = _find_scaling_csv(extract_dir)
        if csv_path:
            return csv_path
    # fallback to any csv already present under run_dir
    return _find_scaling_csv(run_dir)


def build_summary(rows: List[Dict[str, str]]) -> Dict[str, object]:
    phases = [row.get("phase", "unknown") for row in rows]
    tokens = 0.0
    for row in rows:
        try:
            tokens += float(row.get("tokens_total", 0.0) or 0.0)
        except ValueError:
            continue
    return {
        "phase_count": len(rows),
        "phases": phases,
        "tokens_total": tokens,
        "timestamp": _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%d %H:%M:%SZ"),
    }


def write_report(run_label: str, summary: Dict[str, object], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / f"{run_label}.md"
    lines = [
        f"# Scaling Run {run_label}",
        "",
        f"- Phases logged: {summary.get('phase_count', 0)}",
        f"- Phase names: {', '.join(str(p) for p in summary.get('phases', []) if p is not None)}",
        f"- Tokens processed (sum): {summary.get('tokens_total', 0.0):.2f}",
    ]
    report_path.write_text("\n".join(lines) + "\n")
    return report_path
