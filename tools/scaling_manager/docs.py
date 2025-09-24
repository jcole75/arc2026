"""Helpers for updating project documentation."""

from __future__ import annotations

import datetime as _dt
from pathlib import Path
from typing import Dict

_SECTION_HEADER = "## 12. Current Status"


def _current_timestamp() -> str:
    return _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%d %H:%M:%SZ")


def append_status_entry(
    summary: Dict[str, object],
    *,
    run_label: str,
    plan_path: Path,
    note: str | None = None,
) -> None:
    plan_path = plan_path.resolve()
    if not plan_path.exists():
        raise FileNotFoundError(f"Plan document not found: {plan_path}")
    text = plan_path.read_text()
    header = _SECTION_HEADER
    entry = _format_entry(summary=summary, run_label=run_label, note=note)
    if header not in text:
        updated = text.rstrip() + f"\n\n{header}\n{entry}\n"
        plan_path.write_text(updated + "\n")
        return
    before, after = text.split(header, 1)
    rest = after.lstrip("\n")
    updated = before.rstrip() + f"\n\n{header}\n"
    if rest.startswith("-"):
        updated += entry + "\n" + rest
    else:
        updated += entry + ("\n" + rest if rest else "")
    plan_path.write_text(updated)


def _format_entry(*, summary: Dict[str, object], run_label: str, note: str | None) -> str:
    timestamp = summary.get("timestamp") or _current_timestamp()
    phases = ", ".join(summary.get("phases", [])) if summary.get("phases") else "unknown"
    tokens = summary.get("tokens_total")
    try:
        tokens_repr = f"{float(tokens):.2f}" if tokens is not None else "n/a"
    except (TypeError, ValueError):
        tokens_repr = "n/a"
    bullet = (
        f"- {timestamp}: {run_label} – phases [{phases}], tokens_total≈{tokens_repr}"
    )
    if note:
        bullet += f" ({note})"
    return bullet

