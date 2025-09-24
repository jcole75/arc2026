"""Local state cache for scaling runs."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Optional

_CACHE_DIR = Path(os.environ.get("ARC_SCALING_CACHE", Path.home() / ".config" / "arc-scaling"))
_CACHE_DIR.mkdir(parents=True, exist_ok=True)
_STATE_PATH = _CACHE_DIR / "runs.json"


def _load() -> Dict[str, Dict[str, str]]:
    if not _STATE_PATH.exists():
        return {}
    try:
        data = json.loads(_STATE_PATH.read_text())
    except json.JSONDecodeError:
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): dict(v) for k, v in data.items() if isinstance(v, dict)}


def _save(data: Dict[str, Dict[str, str]]) -> None:
    _STATE_PATH.write_text(json.dumps(data, indent=2, sort_keys=True))


def list_runs() -> Dict[str, Dict[str, str]]:
    """Return the current run cache."""
    return _load()


def record(
    label: str,
    job_id: Optional[str] = None,
    *,
    task_id: Optional[str] = None,
    preset: Optional[str] = None,
    job_name: Optional[str] = None,
) -> None:
    data = _load()
    entry = data.get(label, {})
    if job_id:
        entry["job_id"] = job_id
    if job_name:
        entry["job_name"] = job_name
    if task_id:
        entry["task_id"] = task_id
    if preset:
        entry["preset"] = preset
    data[label] = entry
    _save(data)



def resolve_with_label(identifier: str) -> Optional[tuple[str, Dict[str, str]]]:
    data = _load()
    if identifier in data:
        return identifier, data[identifier]
    for label, entry in data.items():
        if entry.get('job_id') == identifier or entry.get('task_id') == identifier or entry.get('job_name') == identifier:
            return label, entry
    return None


def resolve(identifier: str) -> Optional[Dict[str, str]]:
    resolved = resolve_with_label(identifier)
    if resolved is None:
        return None
    return resolved[1]
