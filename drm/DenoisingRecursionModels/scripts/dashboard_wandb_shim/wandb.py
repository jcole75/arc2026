"""Small W&B-compatible metric sink for DRM runs without a W&B account.

Place this directory before the DRM checkout on ``PYTHONPATH``.  The trainer
continues to call ``wandb.log`` normally, while scalar history is appended to
``DRM_METRICS_JSONL`` for an out-of-process dashboard collector.  Network I/O
is intentionally excluded from the training process.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any


class Settings:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


class _Run:
    def __init__(self, run_id: str, name: str, project: str) -> None:
        self.id = run_id
        self.name = name
        self.project = project

    def log_code(self, _path: str) -> None:
        return None


run: _Run | None = None


def _metrics_path() -> Path:
    value = os.environ.get("DRM_METRICS_JSONL")
    if not value:
        raise RuntimeError("DRM_METRICS_JSONL is required by the dashboard logger")
    path = Path(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _scalar(value: Any) -> int | float | bool | str | None:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    item = getattr(value, "item", None)
    if callable(item):
        try:
            converted = item()
        except (RuntimeError, TypeError, ValueError):
            return None
        if isinstance(converted, (bool, int, float, str)):
            return converted
    return None


def _append(payload: dict[str, Any]) -> None:
    with _metrics_path().open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, separators=(",", ":"), sort_keys=True))
        handle.write("\n")
        handle.flush()


def init(
    *,
    project: str,
    name: str,
    config: dict[str, Any] | None = None,
    id: str | None = None,
    **_kwargs: Any,
) -> _Run:
    del config
    global run
    run = _Run(id or name, name, project)
    _append(
        {
            "_event": "init",
            "_timestamp": time.time(),
            "runId": run.id,
            "runName": run.name,
            "projectName": run.project,
        }
    )
    return run


def log(data: dict[str, Any], step: int | None = None, **_kwargs: Any) -> None:
    if run is None:
        raise RuntimeError("wandb.init must be called before wandb.log")
    payload: dict[str, Any] = {
        "_timestamp": time.time(),
        "runId": run.id,
        "runName": run.name,
        "projectName": run.project,
    }
    if step is not None:
        payload["_step"] = int(step)
    for key, value in data.items():
        converted = _scalar(value)
        if converted is not None:
            payload[str(key)] = converted
    _append(payload)

    if os.environ.get("DRM_METRICS_STDOUT", "1") != "0" and step is not None:
        visible = []
        for key in (
            "train/lm_loss",
            "train/accuracy",
            "train/exact_accuracy",
            "train/shape_accuracy",
            "train/q_halt_loss",
            "train/lr",
        ):
            if key in payload:
                visible.append(f"{key}={payload[key]}")
        print(f"[metrics] step={step} {' '.join(visible)}", flush=True)


def finish(**_kwargs: Any) -> None:
    if run is not None:
        _append(
            {
                "_event": "finish",
                "_timestamp": time.time(),
                "runId": run.id,
                "runName": run.name,
                "projectName": run.project,
            }
        )
