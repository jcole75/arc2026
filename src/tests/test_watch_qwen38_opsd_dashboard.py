from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "watch_qwen38_opsd_dashboard",
    ROOT / "scripts" / "watch_qwen38_opsd_dashboard.py",
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _payload(*, protocol: dict, remote_root: str) -> dict:
    return {
        "generated_at": "2026-08-30T00:00:00+00:00",
        "state": "running",
        "updates": 0,
        "gpu": "50, 55000, 97000",
        "evaluations": {},
        "protocol": protocol,
        "remote_root": remote_root,
    }


def test_render_reports_rollout_cap_and_checkpoints_from_protocol() -> None:
    rendered = MODULE.render(
        _payload(
            protocol={
                "query_labels_used_for_training": False,
                "args": {
                    "rollout_max_new_tokens": 128,
                    "checkpoints": [1, 3, 5],
                },
            },
            remote_root="/tmp/opsd-cap128",
        )
    )
    assert "rollout cap 128" in rendered
    assert "Fresh-base cumulative checkpoints: <strong>1, 3, 5</strong>" in rendered


def test_render_recovers_queued_cap_from_remote_root() -> None:
    rendered = MODULE.render(
        _payload(
            protocol={},
            remote_root="/tmp/qwen38_opsd_rollout_cap256_seed20260830",
        )
    )
    assert "rollout cap 256" in rendered

