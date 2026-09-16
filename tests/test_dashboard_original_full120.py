from __future__ import annotations

import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "original_full120_dashboard",
    ROOT / "scripts/serve_opencode_encoding_dashboard.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)

RUN_ID = "opencode_original_full120_stage1826_rescue261_20260911"
STOPPED_ID = "opencode_original_full120_stage1200_20260910"


def test_original_active_prefers_scaled_full120_when_bound():
    snapshot = MODULE.original_active_snapshot()
    assert snapshot is not None
    assert snapshot["expected_tasks"] == 120
    assert snapshot["run"] in {"originalfull120", "earlyrescue2", "originalcurrentsource", "originalseed09"}
    if snapshot["run"] == "originalfull120":
        assert snapshot["run_id"] == RUN_ID


def test_stopped_20min_full120_stays_on_timeline():
    notes = []
    stopped = MODULE._score_timeline_original_full120_series(
        notes,
        run_id=STOPPED_ID,
        control=MODULE.ORIGINAL_FULL120_STAGE1200_CONTROL,
        archive=MODULE.ORIGINAL_FULL120_STAGE1200_ARCHIVE,
        series_id="original-full120-stage1200-stopped",
        label="stopped",
    )
    assert stopped is not None, notes
    assert stopped["run_id"] == STOPPED_ID
    assert stopped["panel_task_count"] == 120
    assert stopped["points"]
    payload = MODULE.score_timelines_snapshot()
    ids = [item["id"] for item in payload["series"]]
    assert "original-full120-stage1200-stopped" in ids
    assert "original-current-source" in ids
