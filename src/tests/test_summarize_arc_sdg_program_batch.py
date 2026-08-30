from __future__ import annotations

import json
from pathlib import Path

from scripts.summarize_arc_sdg_program_batch import summarize_records


def test_summarize_records_counts_pipeline_gates(tmp_path: Path) -> None:
    paths = [tmp_path / "a.json", tmp_path / "b.json"]
    for path in paths:
        path.write_text(json.dumps({"x": 1}), encoding="utf-8")
    records = [
        {
            "task_id": "a",
            "accepted": True,
            "input_attempts": [{"sandbox": {"ok": True}}, {"sandbox": {"ok": False}}],
            "output_attempts": [
                {"sandbox_ok": True, "demo_exact": True},
                {"sandbox_ok": True, "demo_exact": False},
            ],
            "consensus": {"accepted_pair_count": 30, "globally_consistent_program_ids": [0]},
        },
        {"task_id": "b", "accepted": False, "input_attempts": [], "output_attempts": []},
    ]
    summary = summarize_records(records, paths)
    assert summary["records"] == 2
    assert summary["accepted"] == 1
    assert summary["input_programs_valid"] == 1
    assert summary["output_programs_sandbox_ok"] == 2
    assert summary["output_programs_demo_exact"] == 1
    assert summary["accepted_pairs"] == 30
