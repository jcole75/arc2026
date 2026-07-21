from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_crossmodel_arc_rerank import _aggregate_t5_logs


def _write_run(path: Path, grids: list[list[list[int]]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    vote_counts = {str(grid): len(grids) - index for index, grid in enumerate(grids)}
    payload = {
        "run_id": path.stem,
        "scoring_results": {
            "vote_metadata": {
                "task_0": {
                    "all_unique_grids": grids,
                    "vote_counts": vote_counts,
                }
            }
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_checkpoint_variants_are_averaged_before_checkpoint_aggregation(tmp_path: Path) -> None:
    common = [[1]]
    variant_only = [[2]]
    paths = [
        _write_run(tmp_path / "eval_step_0000100" / "run_a.json", [common, variant_only]),
        _write_run(tmp_path / "eval_step_0000100" / "run_b.json", [common]),
        _write_run(tmp_path / "eval_step_0000200" / "run_c.json", [common]),
    ]

    aggregate, sources = _aggregate_t5_logs(paths, {"task_0"})
    common_row = aggregate["task_0"][((1,),)]
    variant_row = aggregate["task_0"][((2,),)]

    assert len(sources) == 3
    assert common_row.checkpoint_presence == pytest.approx(1.0)
    assert common_row.variant_presence == pytest.approx(1.0)
    assert variant_row.checkpoint_presence == pytest.approx(0.5)
    assert variant_row.variant_presence == pytest.approx(0.25)
