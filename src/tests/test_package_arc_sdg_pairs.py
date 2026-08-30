from __future__ import annotations

from pathlib import Path

from scripts.package_arc_sdg_pairs import package_records


def test_package_records_deduplicates_joint_d4_color_equivalents(tmp_path: Path) -> None:
    paths = [tmp_path / "a.json", tmp_path / "b.json"]
    records = [
        {
            "task_id": "a",
            "accepted": True,
            "pairs": [{"input": [[0, 1], [2, 0]], "output": [[1, 2], [0, 1]]}],
        },
        {
            "task_id": "b",
            "accepted": True,
            "pairs": [{"input": [[4, 0], [0, 7]], "output": [[0, 7], [7, 4]]}],
        },
    ]
    rows, manifest = package_records(records, paths)
    assert len(rows) == 1
    assert manifest["raw_pairs"] == 2
    assert manifest["canonical_duplicates_removed"] == 1
    assert manifest["duplicates"][0]["kept_source"]["task_id"] == "a"
