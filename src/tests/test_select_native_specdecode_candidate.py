import json
from pathlib import Path

from scripts.select_native_specdecode_candidate import select


def _write(path: Path, *, promoted: bool, throughput: float, wall: float) -> Path:
    path.write_text(
        json.dumps(
            {
                "promoted": promoted,
                "throughput_speedup": throughput,
                "wall_speedup": wall,
            }
        )
    )
    return path


def test_selects_highest_throughput_then_wall(tmp_path: Path) -> None:
    result = select(
        {
            "dflash2_k7": _write(tmp_path / "k7.json", promoted=True, throughput=1.2, wall=1.15),
            "mtp1": _write(tmp_path / "mtp1.json", promoted=True, throughput=1.2, wall=1.18),
            "dflash2_k4": _write(tmp_path / "k4.json", promoted=True, throughput=1.15, wall=1.3),
        }
    )
    assert result["selected"]["candidate_id"] == "mtp1"
    assert result["selected"]["spec_args"] == [
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "1"
    ]
    assert result["retain_mtp2"] is False


def test_fails_closed_when_no_arm_clears_both_gates(tmp_path: Path) -> None:
    result = select(
        {
            "dflash2_k7": _write(tmp_path / "k7.json", promoted=False, throughput=1.3, wall=1.3),
            "mtp1": _write(tmp_path / "mtp1.json", promoted=True, throughput=1.09, wall=1.4),
            "dflash2_k4": _write(tmp_path / "k4.json", promoted=True, throughput=1.4, wall=1.09),
        }
    )
    assert result["selected"] is None
    assert result["retain_mtp2"] is True
