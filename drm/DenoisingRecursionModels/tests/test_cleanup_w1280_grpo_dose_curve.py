import hashlib
import json
from pathlib import Path

import pytest

from scripts.cleanup_w1280_grpo_dose_curve import cleanup


def _fixture(tmp_path: Path) -> tuple[Path, list[Path]]:
    root = tmp_path / "run"
    (root / "arm").mkdir(parents=True)
    (root / "COMPLETE").touch()
    checkpoints = []
    rows = []
    for step in (50, 100):
        checkpoint = root / "arm" / f"step_{step}"
        checkpoint.write_bytes(f"checkpoint-{step}".encode())
        checkpoints.append(checkpoint)
        rows.append(
            {
                "step": step,
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            }
        )
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"status": "complete", "runs": [{"run_root": str(root), "rows": rows}]}))
    return summary, checkpoints


def test_cleanup_retains_only_selected_checkpoint(tmp_path: Path) -> None:
    summary, checkpoints = _fixture(tmp_path)
    result = cleanup(summary, {checkpoints[1]})
    assert not checkpoints[0].exists()
    assert checkpoints[1].exists()
    assert result["bytes_removed"] > 0
    assert [row["retained"] for row in result["rows"]] == [False, True]


def test_cleanup_rejects_hash_mismatch(tmp_path: Path) -> None:
    summary, checkpoints = _fixture(tmp_path)
    checkpoints[0].write_text("changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        cleanup(summary, set())
