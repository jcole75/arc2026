from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.cleanup_w2048_exact_action_rl import cleanup


def _make_run(root: Path, scores: dict[str, tuple[float, float, float]]) -> Path:
    run = root / "run"
    (run / "EXACT_ACTION_RL_TERMINAL").parent.mkdir(parents=True)
    (run / "EXACT_ACTION_RL_TERMINAL").touch()
    for arm, (pass2, pass8, cell) in scores.items():
        arm_root = run / "arms" / arm
        arm_root.mkdir(parents=True)
        (arm_root / "step_100").write_bytes((arm * 3).encode())
        (arm_root / "rl_run.json").write_text("{}")
        (arm_root / "activity_audit.json").write_text(
            json.dumps({"status": "pass"})
        )
        metrics_root = run / "evals" / arm / "airv8" / "step_100"
        metrics_root.mkdir(parents=True)
        metrics = {"all": {"accuracy": cell}}
        for group in ("ARC", "ARC/arc15_hard20", "ARC/arc2_holdout30"):
            metrics.update(
                {
                    f"{group}/pass@1": pass2,
                    f"{group}/pass@2": pass2,
                    f"{group}/pass@5": pass8,
                    f"{group}/pass@8": pass8,
                }
            )
        (metrics_root / "metrics.json").write_text(json.dumps({"metrics": metrics}))
    return run


def test_cleanup_retains_winner_and_deletes_losers(tmp_path: Path) -> None:
    run = _make_run(
        tmp_path,
        {
            "normalized": (0.10, 0.20, 0.7),
            "exact_augmented": (0.20, 0.20, 0.8),
            "exact_augmented_dispo": (0.20, 0.25, 0.6),
        },
    )
    result = cleanup(run)
    assert result["winner"]["arm"] == "exact_augmented_dispo"
    assert (run / "arms/exact_augmented_dispo/step_100").is_file()
    assert not (run / "arms/normalized/step_100").exists()
    assert not (run / "arms/exact_augmented/step_100").exists()
    assert result["bytes_reclaimed"] > 0
    assert {row["arm"] for row in result["deleted"]} == {
        "normalized",
        "exact_augmented",
    }


def test_cleanup_dry_run_preserves_every_checkpoint(tmp_path: Path) -> None:
    run = _make_run(
        tmp_path,
        {"normalized": (0.1, 0.1, 0.5), "exact_augmented": (0.2, 0.2, 0.6)},
    )
    result = cleanup(run, delete=False)
    assert result["status"] == "dry_run"
    assert all((run / f"arms/{arm}/step_100").is_file() for arm in result_arm_names(result))


def result_arm_names(result: dict) -> list[str]:
    return [row["arm"] for row in result["rows"]]


def test_cleanup_refuses_nonterminal_or_blocked_run(tmp_path: Path) -> None:
    run = _make_run(
        tmp_path,
        {"normalized": (0.1, 0.1, 0.5), "exact_augmented": (0.2, 0.2, 0.6)},
    )
    (run / "EXACT_ACTION_RL_TERMINAL").unlink()
    with pytest.raises(ValueError, match="not terminal"):
        cleanup(run)
    (run / "EXACT_ACTION_RL_TERMINAL").touch()
    (run / "BLOCKED").touch()
    with pytest.raises(ValueError, match="blocked"):
        cleanup(run)
