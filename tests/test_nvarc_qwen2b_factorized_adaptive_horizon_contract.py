from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from verify_nvarc_qwen2b_factorized_horizon_group30_adaptive_extension import quality  # noqa: E402


def score(exact: int, cell: float) -> dict[str, float | int]:
    return {"exact_task_count": exact, "macro_best_attempt_cell_accuracy": cell}


def test_adaptive_quality_is_exact_then_cell_only() -> None:
    assert quality(score(7, 0.50)) > quality(score(6, 0.99))
    assert quality(score(6, 0.71)) > quality(score(6, 0.70))
    assert not quality(score(6, 0.70)) > quality(score(6, 0.70))


def test_launcher_follows_preregistered_doubling_and_label_boundary() -> None:
    launcher = (ROOT / "scripts/run_local_nvarc_qwen2b_factorized_horizon_group30_adaptive_extension.sh").read_text(encoding="utf-8")
    assert "run_arm factorized_lora2e3_plr3e2_ps128_s2048 2048" in launcher
    assert "run_arm factorized_lora2e3_plr3e2_ps128_s4096 4096" in launcher
    assert launcher.index("run_arm factorized_lora2e3_plr3e2_ps128_s2048 2048") < launcher.index("decision_after_2048.json")
    assert "env -u SOLUTIONS -u ARC_SOLUTIONS -u ARC_SOLUTION_PATH" in launcher
    assert "--prompt-steps 128" in launcher
    assert "--views 128 --train-views 4" in launcher
