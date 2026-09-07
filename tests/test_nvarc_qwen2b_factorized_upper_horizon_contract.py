from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from verify_nvarc_qwen2b_factorized_horizon_group30_upper_extension import (  # noqa: E402
    EXPECTED,
)


def test_upper_horizon_brackets_native_exposure() -> None:
    assert EXPECTED == {
        "factorized_lora2e3_plr3e2_ps128_s256": 256,
        "factorized_lora2e3_plr3e2_ps128_s512": 512,
        "factorized_lora2e3_plr3e2_ps128_s1024": 1024,
    }


def test_launcher_matches_verifier_and_keeps_ids_active_longer() -> None:
    launcher = (
        ROOT
        / "scripts/run_local_nvarc_qwen2b_factorized_horizon_group30_upper_extension.sh"
    ).read_text(encoding="utf-8")
    for arm, steps in EXPECTED.items():
        assert f"run_arm {arm} {steps}" in launcher
    assert "--prompt-steps 128" in launcher
    assert "--views 128 --train-views 4" in launcher
    assert "env -u SOLUTIONS -u ARC_SOLUTIONS -u ARC_SOLUTION_PATH" in launcher
