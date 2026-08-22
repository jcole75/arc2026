from __future__ import annotations

from pathlib import Path


def test_endpoint_geometry_launcher_is_cpu_only_and_waits_for_both_arms() -> None:
    root = Path(__file__).resolve().parents[1]
    launcher = (
        root / "scripts" / "run_gh200_w2048_conjoint_update_geometry.sh"
    ).read_text(encoding="utf-8")

    assert "CONJOINT_50K_PRETRAIN_COMPLETE" in launcher
    assert "input_denoising_lite/step_1650000" in launcher
    assert "matched_control/step_1650000" in launcher
    assert "--expected-source-step 1600000" in launcher
    assert "--expected-end-step 1650000" in launcher
    assert "OMP_NUM_THREADS=4" in launcher
    assert "nice -n 15 taskset -c 0-3" in launcher
    assert "nvidia-smi" not in launcher
    assert "CONJOINT_UPDATE_GEOMETRY_1650K_COMPLETE" in launcher
