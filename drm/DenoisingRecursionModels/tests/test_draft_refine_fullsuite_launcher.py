from __future__ import annotations

from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "run_local_w2048_draft_refine_fullsuite_confirmation.sh"


def test_fullsuite_draft_refine_launcher_is_syntactically_valid() -> None:
    subprocess.run(["bash", "-n", str(LAUNCHER)], check=True)


def test_fullsuite_draft_refine_launcher_preserves_the_selected_comparison() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")

    assert "arc15_hard100_arc2_full120_aug32_seed20260808" in text
    assert "evaluate_arm ordinary17 17 0" in text
    assert "evaluate_arm draft8_refine8_random25 8 1" in text
    assert "+eval_drm_refinement_initial_mask_fraction=0.25" in text
    assert "+eval_drm_refinement_mask_mode=random" in text
    assert "+eval_drm_refinement_score_pass=\"$score_pass\"" in text
    assert "model_calls_per_view':17" in text
    assert "arc15_hard100':100" in text
    assert "arc2_full120':120" in text
    assert "compare_arc_candidate_ranks.py" in text
    assert "--paired-samples 100000" in text
    assert "selection_is_independent_of_this_full_suite_run" in text
    assert "CAPO_SEQUENCE_CALIBRATION_DIAGNOSTIC_COMPLETE" in text


def test_fullsuite_draft_refine_outputs_live_on_external_storage() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")

    assert "findmnt -n -o TARGET" in text
    assert "drm_w2048_draft_refine_fullsuite_confirmation_20260810" in text
    assert "DRAFT_REFINE_FULLSUITE_COMPLETE" in text
