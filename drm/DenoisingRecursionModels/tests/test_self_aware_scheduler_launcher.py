from __future__ import annotations

from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "run_gh200_w2048_self_aware_scheduler_rl.sh"


def test_self_aware_scheduler_launcher_is_syntactically_valid() -> None:
    subprocess.run(["bash", "-n", str(LAUNCHER)], check=True)


def test_self_aware_scheduler_launcher_is_a_matched_full_suite_factorial() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")

    assert "https://arxiv.org/abs/2606.23567" in text
    assert "input_denoising_lite_annealed_aux" in text
    assert "arc15_hard100_arc2_full120_aug0_seed20260808" in text
    assert "arc15_hard100_arc2_full120_aug32_seed20260808" in text
    assert "arc15_hard100_arc2_full120_aug128_seed20260808" in text
    assert "terminal_exact 1 0 true" in text
    assert "self_aware_path 0 1 false" in text
    assert '--terminal-reward-coef "$terminal_coef"' in text
    assert '--self-aware-reward-coef "$self_aware_coef"' in text
    assert "MILESTONES=(50 125 250)" in text
    assert "full ARC-1.5 hard100 plus ARC-2 full120" in text
    assert "promote_self_aware_to_airv128" in text
    assert "query_labels_loaded_for_training=false" in text
    assert "source_ttt_endpoint=clean input" in text
    assert "PSN_FORMAL_TERMINAL" in text
    assert "nvidia-smi --query-compute-apps=pid" in text
    assert "waiting for its CUDA context to exit" in text


def test_self_aware_launcher_validates_objective_provenance() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")

    assert "terminal_reward_coef" in text
    assert "self_aware_reward_coef" in text
    assert "self_aware_reward_semantics" in text
    assert "sum_of_boundary_mean_frozen_target_log_prob_replayed_over_trajectory" in text
    assert "source_checkpoint_sha256" in text
    assert "solver_update=none; exact source DRM frozen" in text
    assert "evaluator_maximum_color_rectangle" in text
    assert "exact_reward_mode" in text


def test_self_aware_launcher_audits_full_suite_ttt_lineage() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "tests/test_audit_ttt_eval_lineage.py" in text
    assert "scripts/audit_ttt_eval_lineage.py" in text
    assert '--training-artifact "$SOURCE_DIR/finetune_report.json"' in text
    assert '--eval-data-root "$SUITE32"' in text
    assert 'ttt_eval_lineage_audit.json' in text
