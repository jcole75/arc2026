from pathlib import Path
import re


SCRIPT = Path(__file__).parents[1] / "scripts/run_gh200_w2048_trafl_fullsuite.sh"


def test_trafl_fullsuite_embedded_python_and_shell_are_static_valid() -> None:
    text = SCRIPT.read_text()
    for tag, body in re.findall(r"<<'?([A-Z][A-Z0-9_]*)'?\n(.*?)\n\1", text, re.S):
        compile(body, f"{SCRIPT}:{tag}", "exec")
    assert "set -Eeuo pipefail" in text


def test_trafl_waits_for_mosc_and_uses_correct_full_cohort() -> None:
    text = SCRIPT.read_text()
    assert "MOSC_FORMAL_TERMINAL" in text
    assert "arc15_hard100_arc2_full120_aug0_seed20260808" in text
    for budget in (16, 32, 128):
        assert f"nestedv1_aug{budget}_seed20260808" in text
    assert 'manifest["augmentation_rng_mode"] == "per_puzzle_v1"' in text
    assert '"arc15_hard100":100,"arc2_full120":172' in text


def test_trafl_has_real_batch_screen_and_matched_training_control() -> None:
    text = SCRIPT.read_text()
    assert "for batch in 2 4 8" in text
    assert 'r["peak_reserved_gib"] <= cap' in text
    assert "--trafl-mask-samples 4" in text
    assert "train_arm reinforce reinforce" in text
    assert "train_arm trafl trafl" in text
    assert "--optimizer adamw --learning-rate 1e-6" in text
    assert "--policy-epochs 1" in text
    assert "--position-coef 0 --entropy-coef 0" in text
    assert "--objective \"$objective\"" in text
    assert 'local arm="$1" objective="$2" out=' not in text
    assert 'local out="$RUN/arms/$arm"' in text


def test_trafl_uses_screening_ladder_without_winner_only_airv16() -> None:
    text = SCRIPT.read_text()
    assert "evaluate_one control 6250 16" in text
    assert 'for arm in reinforce trafl; do for step in 25 125' in text
    assert 't["pass@2"]>=bp2-0.01' in text
    assert 't["pass@16"]>=bdeep-0.01' in text
    assert "advance_to_airv32" in text
    assert "advance_to_airv128" in text
    assert '"selection_uses_query_labels":True' in text
    assert "TRAFL_FULLSUITE_TERMINAL" in text


def test_trafl_records_online_runs_and_source_provenance() -> None:
    text = SCRIPT.read_text()
    assert "WANDB_MODE=online" in text
    assert "--wandb-project ARC-2026-DRM-RL" in text
    assert "source_selection_is_label_informed" in text
    assert "training_uses_query_labels" in text
    assert "https://arxiv.org/abs/2605.13935" in text
