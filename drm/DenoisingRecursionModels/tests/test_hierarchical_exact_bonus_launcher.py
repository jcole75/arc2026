from pathlib import Path


def _launcher() -> str:
    return (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_gh200_w2048_hierarchical_exact_bonus_screen.sh"
    ).read_text(encoding="utf-8")


def test_hierarchical_screen_is_matched_and_serialized() -> None:
    launcher = _launcher()
    assert "input_denoising_lite_annealed_aux" in launcher
    assert "SOURCE_SHA=9c871f6d" in launcher
    assert "PAPO_FACTORIAL_COMPLETE" in launcher
    assert "flock -n 9" in launcher
    assert "bonus_weights=0.25,0.5,1.0" in launcher
    assert "--exact-reward-mode content_only" in launcher
    assert '--decoded-exact-bonus-weight "$bonus"' in launcher
    assert "--prompt-batch-size 8 --group-size 4" in launcher
    assert "--augmentation-views 2 --augmentation-view-mode full" in launcher
    assert "--gradient-boundaries 4" in launcher
    assert "--optimizer adamw --learning-rate 1e-6" in launcher
    assert "--seed \"$TRAIN_SEED\"" in launcher


def test_hierarchical_screen_smoke_covers_formal_view_and_bonus_path() -> None:
    launcher = _launcher()
    assert "CUDA_SMOKE_COMPLETE" in launcher
    assert "--augmentation-views 2 --augmentation-view-mode full" in launcher
    assert "--decoded-exact-bonus-weight 0.5" in launcher
    assert "rl/decoded_exact_bonus" in launcher
    assert "0.5*float(row['rl/decoded_exact'])" in launcher


def test_hierarchical_screen_reports_full_suite_without_selection_leakage() -> None:
    launcher = _launcher()
    assert "arc15_hard100_arc2_full120_aug32_seed20260808" in launcher
    assert "evaluators.0.pass_Ks=[1,2,5,10,32]" in launcher
    assert "len(queries)==272" in launcher
    assert "'arc15_hard100':100,'arc2_full120':172" in launcher
    assert "selection=none; report all arms and both milestones" in launcher
    assert "MILESTONES=(25 125)" in launcher
    assert "HIERARCHICAL_REWARD_GPU_EVALUATIONS_COMPLETE" in launcher
    assert "HIERARCHICAL_REWARD_COMPLETE" in launcher


def test_hierarchical_screen_assigns_dependent_locals_sequentially() -> None:
    launcher = _launcher()
    assert 'local out="$RUN_ROOT/arms/$arm" checkpoint=' not in launcher
    assert 'local arm="$1" bonus="$2" out=' not in launcher
    assert 'local arm="$1" step="$2" checkpoint=' not in launcher
    assert 'local out="$RUN_ROOT/evals/$arm/airv32" metrics=' not in launcher
