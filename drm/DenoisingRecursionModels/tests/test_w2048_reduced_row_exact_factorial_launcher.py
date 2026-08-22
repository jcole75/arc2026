from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts/run_gh200_w2048_reduced_row_exact_factorial.sh"


def test_factorial_is_reduced_and_serialized_after_controls() -> None:
    text = LAUNCHER.read_text()
    assert "DISPO_COVERAGE_SOURCE_CONTROL_TERMINAL" in text
    assert "DISPO_COVERAGE_SOURCE_CONTROL_COMPLETE" in text
    assert "arc15_hard20_arc2_holdout30_aug0_seed20260810" in text
    assert "arc15_hard20_arc2_holdout30_aug8_seed20260810" in text
    assert 'assert len(q)==70' in text
    assert "hard100" not in text
    assert "full120" not in text
    assert "AIRV-128" not in text
    assert "--steps 100000" not in text


def test_factorial_changes_only_exact_row_credit() -> None:
    text = LAUNCHER.read_text()
    assert 'train_arm row_aligned_scalar 0.0' in text
    assert 'train_arm row_aligned_exact05 0.5' in text
    assert text.count('--augmentation-view-mode row_aligned') == 1
    assert "--augmentation-views 2" in text
    assert "--prompt-batch-size 8 --group-size 4" in text
    assert "--optimizer adamw --learning-rate 1e-6" in text
    assert "--steps 100" in text
    assert "RL_SEED=820234" in text
    assert "--fixed-state-step-coef" not in text
    assert "tests/test_train_drm_rl_views.py" in text


def test_factorial_audits_pairs_and_cleans_nonwinner() -> None:
    text = LAUNCHER.read_text()
    assert "audit_rl_training_activity.py" in text
    assert "audit_ttt_eval_lineage.py" in text
    assert "row_scalar_vs_exact_paired_rank.json" in text
    assert "compare_arc_candidate_ranks.py" in text
    assert '"controlled_change":"row_exact_coef 0.0 to 0.5"' in text
    assert "checkpoint_cleanup.json" in text


def test_factorial_embedded_python_compiles() -> None:
    text = LAUNCHER.read_text()
    blocks = re.findall(r"<<'(?P<tag>PY_[A-Z_]+)'\n(?P<body>.*?)\n(?P=tag)", text, re.S)
    assert len(blocks) == 3
    for tag, body in blocks:
        compile(body, tag, "exec")
