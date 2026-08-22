from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "run_gh200_w2048_row_scalar_dispo_seed_factorial.sh"


def test_factorial_is_matched_reduced_seed_replication() -> None:
    text = LAUNCHER.read_text()
    assert "RL_SEED=820235" in text
    assert "arc15_hard20_arc2_holdout30_aug0_seed20260810" in text
    assert "arc15_hard20_arc2_holdout30_aug8_seed20260810" in text
    assert "hard100" not in text and "full120" not in text
    assert "train_arm row_scalar_seed820235 0" in text
    assert "train_arm row_scalar_dispo0125_seed820235 0.125" in text
    assert "--augmentation-view-mode row_aligned" in text
    assert "--row-exact-coef 0" in text
    assert '--fixed-state-step-coef "$fixed_coef"' in text


def test_factorial_waits_for_validated_smoke_and_audits_each_arm() -> None:
    text = LAUNCHER.read_text()
    assert "ROW_SCALAR_DISPO_C0125_COMPLETE" in text
    assert "CUDA_SMOKE_COMPLETE" in text
    assert "audit_rl_training_activity.py" in text
    assert "audit_ttt_eval_lineage.py" in text
    assert "mean(active)>=0.10" in text
    assert "max(ratio)<=1e-3" in text
    assert "compare_arc_candidate_ranks.py" in text


def test_factorial_embedded_python_is_valid() -> None:
    text = LAUNCHER.read_text()
    blocks = re.findall(r"<<'([A-Z][A-Z0-9_]*)'\n(.*?)\n\1", text, re.DOTALL)
    assert {name for name, _ in blocks} == {
        "PY_HASHES", "PY_RECHECK", "PY_ACTIVITY", "PY_SUMMARY"
    }
    for name, body in blocks:
        compile(body, f"{LAUNCHER}:{name}", "exec")


def test_factorial_selection_cleans_only_loser() -> None:
    text = LAUNCHER.read_text()
    assert 'selection":"combined p2, p8, cell, p1"' in text
    assert "loser=next" in text and "lp.unlink()" in text
    assert 'find "$RUN" -type f -name \'training_state_step_*.pt\' -delete' in text
