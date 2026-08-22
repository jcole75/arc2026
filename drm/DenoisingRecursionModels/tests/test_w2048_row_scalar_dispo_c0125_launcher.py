from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "run_gh200_w2048_row_scalar_dispo_c0125.sh"


def test_launcher_is_reduced_matched_interaction() -> None:
    text = LAUNCHER.read_text()
    assert "arc15_hard20_arc2_holdout30_aug0_seed20260810" in text
    assert "arc15_hard20_arc2_holdout30_aug8_seed20260810" in text
    assert "hard100" not in text and "full120" not in text
    assert "--augmentation-view-mode row_aligned" in text
    assert "--view-credit-mode generalized" in text
    assert "--row-exact-coef 0" in text
    assert "--fixed-state-step-coef 0.125" in text
    assert "--fixed-state-branches 2" in text
    assert "--fixed-state-late-power 4" in text
    assert "--generalization-advantage-coef 0" in text
    assert "RL_SEED=820234" in text


def test_launcher_smokes_before_formal_and_fails_closed() -> None:
    text = LAUNCHER.read_text()
    assert text.index("CUDA_SMOKE_COMPLETE") < text.index('OUT="$RUN/arm/$ARM"')
    assert "--steps 4 --checkpoint-interval 4" in text
    assert 'fixed_state_log_ratio_abs_max' in text
    assert "max(ratio)<=1e-3" in text
    assert "mean(active)>=0.10" in text
    assert "audit_rl_training_activity.py" in text
    assert "audit_ttt_eval_lineage.py" in text
    assert "compare_arc_candidate_ranks.py" in text


def test_launcher_embedded_python_is_syntactically_valid() -> None:
    text = LAUNCHER.read_text()
    blocks = re.findall(r"<<'([A-Z][A-Z0-9_]*)'\n(.*?)\n\1", text, re.DOTALL)
    assert {name for name, _ in blocks} == {
        "PY_HASHES", "PY_RECHECK", "PY_SMOKE", "PY_ACTIVITY", "PY_SUMMARY"
    }
    for name, body in blocks:
        compile(body, f"{LAUNCHER}:{name}", "exec")


def test_launcher_cleans_only_disposable_payloads() -> None:
    text = LAUNCHER.read_text()
    assert 'rm -f "$SMOKE/step_4"' in text
    assert 'find "$RUN" -type f -name \'training_state_step_*.pt\' -delete' in text
    assert 'if winner["arm"]!=t["arm"]' in text
    assert "ck.unlink()" in text
    assert "SOURCE" not in re.findall(r"rm[^\n]+", text)[-1]
