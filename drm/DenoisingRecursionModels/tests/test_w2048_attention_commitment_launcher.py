from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/run_gh200_w2048_attention_commitment_diagnostic.sh"


def test_launcher_is_support_only_and_hash_guarded():
    text = SCRIPT.read_text()
    assert "adaptive_support_leave_one_out_dev50_aug0_seed20260811" in text
    assert "--expected-checkpoint-sha256" in text
    assert "--prompts \"$PROMPTS\"" in text
    assert "--prompt-batch-size \"$BATCH\"" in text
    assert 'BATCH="${DRM_PROMPT_BATCH_SIZE:-4}"' in text
    assert "WANDB_MODE=disabled" in text
    assert "ATTENTION_COMMITMENT_DIAGNOSTIC_COMPLETE" in text
    assert "arc15_hard20_arc2_holdout30" not in text
