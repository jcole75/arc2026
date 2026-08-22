from pathlib import Path


def test_w1280_gempo_transfer_launcher_is_bounded_and_replicated():
    text = (Path(__file__).parents[1] / "scripts/run_gh200_w1280_gempo_full_transform.sh").read_text()
    assert 'SOURCE_SEED="${DRM_SOURCE_SEED:?set DRM_SOURCE_SEED to 0 or 1}"' in text
    assert "SOURCE_SHA=3e6dc226569ed3796d1f1a26a5303b8072d1a6b0645d419c7737a655ad950ca4" in text
    assert "SOURCE_SHA=4e4097fa2d343c283ba412ec4f535a33322de48fabd775337bfe991f66c08b9a" in text
    assert 'RL_STEPS="${DRM_RL_STEPS:-25}"' in text
    assert 'RL_LR="${DRM_RL_LR:-1.5e-6}"' in text
    assert 'PROMPT_BATCH="${DRM_PROMPT_BATCH:-16}"' in text
    assert 'BOUNDARY_SELECTION="${DRM_BOUNDARY_SELECTION:-random_uniform_all}"' in text
    assert 'VIEW_CREDIT_MODE="${DRM_VIEW_CREDIT_MODE:-transform_pooled}"' in text
    assert 'GENERALIZATION_COEF="${DRM_GENERALIZATION_COEF:-0}"' in text
    assert 'TOKEN_OBJECTIVE="${DRM_TOKEN_OBJECTIVE:-gempo}"' in text
    assert '--steps "$RL_STEPS"' in text
    assert '--prompt-batch-size "$PROMPT_BATCH"' in text
    assert 'AUGMENTATION_VIEWS="${DRM_AUGMENTATION_VIEWS:-2}"' in text
    assert 'AUGMENTATION_VIEW_MODE="${DRM_AUGMENTATION_VIEW_MODE:-full}"' in text
    assert '--augmentation-views "$AUGMENTATION_VIEWS" --augmentation-view-mode "$AUGMENTATION_VIEW_MODE"' in text
    assert 'CHECKPOINT_INTERVAL="${DRM_CHECKPOINT_INTERVAL:-$RL_STEPS}"' in text
    assert 'CHECKPOINT_KEEP="${DRM_CHECKPOINT_KEEP:-1}"' in text
    assert 'EVAL_STEPS="${DRM_EVAL_STEPS:-$RL_STEPS}"' in text
    assert 'for EVAL_STEP in $EVAL_STEPS; do' in text
    assert '--checkpoint-interval "$CHECKPOINT_INTERVAL" --checkpoint-keep "$CHECKPOINT_KEEP"' in text
    assert 'POLICY_EPOCHS="${DRM_POLICY_EPOCHS:-1}"' in text
    assert 'HOLDER_P_START="${DRM_HOLDER_P_START:-}"' in text
    assert 'EXACT_REWARD_MODE="${DRM_EXACT_REWARD_MODE:-decoded}"' in text
    assert 'EXTRA_ARGS+=(--holder-p-start "$HOLDER_P_START" --holder-p-end "$HOLDER_P_END"' in text
    assert '--policy-epochs "$POLICY_EPOCHS"' in text
    assert '--sft-coef "$SFT_COEF" --position-coef "$POSITION_COEF" --entropy-coef "$ENTROPY_COEF"' in text
    assert '--objective holder --expected-checkpoint-step "$RL_STEPS"' in text
    assert '--expected-optimizer-updates "$((RL_STEPS * POLICY_EPOCHS))"' in text
    assert '--view-credit-mode "$VIEW_CREDIT_MODE"' in text
    assert '--token-objective "$TOKEN_OBJECTIVE"' in text
    assert '--learning-rate "$RL_LR"' in text
    assert '--gradient-boundary-selection "$BOUNDARY_SELECTION"' in text
    assert '--view-credit-mode "$VIEW_CREDIT_MODE"' in text
    assert '--generalization-advantage-coef "$GENERALIZATION_COEF"' in text
    assert "global_batch_size=128" in text
    assert "arc15_hard20_arc2_holdout30_aug8" in text
    assert "pass@2']==0.31" in text
