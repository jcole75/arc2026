from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "run_gh200_w2048_holderpo_static_replication.sh"


def test_static_holder_replication_is_independent_and_matched() -> None:
    text = LAUNCHER.read_text()
    assert "ORIGINAL_SEED=820081" in text
    assert 'REPLICATION_SEED="${DRM_REPLICATION_SEED:-820181}"' in text
    assert 'HOLDER_P="${DRM_HOLDER_P:-2}"' in text
    assert '--holder-p-start "$HOLDER_P" --holder-p-end "$HOLDER_P"' in text
    assert "--steps \"$RL_STEPS\" --policy-epochs \"$POLICY_EPOCHS\"" in text
    assert "--prompt-batch-size 8 --group-size 4 --augmentation-views 2" in text
    assert "--optimizer adamw --learning-rate 1e-6" in text
    assert "--exact-reward-mode decoded" in text
    assert 'Path(original["load_checkpoint"]) == source' in text
    assert 'Path(original["data_path"]) == train_path.parent' in text
    assert "6b47ad973196b5f628a39ec122fc91bd563ce4595ae279f7616495996b4383ca" in text
    assert 'original["optimizer"] == "adamw"' in text
    assert 'original["group_size"] == 4' in text


def test_static_holder_replication_uses_correct_full_suite_without_promotion() -> None:
    text = LAUNCHER.read_text()
    assert "arc15_hard100_arc2_full120_aug0_seed20260808" in text
    assert "arc15_hard100_arc2_full120_aug32_seed20260808" in text
    assert "arc15_hard100_arc2_full120_aug128_seed20260808" in text
    assert "evaluate 32" in text and "evaluate 128" in text
    assert '"selection_is_label_informed": False' in text
    assert '"arc15_hard100": 100' in text
    assert '"arc2_full120": 172' in text
    assert "HOLDER_STATIC_REPLICATION_TERMINAL" in text
    assert 'TERMINAL_MARKER="${DRM_TERMINAL_MARKER:-HOLDER_STATIC_REPLICATION_TERMINAL}"' in text


def test_static_holder_replication_has_real_preflight_and_activity_audit() -> None:
    text = LAUNCHER.read_text()
    assert "CUDA_SMOKE_COMPLETE" in text
    assert "audit_ttt_eval_lineage.py" in text
    assert "audit_rl_training_activity.py" in text
    assert "EXPECTED_UPDATES=$((RL_STEPS * POLICY_EPOCHS))" in text
    assert "expected-optimizer-updates \"$EXPECTED_UPDATES\"" in text
    assert "compare_arc_candidate_ranks.py" in text
    assert "--paired-samples 100000" in text
    assert "original_vs_replication_airv$views.json" in text
    assert 'paired_pids+=("$!")' in text
    assert "CUDA_SMOKE_CHECKPOINT_CLEANED" in text
    assert 'rm -f "$RUN_ROOT/cuda_smoke/step_1"' in text


def test_static_holder_replication_embedded_python_compiles() -> None:
    text = LAUNCHER.read_text()
    blocks = re.findall(r"<<'?(PY[A-Z0-9_]*)'?\n(.*?)\n\1", text, flags=re.DOTALL)
    assert len(blocks) == 6
    for tag, body in blocks:
        compile(body, f"{LAUNCHER}:{tag}", "exec")
