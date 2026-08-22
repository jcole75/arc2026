import json
from pathlib import Path
import re
import sys

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "run_gh200_w1280_step1600k_fullsuite_sweep.sh"
CONFIG = "cfg_full_ttt_airv_support_w1280_c4_halt_detached_arc15hard20_arc2holdout30_eval"


def _embedded_python(tag: str) -> str:
    match = re.search(
        rf"<<'?{tag}'?\n(.*?)\n{tag}",
        LAUNCHER.read_text(),
        flags=re.DOTALL,
    )
    assert match is not None
    return match.group(1)


def test_w1280_launcher_embedded_python_is_syntactically_valid() -> None:
    text = LAUNCHER.read_text()
    blocks = re.findall(
        r"<<'?([A-Z][A-Z0-9_]*)'?\n(.*?)\n\1",
        text,
        flags=re.DOTALL,
    )
    assert {tag for tag, _ in blocks} == {
        "PY_CONFIG",
        "PY_DEV50_DATA",
        "PY_SEPARATION",
        "PY_PROTOCOL",
        "PY_TTT_BATCH",
        "PY_EXPOSURE_STEPS",
        "PY_EVAL_BATCH",
        "PY_SOURCE_AIRV8",
        "PY_BATCH_QUALITY",
        "PY_SCREEN_STEPS",
        "PY_OPT_SELECTION",
        "PY_REUSE",
        "PY_FINAL_STEPS",
        "PY_STEP_SELECTION",
        "PY_FINAL",
        "PY_TERMINAL_RECOVERY",
    }
    for tag, body in blocks:
        compile(body, f"{LAUNCHER}:{tag}", "exec")


def test_w1280_inference_batch_selection_rejects_faster_unsafe_batch(
    tmp_path: Path, monkeypatch,
) -> None:
    for batch, seconds, peak_reserved_gib in (
        (128, 12.0, 80.0),
        (192, 6.0, 90.0),
    ):
        path = tmp_path / "capacity" / f"eval_batch{batch}" / "step_1600000"
        path.mkdir(parents=True)
        (path / "metrics.json").write_text(json.dumps({
            "benchmark": {
                "evaluation_seconds": seconds,
                "cuda_peak_reserved_gib": peak_reserved_gib,
            }
        }))

    monkeypatch.setattr(sys, "argv", ["selector", str(tmp_path), "86", "128", "192"])
    exec(compile(_embedded_python("PY_EVAL_BATCH"), "PY_EVAL_BATCH", "exec"), {})

    selection = json.loads((tmp_path / "eval_batch_selection.json").read_text())
    assert selection["selected_batch"] == 128
    assert selection["headroom_limit_gib"] == 86.0


def test_w1280_dev50_config_contract() -> None:
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        cfg = compose(config_name=CONFIG)
    assert cfg.arch.hidden_size == 1280
    assert cfg.arch.support_context is True
    assert cfg.arch.halt_loss_backprop_to_backbone is False
    assert OmegaConf.to_container(cfg.evaluators[0].task_group_prefixes) == {
        "arc15_hard20": "arc15_hard20::",
        "arc2_holdout30": "arc2_holdout30::",
    }


def test_w1280_launcher_uses_online_augmentation_and_identity_ttt_data() -> None:
    text = LAUNCHER.read_text()
    assert "arc15_hard20_arc2_holdout30_aug0_seed20260810" in text
    assert "augment_train=true" in text
    assert "augment_dihedral=true" in text
    assert "augment_color=true" in text
    assert "augment_translate=true" in text
    assert '"num_aug"] == 0' in text
    assert "--online-steps" in text
    assert "--adapt-epochs" not in text
    assert '"epochs": 1' in text
    assert '"complete_puzzle_batches": True' in text
    assert '"stored_augmented_replay": False' in text
    assert '"task_shared_augmentation_components": ["dihedral", "color_permutation"]' in text
    assert '"pair_shared_augmentation_components": ["input_output_translation"]' in text
    assert "tests/test_puzzle_augmentation.py" in text
    assert "tests/test_online_ttt_protocol.py" in text
    assert "audit_ttt_data_separation.py" in text
    assert 'x["train_rows"]==174 and x["test_query_rows"]==70' in text
    assert 'x["query_labels_loaded_by_adaptation"] is False' in text
    assert "augmentation_implementation_sha256" in text
    assert "ttt_data_separation_audit_sha256" in text


def test_w1280_launcher_screens_capacity_before_formal_work() -> None:
    text = LAUNCHER.read_text()
    assert "--record-step-timings" in text
    assert "cuda_peak_reserved_gib" in text
    assert "mean_effective_batch" in text
    assert "invocation_effective_examples" in text
    assert "HEADROOM_GIB" in text
    assert "evaluators=[]" in text
    assert '"$PY" - "$RUN" "$HEADROOM_GIB" $EVAL_BATCHES' in text
    assert 'r["peak_reserved_gib"] <= limit' in text
    assert "no safe inference batch" in text
    assert '"headroom_gib": float(headroom_gib)' in text
    assert "trap - ERR" in text
    assert "OutOfMemoryError" in text
    assert 'test ! -s "$RUN/capacity/ttt_batch${batch}/OOM" || break' in text
    assert "ema=false" not in text
    assert "ema=true" not in text
    assert text.count("--ema-rate 0.999") == 1
    assert '--ema-rate "$ema_rate"' in text
    assert 'json.load(open(sys.argv[1]))["winner"]["ema_rate"]' in text
    assert '"$RUN/optimizer_lr_selection.json"' in text
    assert text.count('if ! test -f "$RUN/OPTIMIZER_SCREEN_MODEL_CLEANUP_COMPLETE"; then') == 3
    assert '"effective_ttt_examples_estimated":round(mean_examples*step)' in text
    assert 'snapshots[step]["invocation_effective_examples"]' not in text
    assert 'if "ARC/pass@10" in x:' in text
    assert '"selected_effective_ttt_examples_estimated"' in text
    assert text.index("run_speed_probe") < text.index("train_arm()")


def test_w1280_launcher_has_requested_batch_lr_optimizer_and_step_search() -> None:
    text = LAUNCHER.read_text()
    assert 'for batch in 32 "$FAST_BATCH"' in text
    for arm in (
        "adamatan_3e5", "adamatan_6e5", "adamatan_1e4_warm50",
        "adamatan_1e4_const",
        "adamw_3e5", "adamw_1e4", "adamw_3e4",
        "muon_0015", "muon_0020", "muon_0025",
    ):
        assert arm in text
    assert "SCREEN_EXAMPLES=12500" in text
    assert "FINAL_EXAMPLES=25100" in text
    assert "ceil(int(sys.argv[2])/mean)" in text
    assert "SCREEN_STEPS < 1000 ? SCREEN_STEPS : 1000" in text
    assert 'arm_step = min(1000, step) if arm.startswith("muon_") else step' in text
    assert "adamatan_1e4_const) opt=adam_atan2; lr=1e-4; mlr=0; warmup=0" in text
    assert 'lr_warmup_steps="$WARMUP"' in text
    assert "reuse_batch32_adamatan6e5" in text
    assert 'if test "$arm" = adamatan_6e5' in text
    assert 'ln "$source_arm/checkpoints/step_$step"' in text
    assert '"duplicate_bytes_added":0' in text
    assert '"lr_warmup_steps":0 if arm=="adamatan_1e4_const" else 50' in text
    assert '"lr_warmup_steps":warmup' in text
    assert '"optimizer_lr_screen"' in text
    assert '"optimizer":optimizer,"learning_rate":lr' in text
    assert '"selected_effective_ttt_examples"' in text
    assert '"formal_max_target_effective_examples":25100' in text
    assert '--ema-snapshot-steps "$STEP_3K" "$STEP_6K" "$STEP_12K"' in text
    assert '--online-steps "$FINAL_STEPS"' in text
    assert "targets=(3100,6300,12500,int(sys.argv[2]))" in text
    assert "One uninterrupted winner trajectory" in text
    assert "ceil(100000" not in text
    assert "--online-steps 25000" not in text
    assert '"effective_ttt_examples"' in text


def test_w1280_final_steps_are_derived_from_effective_examples(
    tmp_path: Path, monkeypatch, capsys,
) -> None:
    report = tmp_path / "finetune_report.json"
    report.write_text(json.dumps({
        "adaptation": {
            "invocation_effective_examples": 2240,
            "invocation_optimizer_steps": 35,
        }
    }))
    monkeypatch.setattr(sys, "argv", ["selector", str(report), "25100"])
    exec(compile(_embedded_python("PY_FINAL_STEPS"), "PY_FINAL_STEPS", "exec"), {})
    assert capsys.readouterr().out.strip() == "49 99 196 393"


def test_w1280_launcher_runs_bounded_airv_ladder_and_discloses_selection() -> None:
    text = LAUNCHER.read_text()
    assert "for airv in 8 32" in text
    assert '"arc15_hard20": {"tasks": 20' in text
    assert '"arc2_holdout30": {"tasks": 30' in text
    assert "selection_is_label_informed" in text
    assert "W1280_STEP1600K_DEV50_ONLINE_LOO_SWEEP_COMPLETE" in text
    for budget in (0, 8, 32):
        assert f"holdout30_aug{budget}_seed20260810" in text
    assert "hard100" not in text
    assert "full120" not in text
    assert "audit_ttt_eval_lineage.py" in text
    assert text.count("cohort_lineage_audit.json") >= 2
    assert '--training-artifact "$RUN/screen/$arm/checkpoints/finetune_report.json"' in text
    assert '--training-artifact "$FINAL_CKPT/finetune_report.json"' in text


def test_w1280_launcher_emits_checkpoint_bound_source_airv8_before_ttt() -> None:
    text = LAUNCHER.read_text()
    assert 'SOURCE_AIRV8_OUT="$RUN/formal/source/airv8"' in text
    assert 'payload["step"] == 1_600_000' in text
    assert 'Path(payload["checkpoint"]) == source' in text
    assert "assert len(queries) == 70" in text
    assert text.index("SOURCE_AIRV8_OUT=") < text.index("train_arm()")


def test_w1280_launcher_pins_checkpoint_model_code_contract() -> None:
    text = LAUNCHER.read_text()
    assert 'cmp "$ROOT/models/recursive_reasoning/rm.py" "$SOURCE_ROOT/rm.py"' in text
    assert 'cmp "$ROOT/models/losses.py" "$SOURCE_ROOT/losses.py"' in text
    assert 'int(payload["step"]) == 1_600_000' in text


def test_checkpoint_evaluation_defaults_missing_optional_policy_flags_off() -> None:
    # The step-1.6M checkpoint predates several optional inference policies.
    # Evaluation must preserve their historical disabled behavior.
    text = (ROOT / "pretrain.py").read_text()
    for field in (
        "diffusion_inference_iddm",
        "diffusion_inference_running_confidence_remasking",
        "diffusion_inference_spatial_frontier",
        "diffusion_inference_stability_weighted_decoding",
    ):
        assert f'"{field}",' in text
        assert re.search(rf'getattr\([^)]*"{field}"[^)]*False', text, re.DOTALL)


def test_w1280_launcher_records_realized_pretraining_mixture() -> None:
    text = LAUNCHER.read_text()
    for pool in (
        "drm_pool_nvarc_v2_all_seed42",
        "drm_pool_arc_mega_8m_seed1039",
        "drm_pool_arc_gen_v2_all_seed2036",
    ):
        assert pool in text
    assert 'requested_weights == [0.80, 0.15, 0.05]' in text
    assert 'cfg.get("data_sampling_weight_unit") or "family"' in text
    assert 'int(cfg["global_batch_size"]) == 128' in text
    assert "allocate_weighted_batch_sizes" in text
    assert "realized_batch_quota == [106, 17, 5]" in text
    assert '"pretraining_pool_metadata_sha256"' in text
    assert '"pretraining_realized_batch_quota"' in text
    assert '"pretraining_realized_example_fractions"' in text
    assert "realized example fractions are authoritative" in text


def test_w1280_cleanup_preserves_pretraining_and_selected_endpoints() -> None:
    text = LAUNCHER.read_text()
    assert "POST_SWEEP_CHECKPOINT_CLEANUP_COMPLETE" in text
    assert 'find "$RUN/screen" -type f' in text
    assert "training_state_step_*.pt" in text
    assert 'test "$name" != "step_$BEST_STEP"' in text
    assert 'test "$name" != "step_$FINAL_STEPS"' in text
    assert 'test -s "$FINAL_CKPT/step_$BEST_STEP"' in text
    assert 'test -s "$FINAL_CKPT/step_$FINAL_STEPS"' in text
    assert 'test -s "$SOURCE"' in text
    assert "recovered validated completed width-1280 dev50 sweep" in text
    assert "TTT_CAPACITY_MODEL_CLEANUP_COMPLETE" in text
    assert "OPTIMIZER_SCREEN_MODEL_CLEANUP_COMPLETE" in text
    assert text.index("TTT_CAPACITY_MODEL_CLEANUP_COMPLETE") < text.index(
        "# Capacity-only inference screen"
    )
    assert text.index("OPTIMIZER_SCREEN_MODEL_CLEANUP_COMPLETE") < text.index(
        "# One uninterrupted winner trajectory"
    )


def test_pretraining_handoff_ignores_stale_tmux_server_argv() -> None:
    text = LAUNCHER.read_text()
    assert "pretrain_python_active()" in text
    assert 'cat "/proc/$pid/comm"' in text
    assert "python|python3|python3.*" in text
    assert 'test ! -s "$SOURCE" || pretrain_python_active' in text
    assert 'test ! -s "$SOURCE" || pgrep -f' not in text


def test_pretrain_has_historical_nonelastic_checkpoint_import_fallback() -> None:
    text = (ROOT / "pretrain.py").read_text()
    assert "except ImportError:" in text
    assert "Checkpoints created before elastic recurrence was introduced" in text
