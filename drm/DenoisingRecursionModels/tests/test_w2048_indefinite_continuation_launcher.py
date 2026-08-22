from pathlib import Path


SCRIPT = (
    Path(__file__).parents[1]
    / "scripts"
    / "supervise_gh200_w2048_standard_continuation_indefinitely.sh"
)


def test_indefinite_supervisor_has_no_terminal_training_step() -> None:
    text = SCRIPT.read_text()
    assert "while true; do" in text
    assert "target_step=$((resume_step + CHUNK_STEPS))" in text
    assert '"terminal_step": None' in text
    assert "PRETRAIN_COMPLETE" not in text.replace(
        'if [[ -f "$RUN_ROOT/PRETRAIN_COMPLETE" ]]', ""
    ).replace(
        'mv "$RUN_ROOT/PRETRAIN_COMPLETE" "$RUN_ROOT/LEGACY_2M_MILESTONE_COMPLETE"',
        "",
    )
    assert "target_step=2000000" not in text
    assert "DRM_STOP_STEP" not in text


def test_indefinite_supervisor_preserves_mainline_recipe_and_lineage() -> None:
    text = SCRIPT.read_text()
    for required in (
        "WANDB_RUN_ID=\"$RUN_ID\" WANDB_RESUME=allow",
        "resume_checkpoint_state=true",
        "optimizer_state_resumed",
        '"optimizer": "adam_atan2"',
        '"lr": 6e-6',
        '"lr_schedule": "constant"',
        '"warmup_steps": 0',
        '"data_sampling_weights": [0.8, 0.15, 0.05]',
        '"data_sampling_weight_unit": "example"',
        '"realized_examples_per_batch": [51, 10, 3]',
        "global_batch_size=64",
        "checkpoint_interval_steps=25000",
        "save_optimizer_state=true",
        "data_seed_offset=\"$resume_step\"",
    ):
        assert required in text


def test_indefinite_supervisor_waits_for_current_owner_before_handoff() -> None:
    text = SCRIPT.read_text()
    assert 'tmux has-session -t "$CURRENT_SESSION"' in text
    assert 'touch "$RUN_ROOT/INDEFINITE_SUPERVISOR_ACTIVE"' in text
    assert "indefinite_milestones.jsonl" in text
    assert 'test -s "$target_checkpoint"' in text
