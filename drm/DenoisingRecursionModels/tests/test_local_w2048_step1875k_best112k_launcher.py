from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_launcher_preserves_best_protocol_in_example_space():
    text = (
        ROOT / "scripts/run_local_w2048_step1875k_best112k_eval.sh"
    ).read_text()
    assert "SOURCE_SHA256=c7babd9d" in text
    assert "TTT_BATCH=12" in text
    assert "TTT_STEPS=9334" in text
    assert "WARMUP_STEPS=1334" in text
    assert "TTT_EXAMPLES=112008" in text
    assert 'optimizer=adam_atan2 lr=6e-5' in text
    assert 'lr_min_ratio=0.1 weight_decay=0.1' in text
    assert '--ema-rate 0.999' in text
    assert 'augment_train=true' in text
    assert 'augment_dihedral=true augment_color=true augment_translate=true' in text
    assert 'for airv in 8 32 64 128' in text
    assert 'halt_loss_backprop_to_backbone' in text
    assert 'test "$(findmnt -n -o TARGET -T "$EXT")" = "$EXT"' in text


def test_launcher_is_resumable_and_fail_closed():
    text = (
        ROOT / "scripts/run_local_w2048_step1875k_best112k_eval.sh"
    ).read_text()
    assert 'flock -n 9 || exit 0' in text
    assert 'test -s "$RUN/checkpoints/step_$TTT_STEPS"' in text
    assert 'test -s "$metrics"' in text
    assert 'touch "$RUN/COMPLETE"' in text
    assert "printf '%s  %s\\n' \"$SOURCE_SHA256\" \"$SOURCE\" | sha256sum -c -" in text
