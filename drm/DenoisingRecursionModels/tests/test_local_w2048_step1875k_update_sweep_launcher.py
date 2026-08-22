from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts/run_local_w2048_step1875k_update_sweep.sh"


def test_update_sweep_has_independent_matched_protocols():
    text = LAUNCHER.read_text()
    assert "ARMS=(2500 3500 5000)" in text
    assert "TTT_BATCH=12" in text
    assert "WARMUP_STEPS=500" in text
    assert 'for steps in "${ARMS[@]}"' in text
    assert '--adapt-epochs "$steps"' in text
    assert '--max-steps "$steps"' in text
    assert "optimizer=adam_atan2 lr=6e-5" in text
    assert "lr_min_ratio=0.1 weight_decay=0.1" in text
    assert "augment_dihedral=true augment_color=true augment_translate=true" in text
    assert 'a["invocation_effective_examples"] == batch * steps' in text


def test_update_sweep_waits_and_promotes_only_the_screen_winner():
    text = LAUNCHER.read_text()
    assert 'while ! test -f "$PREDECESSOR/COMPLETE"' in text
    assert 'if test -f "$PREDECESSOR/FAILED"' in text
    assert 'selection_is_label_informed' in text
    assert 'r["pass@2"], r["pass@1"], r["pass@8"]' in text
    assert 'for airv in 32 64 128' in text
    assert 'touch "$RUN/COMPLETE"' in text
