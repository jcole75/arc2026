from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/run_local_w2048_step1975k_ga4_best_eval.sh"


def test_latest_checkpoint_launcher_is_exact_and_serialized() -> None:
    text = SCRIPT.read_text(encoding="utf-8")
    assert "step_1975000" in text
    assert "SOURCE_SHA256=67a0a5bb4c7c9f890be750796f2643db6d642eec8067f8fdcab12f37c73a1973" in text
    assert 'until test -e "$PREDECESSOR"' in text
    assert "MICROBATCH=8" in text
    assert "GRADIENT_ACCUMULATION=4" in text
    assert "OPTIMIZER_BATCH=32" in text
    assert "TTT_STEPS=3500" in text
    assert "TTT_EXAMPLES=112000" in text
    assert "WARMUP_STEPS=500" in text
    assert "AIRV=32" in text
    assert '--gradient-accumulation-steps "$GRADIENT_ACCUMULATION"' in text
    assert 'optimizer=adam_atan2 lr=6e-5' in text
    assert '--ema-rate 0.999' in text


def test_latest_checkpoint_launcher_has_atomic_guards() -> None:
    text = SCRIPT.read_text(encoding="utf-8")
    assert "sha256sum -c -" in text
    assert 'r["source"]["step"] == 1_975_000' in text
    assert 'a["optimizer_batch_size"] == 32' in text
    assert 'a["invocation_effective_examples"] == 112_000' in text
    assert 'c["arch"]["halt_loss_backprop_to_backbone"] is False' in text
    assert 'touch "$RUN/COMPLETE"' in text
