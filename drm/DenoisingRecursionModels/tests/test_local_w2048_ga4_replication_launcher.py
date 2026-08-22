from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/run_local_w2048_step1800k_ga4_replicate17p78.sh"


def test_launcher_matches_record_optimizer_dynamics() -> None:
    text = SCRIPT.read_text(encoding="utf-8")
    assert "SOURCE_SHA256=753e0d70c7f58b687fd7b92da6abdc1802cb952875c90b465ef622a9072b3825" in text
    assert "MICROBATCH=8" in text
    assert "GRADIENT_ACCUMULATION=4" in text
    assert "OPTIMIZER_BATCH=32" in text
    assert "TTT_STEPS=3500" in text
    assert "TTT_EXAMPLES=112000" in text
    assert "WARMUP_STEPS=500" in text
    assert "AIRV=32" in text
    assert '--gradient-accumulation-steps "$GRADIENT_ACCUMULATION"' in text
    assert 'optimizer=adam_atan2 lr=6e-5' in text
    assert 'lr_min_ratio=0.1 weight_decay=0.1' in text
    assert '--ema-rate 0.999' in text
    assert 'augment_dihedral=true augment_color=true augment_translate=true' in text


def test_launcher_fails_closed_on_protocol_and_source() -> None:
    text = SCRIPT.read_text(encoding="utf-8")
    assert "sha256sum -c -" in text
    assert 'r["source"]["step"] == 1_800_000' in text
    assert 'a["optimizer_batch_size"] == optimizer_batch == micro * accumulation' in text
    assert 'a["invocation_effective_examples"] == examples == steps * optimizer_batch' in text
    assert 'c["arch"]["halt_loss_backprop_to_backbone"] is False' in text
    assert 'touch "$RUN/COMPLETE"' in text
