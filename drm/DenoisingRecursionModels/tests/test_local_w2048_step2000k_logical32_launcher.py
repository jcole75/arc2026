from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/run_local_w2048_step2000k_logical32_ga4_best_eval.sh"


def test_launcher_pins_latest_source_and_corrected_logical_batch() -> None:
    text = SCRIPT.read_text(encoding="utf-8")
    assert "SOURCE_SHA256=64720291e78e4169b314c99aeb073456cbd90760e87d10ee3c0a1e29d5f10650" in text
    assert 'assert r["source"]["step"] == 2_000_000' in text
    assert "MICROBATCH=8" in text
    assert "GRADIENT_ACCUMULATION=4" in text
    assert "OPTIMIZER_BATCH=32" in text
    assert "TTT_STEPS=3500" in text
    assert "TTT_EXAMPLES=112000" in text
    assert 'a["logical_dataloader_batch_size"] == 32' in text
    assert 'a["logical_dataloader_batches_consumed"] == 3_500' in text
    assert '--gradient-accumulation-steps "$GRADIENT_ACCUMULATION"' in text
    assert 'optimizer=adam_atan2 lr=6e-5' in text
    assert 'touch "$RUN/COMPLETE"' in text


def test_launcher_is_queued_behind_corrected_step1800k() -> None:
    text = SCRIPT.read_text(encoding="utf-8")
    assert "drm_w2048_step1800k_logical32_ga4_b8_replicate17p78_local_20260815/COMPLETE" in text
    assert 'until test -e "$PREDECESSOR"' in text
