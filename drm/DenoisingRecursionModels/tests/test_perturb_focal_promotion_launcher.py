from pathlib import Path


SCRIPT = Path("scripts/run_local_w1280_perturb_focal_promotions.sh")


def test_promotion_waits_for_pilot_and_uses_full_matched_exposure() -> None:
    text = SCRIPT.read_text()
    assert 'while ! test -f "$PILOT/COMPLETE"' in text
    assert "STEPS=3500" in text and "BATCH=32" in text
    assert "scripts/select_perturb_focal_screen.py" in text
    assert "train_arm 0 control" in text
    assert "eval_arm 0 control clean 8" in text
    assert "train_arm 1 control" in text
    assert "DRM_ANCHOR_ROOT" not in text


def test_promotion_has_full_scale_schedules_and_nested_airv() -> None:
    text = SCRIPT.read_text()
    assert "anneal_end_step=1750" in text
    assert "anneal_end_step=2625" in text
    assert "focal_loss_start_step=2625" in text
    assert "focal_loss_ramp_steps=250" in text
    assert 'eval_arm 0 "$arm" "$mode" 32' in text
    assert 'eval_arm 0 "$arm" "$mode" 128' in text


def test_promotion_requires_the_pilot_source_contract() -> None:
    text = SCRIPT.read_text()
    assert 'test -s "$PILOT/code.sha256"' in text
    assert 'sha256sum -c "$PILOT/code.sha256"' in text
