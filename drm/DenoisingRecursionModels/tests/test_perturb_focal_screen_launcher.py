from pathlib import Path


SCRIPT = Path("scripts/run_local_w1280_perturb_focal_screen.sh")


def test_screen_has_matched_exposure_and_all_preregistered_arms() -> None:
    text = SCRIPT.read_text()
    assert 'STEPS="${DRM_TTT_STEPS:-1750}"' in text
    assert 'BATCH="${DRM_TTT_BATCH:-32}"' in text
    for arm in (
        "control",
        "noise_half",
        "noise_three_quarter",
        "noise_cycle1",
        "noise_cycle2",
        "focal_full",
        "focal1_final_quarter",
        "focal2_final_quarter",
    ):
        assert arm in text
    assert "++arch.training_recurrent_weight_noise_anneal_end_step=875" in text
    assert "++arch.training_recurrent_weight_noise_anneal_end_step=1313" in text
    assert "++arch.focal_loss_start_step=1313" in text
    assert "++arch.focal_loss_ramp_steps=125" in text


def test_screen_compares_clean_and_noisy_inference() -> None:
    text = SCRIPT.read_text()
    assert 'eval_arm "$arm" clean' in text
    assert 'eval_arm "$arm" noisy' in text
    assert "--parameter-noise-relative-std 0.001" in text
    assert '"ARC/pass@2"' in text


def test_screen_pins_and_rechecks_implementation_hashes() -> None:
    text = SCRIPT.read_text()
    assert 'sha256sum "${code_files[@]}" > "$RUN/code.sha256"' in text
    assert 'sha256sum -c "$RUN/code.sha256"' in text
    assert text.count("verify_code") >= 3
