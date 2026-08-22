from types import SimpleNamespace

import pytest

from pretrain import _build_eval_weight_noise_schedule


def config(**overrides):
    values = {
        "eval_drm_recurrent_weight_noise_relative_std": 0.0,
        "eval_drm_recurrent_weight_noise_seed": None,
        "eval_drm_recurrent_weight_noise_scope": "all",
        "eval_drm_recurrent_weight_noise_hold_calls": 0,
        "eval_drm_recurrent_weight_noise_anneal_calls": 0,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_disabled_schedule_is_exact_clean_control():
    assert (
        _build_eval_weight_noise_schedule(
            config(), use_drm_eval=True, total_calls=16, default_seed=9
        )
        is None
    )


def test_enabled_schedule_uses_matched_default_seed_and_clean_tail():
    schedule = _build_eval_weight_noise_schedule(
        config(
            eval_drm_recurrent_weight_noise_relative_std=0.001,
            eval_drm_recurrent_weight_noise_hold_calls=6,
            eval_drm_recurrent_weight_noise_anneal_calls=2,
        ),
        use_drm_eval=True,
        total_calls=16,
        default_seed=20260803,
    )
    assert schedule is not None
    assert schedule.seed == 20260803
    assert schedule.clean_tail_calls == 8
    assert schedule.scale(7) == pytest.approx(0.0, abs=1e-15)
    assert schedule.scale(15) == 0.0


def test_enabled_schedule_rejects_non_drm_and_overlong_windows():
    enabled = config(
        eval_drm_recurrent_weight_noise_relative_std=0.001,
        eval_drm_recurrent_weight_noise_hold_calls=6,
        eval_drm_recurrent_weight_noise_anneal_calls=2,
    )
    with pytest.raises(ValueError, match="requires DRM"):
        _build_eval_weight_noise_schedule(
            enabled, use_drm_eval=False, total_calls=0, default_seed=1
        )
    with pytest.raises(ValueError, match="cannot exceed"):
        _build_eval_weight_noise_schedule(
            enabled, use_drm_eval=True, total_calls=7, default_seed=1
        )


def test_disabled_schedule_rejects_misleading_schedule_fields():
    with pytest.raises(ValueError, match="disabled"):
        _build_eval_weight_noise_schedule(
            config(eval_drm_recurrent_weight_noise_hold_calls=1),
            use_drm_eval=True,
            total_calls=16,
            default_seed=1,
        )
