"""Tests for TRM-style latent refinement module."""

from __future__ import annotations

import math
import pytest
import torch

from modules.latent_refinement import (
    LatentRefinementSettings,
    LatentRefinementTrainingSettings,
    corrupt_hidden_states,
    corrupt_hidden_states_span,
    schedule_corruption,
    build_latent_refinement_settings_from_config,
)


class TestScheduleCorruption:
    """Tests for the schedule_corruption function."""

    def test_schedule_returns_start_at_step_1(self):
        """At step 1 (high noise), should return close to start value."""
        result = schedule_corruption(1, 8, start=0.4, end=0.05, schedule="cosine")
        # Step 1 is high corruption (reverse time)
        assert result >= 0.35, f"Expected high corruption at step 1, got {result}"

    def test_schedule_returns_end_at_last_step(self):
        """At last step (low noise), should return close to end value."""
        result = schedule_corruption(8, 8, start=0.4, end=0.05, schedule="cosine")
        # Last step is low corruption
        assert result <= 0.1, f"Expected low corruption at last step, got {result}"

    def test_cosine_schedule_is_smooth(self):
        """Cosine schedule should have smooth transitions."""
        values = [schedule_corruption(s, 10, 0.4, 0.05, "cosine") for s in range(1, 11)]
        # Should be monotonically decreasing
        for i in range(len(values) - 1):
            assert values[i] >= values[i + 1], f"Not monotonic at step {i+1}"

    def test_linear_schedule(self):
        """Linear schedule should decrease linearly."""
        values = [schedule_corruption(s, 10, 0.4, 0.05, "linear") for s in range(1, 11)]
        # Should be monotonically decreasing
        for i in range(len(values) - 1):
            assert values[i] >= values[i + 1], f"Not monotonic at step {i+1}"

    def test_sqrt_schedule(self):
        """Sqrt schedule should work."""
        values = [schedule_corruption(s, 10, 0.4, 0.05, "sqrt") for s in range(1, 11)]
        # Should be monotonically decreasing
        for i in range(len(values) - 1):
            assert values[i] >= values[i + 1], f"Not monotonic at step {i+1}"

    def test_single_step_returns_end(self):
        """With only 1 step, should return end value."""
        result = schedule_corruption(1, 1, start=0.4, end=0.05, schedule="cosine")
        assert result == 0.05


class TestCorruptHiddenStates:
    """Tests for the corrupt_hidden_states function."""

    def test_gaussian_corruption_changes_values(self):
        """Gaussian corruption should modify hidden states."""
        hidden = torch.randn(2, 10, 64)
        corrupted = corrupt_hidden_states(hidden, 0.3, "gaussian")
        assert not torch.allclose(hidden, corrupted), "Corruption should change values"

    def test_gaussian_corruption_with_zero_prob_unchanged(self):
        """Zero corruption probability should not change values."""
        hidden = torch.randn(2, 10, 64)
        corrupted = corrupt_hidden_states(hidden, 0.0, "gaussian")
        assert torch.allclose(hidden, corrupted), "Zero corruption should leave unchanged"

    def test_dropout_corruption_zeros_some_values(self):
        """Dropout corruption should zero out some positions."""
        hidden = torch.ones(2, 10, 64)
        corrupted = corrupt_hidden_states(hidden, 0.5, "dropout")
        # Some values should be zero (or near zero due to scaling)
        # With 50% dropout, we expect roughly half to be zeroed
        zero_mask = (corrupted.abs() < 0.01).float()
        zero_fraction = zero_mask.mean().item()
        assert 0.3 < zero_fraction < 0.7, f"Expected ~50% zeros, got {zero_fraction*100:.1f}%"

    def test_zero_corruption_zeros_values(self):
        """Zero corruption should zero out positions without scaling."""
        hidden = torch.ones(2, 10, 64)
        corrupted = corrupt_hidden_states(hidden, 0.5, "zero")
        # Should have zeros
        has_zeros = (corrupted == 0).any()
        assert has_zeros, "Zero corruption should create zeros"

    def test_shape_preserved(self):
        """Corruption should preserve tensor shape."""
        hidden = torch.randn(4, 20, 128)
        for corruption_type in ["gaussian", "dropout", "zero"]:
            corrupted = corrupt_hidden_states(hidden, 0.3, corruption_type)
            assert corrupted.shape == hidden.shape, f"{corruption_type} changed shape"

    def test_deterministic_with_seed(self):
        """Same seed should produce same corruption."""
        hidden = torch.randn(2, 10, 64)
        c1 = corrupt_hidden_states(hidden, 0.3, "gaussian", seed=42)
        c2 = corrupt_hidden_states(hidden, 0.3, "gaussian", seed=42)
        assert torch.allclose(c1, c2), "Same seed should produce same result"

    def test_different_seeds_different_results(self):
        """Different seeds should produce different corruption."""
        hidden = torch.randn(2, 10, 64)
        c1 = corrupt_hidden_states(hidden, 0.3, "gaussian", seed=42)
        c2 = corrupt_hidden_states(hidden, 0.3, "gaussian", seed=123)
        assert not torch.allclose(c1, c2), "Different seeds should produce different results"

    def test_invalid_corruption_type_raises(self):
        """Invalid corruption type should raise ValueError."""
        hidden = torch.randn(2, 10, 64)
        with pytest.raises(ValueError, match="Unknown corruption_type"):
            corrupt_hidden_states(hidden, 0.3, "invalid_type")


class TestCorruptHiddenStatesSpan:
    """Tests for span-based hidden state corruption."""

    def test_span_corruption_zeros_contiguous_regions(self):
        """Span corruption should zero out contiguous regions."""
        hidden = torch.ones(2, 20, 64)
        corrupted = corrupt_hidden_states_span(hidden, 0.3, mean_span_len=3)
        # Should have some zeros
        has_zeros = (corrupted == 0).any()
        assert has_zeros, "Span corruption should create zeros"

    def test_span_corruption_preserves_shape(self):
        """Span corruption should preserve tensor shape."""
        hidden = torch.randn(4, 30, 128)
        corrupted = corrupt_hidden_states_span(hidden, 0.3, mean_span_len=3)
        assert corrupted.shape == hidden.shape

    def test_zero_corruption_unchanged(self):
        """Zero corruption probability should not change values."""
        hidden = torch.randn(2, 10, 64)
        corrupted = corrupt_hidden_states_span(hidden, 0.0, mean_span_len=3)
        assert torch.allclose(hidden, corrupted)


class TestLatentRefinementSettings:
    """Tests for settings dataclasses."""

    def test_default_settings(self):
        """Default settings should have reasonable values."""
        settings = LatentRefinementSettings()
        assert settings.enabled is False
        assert settings.steps == 6
        assert settings.corruption_type == "gaussian"
        assert settings.schedule == "cosine"

    def test_training_settings_defaults(self):
        """Training settings should have reasonable defaults."""
        settings = LatentRefinementTrainingSettings()
        assert settings.enabled is False
        assert settings.loss_weight == 0.15
        assert settings.loss_type == "kl_div"
        assert settings.warmup_steps == 100


class TestBuildSettingsFromConfig:
    """Tests for building settings from config dict."""

    def test_build_inference_settings_from_config(self):
        """Should correctly parse inference config."""
        config = {
            "inference": {
                "latent_refinement": {
                    "enabled": True,
                    "steps": 4,
                    "corruption_type": "dropout",
                    "corruption_start": 0.5,
                    "corruption_end": 0.1,
                }
            }
        }
        settings = build_latent_refinement_settings_from_config(config, is_training=False)
        assert settings.enabled is True
        assert settings.steps == 4
        assert settings.corruption_type == "dropout"
        assert settings.corruption_start == 0.5
        assert settings.corruption_end == 0.1

    def test_build_training_settings_from_config(self):
        """Should correctly parse training config."""
        config = {
            "training": {
                "latent_refinement": {
                    "enabled": True,
                    "steps": 8,
                    "loss_weight": 0.2,
                    "loss_type": "mse",
                }
            }
        }
        settings = build_latent_refinement_settings_from_config(config, is_training=True)
        assert settings.enabled is True
        assert settings.steps == 8
        assert settings.loss_weight == 0.2
        assert settings.loss_type == "mse"

    def test_empty_config_returns_defaults(self):
        """Empty config should return defaults."""
        settings = build_latent_refinement_settings_from_config({}, is_training=False)
        assert settings.enabled is False
        assert settings.steps == 6


class TestIntegration:
    """Integration tests for the full refinement flow."""

    def test_schedule_decreases_over_steps(self):
        """Corruption should decrease as steps progress."""
        settings = LatentRefinementSettings(
            enabled=True,
            steps=8,
            corruption_start=0.4,
            corruption_end=0.05,
            schedule="cosine",
        )

        prev_corruption = float("inf")
        for step in range(1, settings.steps + 1):
            corruption = schedule_corruption(
                step,
                settings.steps,
                settings.corruption_start,
                settings.corruption_end,
                settings.schedule,
            )
            assert corruption < prev_corruption, f"Corruption should decrease at step {step}"
            prev_corruption = corruption

    def test_corruption_magnitude_scales_with_probability(self):
        """Higher corruption probability should cause larger changes."""
        hidden = torch.randn(2, 10, 64)

        low_corruption = corrupt_hidden_states(hidden.clone(), 0.1, "gaussian", seed=42)
        high_corruption = corrupt_hidden_states(hidden.clone(), 0.5, "gaussian", seed=42)

        low_diff = (hidden - low_corruption).abs().mean().item()
        high_diff = (hidden - high_corruption).abs().mean().item()

        assert high_diff > low_diff, "Higher corruption should cause larger changes"
