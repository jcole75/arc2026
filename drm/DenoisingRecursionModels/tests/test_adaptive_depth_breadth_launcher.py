from __future__ import annotations

from pathlib import Path


SCRIPT = (
    Path(__file__).parents[1]
    / "scripts"
    / "run_gh200_w2048_adaptive_depth_breadth.sh"
)


def test_launcher_uses_true_equal_call_geometry() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    assert 'actions=("4:32:31" "8:16:15" "16:8:7" "32:4:3")' in source
    assert 'test "$((steps * views))" -eq 128' in source
    assert 'test "$((augmentations + 1))" -eq "$views"' in source
    assert 'arch.diffusion_num_inference_steps="$steps"' in source
    assert '"evaluators.0.pass_Ks=[1,2,4]"' in source


def test_launcher_freezes_support_only_choices_before_query_scoring() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    assert '"contains_query_labels_for_selection": False' in source
    assert "--selection-split support_reconstruction" in source
    assert "build_adaptive_support_scores.py" in source
    assert "select_adaptive_drm_compute.py" in source
    assert source.index(
        '"$PY" "$TOOL_DIR/build_adaptive_support_scores.py"'
    ) < source.rindex('"$PY" "$TOOL_DIR/select_adaptive_drm_compute.py"')
    assert "CONJOINT_50K_FULL_EVAL_COMPLETE" in source
    assert "ADAPTIVE_DEPTH_BREADTH_COMPLETE" in source
