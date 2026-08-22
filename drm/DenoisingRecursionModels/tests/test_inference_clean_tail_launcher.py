from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_launcher_is_matched_fail_closed_and_budgeted():
    text = (ROOT / "scripts/run_local_w1280_inference_clean_tail_screen.sh").read_text()
    assert "drm_w1280_perturb_focal_screen_20260813_v4" in text
    assert "drm_w1280_perturb_focal_promotions_20260813_v4" in text
    assert 'while ! test -f "$PILOT/COMPLETE" || ! test -f "$PROMOTIONS/COMPLETE"' in text
    assert "sha256sum -c \"$RUN/code.sha256\"" in text
    assert "sha256sum -c \"$PILOT/artifacts.sha256\"" in text
    assert "early_half) hold=6; anneal=2" in text
    assert "early_quarter) hold=2; anneal=2" in text
    assert 'eval_one "$family" "$arm" "$checkpoint" clean 8 20260803' in text
    assert "and x['inference']=='clean' and x['seed']==20260803" in text
    assert "eval_seed=\"$seed\"" in text
    assert "global_batch_size=\"$EVAL_BATCH\"" in text
    assert "AIRV" not in text or "airv8" in text
    assert "pass@2" in text and "pass@1" in text and "pass@8" in text
    assert "peak_allocated_gib" in text and "evaluation_seconds" in text
    assert "20260804" in text
    assert "gh200_eligible" in text
    assert "gh200_promotion" in text and "requires_review" in text
    assert "l4_compatible=bool(extra) and all(" in text
    assert "math.isfinite(row['peak_reserved_gib'])" in text
    assert "import json,math,sys" in text
    assert "row['peak_reserved_gib'] is None or" not in text
