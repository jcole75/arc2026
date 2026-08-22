from pathlib import Path


LAUNCHER = Path("scripts/run_gh200_w2048_strict_identity_prettt_eval.sh")


def test_strict_identity_launcher_is_full_suite_and_unaugmented() -> None:
    text = LAUNCHER.read_text()
    assert "arc15_hard100_arc2_full120_aug0_seed20260808" in text
    assert 'assert manifest["num_aug"] == 0' in text
    assert '"samples_per_query": 1' in text
    assert '"evaluators.0.pass_Ks=[1]"' in text
    assert "+evaluators.0.save_view_diagnostics=true" in text
    assert 'views["record_count"] == 272' in text
    assert 'len({q["task_name"] for q in queries}) == 220' in text


def test_strict_identity_launcher_waits_for_conjoint_and_marks_completion() -> None:
    text = LAUNCHER.read_text()
    wait = text.index("CONJOINT_50K_FULL_EVAL_COMPLETE")
    source_eval = text.index("evaluate_one source")
    marker = text.index("STRICT_IDENTITY_PRETTT_EVAL_COMPLETE")
    assert wait < source_eval < marker
    assert "INFERENCE_BATCH_SCREEN_COMPLETE" in text
    assert "recommended_inference_batch" in text
    assert 'global_batch_size="$EVAL_BATCH"' in text
