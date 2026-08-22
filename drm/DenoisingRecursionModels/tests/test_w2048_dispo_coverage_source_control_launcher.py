from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts/run_gh200_w2048_dispo_coverage_source_control.sh"


def test_coverage_source_control_uses_reduced_cohort_and_waits() -> None:
    text = LAUNCHER.read_text()
    assert "DISPO_SEED_FUSION_COMPUTE_CONTROL_TERMINAL" in text
    assert "arc15_hard20_arc2_holdout30_aug0_seed20260810" in text
    assert "arc15_hard20_arc2_holdout30_aug8_seed20260810" in text
    assert 'assert len(q)==70' in text
    assert 'Counter(r["task_group"] for r in q)' in text
    assert "hard100" not in text
    assert "full120" not in text
    assert "--steps 100000" not in text


def test_coverage_source_control_changes_only_the_source() -> None:
    text = LAUNCHER.read_text()
    assert 'EMA_SOURCE="$RUN/recreated_ema/step_400"' in text
    assert "EMA_SOURCE_SHA=b1bdd125" in text
    assert "RAW_REPRO_SHA=2864968f" in text
    assert "--online-steps 400" in text
    assert "global_batch_size=64 optimizer=adam_atan2 lr=6e-5" in text
    assert 'echo "$RAW_REPRO_SHA  $RUN/recreated_ema/step_400_raw_reproduction"' in text
    assert "RL_SEED=820231" in text
    assert "--steps 100" in text
    assert "--fixed-state-step-coef 0.125" in text
    assert "--fixed-state-branches 2" in text
    assert "--fixed-state-late-power 4" in text
    assert "--reinforce-action-score exact_augmented" in text
    assert "--reinforce-token-normalization boundary_mean" in text
    assert "--prompt-batch-size 8 --group-size 4 --augmentation-views 2" in text
    assert "--learning-rate 1e-6 --sft-coef 0.25" in text


def test_coverage_source_control_has_paired_audits_and_cleanup() -> None:
    text = LAUNCHER.read_text()
    assert text.count("compare_arc_candidate_ranks.py") >= 3
    assert '"ema_source_vs_ema_dispo:$EMA_DIAG:$NEW_DIAG"' in text
    assert '"raw_dispo_vs_ema_dispo:$RAW_RL_DIAG:$NEW_DIAG"' in text
    assert '"$RUN/${name}_paired_rank.json"' in text
    assert '"hypothesis":"higher source AIRV-8 oracle coverage can be promoted by DiSPO"' in text
    assert "checkpoint_cleanup.json" in text
    assert "audit_rl_training_activity.py" in text
    assert "audit_ttt_eval_lineage.py" in text


def test_coverage_source_control_embedded_python_compiles() -> None:
    text = LAUNCHER.read_text()
    blocks = re.findall(r"<<'(?P<tag>PY_[A-Z_]+)'\n(?P<body>.*?)\n(?P=tag)", text, re.S)
    assert len(blocks) == 3
    for tag, body in blocks:
        compile(body, tag, "exec")
