import json
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "run_gh200_w2048_pmpo_rl.sh"


def _embedded_python(tag: str) -> str:
    match = re.search(
        rf"<<'?{tag}'?\n(.*?)\n{tag}",
        LAUNCHER.read_text(encoding="utf-8"),
        flags=re.DOTALL,
    )
    assert match is not None
    return match.group(1)


def test_pmpo_launcher_matches_paper_and_holder_workload() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "paper=https://arxiv.org/abs/2601.22521" in text
    assert "--pmpo-ess-clip-threshold 0.1 --pmpo-log-clip 0.4" in text
    assert "--pmpo-p-min 0.01 --pmpo-p-max 0.99" in text
    assert "--pmpo-bisection-steps 10" in text
    assert '--steps "$RL_STEPS" --policy-epochs "$POLICY_EPOCHS"' in text
    assert "--group-size 4 --augmentation-views 2" in text
    assert "--optimizer adamw --learning-rate 1e-6 --sft-coef 0.25" in text
    assert "--exact-reward-mode decoded" in text


def test_pmpo_launcher_screens_batch_and_uses_bounded_dev_suite() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "for candidate in 4 8 12" in text
    assert "rollout_rows_per_second" in text
    assert 'effective_prompts=int(last["train/effective_prompt_batch"])' in text
    assert '"rollout_rows":effective_prompts*4*2' in text
    assert "max_cuda_memory_reserved_gib" in text
    assert "arc15_hard20_arc2_holdout30_aug0_seed20260810" in text
    assert "arc15_hard20_arc2_holdout30_aug8_seed20260810" in text
    assert "arc15_hard20_arc2_holdout30_aug32_seed20260810" in text
    assert "run_gh200_w2048_dev50_online_loo_ttt_source.sh" in text
    assert "validate_online_ttt_source.py" in text
    assert "source_protocol=dynamic online complete-group leave-one-out TTT" in text
    assert "ttt/source/step_6250" not in text
    assert "--minimum-examples 100000" in text
    assert "train_holder_control geometric_p0 0" in text
    assert "train_holder_control static_p2 2" in text
    assert '$RUN_ROOT/controls/geometric_p0/step_$RL_STEPS' in text
    assert '$RUN_ROOT/controls/static_p2/step_$RL_STEPS' in text
    assert 'evaluate ttt_only "$SOURCE" 8 "$TTT_SOURCE_STEP"' in text
    assert 'evaluate ttt_only "$SOURCE" 32 "$TTT_SOURCE_STEP"' in text
    assert text.index('evaluate ttt_only "$SOURCE" 8 "$TTT_SOURCE_STEP"') < text.index(
        "for candidate in 4 8 12"
    )
    assert 'rows["ttt_only"]' in text
    assert "hard100" not in text
    assert "full120" not in text
    assert "aug128" not in text
    assert "HOLDER_GEOMETRIC_REPLICATION_TERMINAL" in text
    assert "drm_w2048_holderpo_geometric_p0_replication_20260811" in text
    assert "analyze_holder_seed_factorial.py" in text
    assert 'cmp "$GEOMETRIC_FACTORIAL" "$GEOMETRIC_REVALIDATED"' in text
    assert "POSTTRAIN_RECOVERY_CLEANUP_COMPLETE" in text
    assert "training_state_step_*.pt" in text
    assert "historical_predecessor_factorial_sha256" in text
    assert "PMPO_TERMINAL" in text
    assert "\nEOF\nEOF\n" not in text
    assert "--run-name pmpo_adaptive_smoke --steps 5 --policy-epochs 4" in text
    assert '0.02 < r["active_p_mean"] < 0.98' in text
    assert 'row["rl/pmpo_active_upper_bound_fraction"]' in text
    assert "PMPO_DEGENERATE_PREFLIGHT" in text
    assert 'x["source_checkpoint"]==sys.argv[2]' in text
    assert 'x["source_sha256"]==sys.argv[3]' in text
    assert 'x["data_path"]==sys.argv[4]' in text
    assert "TEMPORARY_CHECKPOINTS_CLEANED" in text
    assert "tests/test_train_drm_rl_views.py" in text
    assert "online_complete_group_padding" in text
    assert "ADAPTIVE_SMOKE_CHECKPOINT_CLEANED" in text
    assert 'rm -f "$BATCH_SCREEN/prompt$candidate/step_1"' in text
    assert 'rm -f "$ADAPTIVE_SMOKE/step_5"' in text
    assert "recovered validated boundary-degenerate PMPO terminal" in text
    assert 'x["status"]=="degenerate" and x["interior_steps"]==[]' in text


def test_pmpo_batch_selection_uses_real_not_nominal_prompt_rows(
    tmp_path: Path, monkeypatch,
) -> None:
    rows = {
        4: (2, 0.133192, 16.9),
        8: (8, 0.037466, 59.3),
        12: (11, 0.027779, 80.4),
    }
    for batch, (effective, steps_per_second, memory) in rows.items():
        probe = tmp_path / f"prompt{batch}"
        probe.mkdir()
        (probe / "step_1").write_text("checkpoint")
        (probe / "training_metrics.jsonl").write_text(json.dumps({
            "train/effective_prompt_batch": effective,
            "train/steps_per_second": steps_per_second,
            "train/max_cuda_memory_allocated_gib": memory - 1,
            "train/max_cuda_memory_reserved_gib": memory,
            "rl/pmpo_p_mean": 0.5,
            "rl/pmpo_achieved_ess_fraction": 0.8,
        }) + "\n")

    monkeypatch.setattr(
        sys,
        "argv",
        ["selector", str(tmp_path), "source.pt", "source-sha", "data"],
    )
    exec(compile(_embedded_python("PY_BATCH"), "PY_BATCH", "exec"), {})
    selection = json.loads((tmp_path / "selection.json").read_text())
    assert selection["winner"]["prompt_batch"] == 12
    assert selection["winner"]["effective_prompt_batch"] == 11
    assert selection["winner"]["rollout_rows"] == 88


def test_pmpo_airv32_gate_requires_rank_or_coverage_improvement() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert 't["combined_pass@2"]>g["combined_pass@2"]' in text
    assert 't["combined_pass@8"]>=g["combined_pass@8"]' in text
    assert 't["oracle_queries"]>s["oracle_queries"]' in text
    assert 't["combined_pass@2"]>=s["combined_pass@2"]' in text
    assert 't["combined_pass@2"]>=b["combined_pass@2"]' in text
    assert 't["oracle_queries"]>=b["oracle_queries"]' in text


def test_pmpo_rejects_stale_or_wrong_checkpoint_metrics() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert 'Path(payload["checkpoint"]) == checkpoint' in text
    assert 'payload["step"] == expected_step' in text
    assert 'assert len(queries) == 70' in text
    assert 'len({row["task_name"] for row in queries}) == 50' in text
    assert "refusing invalid existing PMPO metrics" in text


def test_pmpo_terminal_retains_model_and_cleans_disposable_state() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert 'test -s "$CHECKPOINT"' in text
    assert "training_state_step_*.pt' -delete" in text
    assert 'rm -rf "$RUN_ROOT/torchinductor_cache"' in text
    assert "POSTTRAIN_RECOVERY_CLEANUP_COMPLETE" in text
    assert text.index("POSTTRAIN_RECOVERY_CLEANUP_COMPLETE") < text.index(
        'touch "$RUN_ROOT/PMPO_TERMINAL"'
    )
