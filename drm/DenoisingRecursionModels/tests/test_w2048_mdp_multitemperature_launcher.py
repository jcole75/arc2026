from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "run_gh200_w2048_mdp_multitemperature_frontier.sh"


def test_launcher_is_support_only_and_serialized() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "ODD_ROLLOUT_FRONTIER_COMPLETE" in text
    assert "MDP_MULTITEMPERATURE_FRONTIER_COMPLETE" in text
    assert "query_labels_loaded=false" in text
    assert "model_updates=0" in text
    assert "train_drm_rl.py" not in text
    assert "--prompt-group-quotas arc15_hard100=47,arc2_full120=47" in text
    assert 'assert x["checkpoint"] == expected_checkpoint' in text
    assert 'assert x["checkpoint_sha256"] == sys.argv[3]' in text
    assert 'assert row["prompt_fingerprint"] == x["prompt_fingerprint"]' in text
    assert "math.isfinite(value)" in text


def test_launcher_compares_homogeneous_and_heterogeneous_groups() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "--arm baseline:0.9:0.5" in text
    assert "--schedule-arm paper_mdp:0.1,0.4,0.7,1.0:0.5" in text
    assert "--schedule-arm centered:0.3,0.6,0.9,1.2:0.5" in text
    assert "--schedule-arm high_tail:0.6,0.9,1.2,1.5:0.5" in text
    assert "--group-size 8" in text
    assert "maximum-exact-regression 0.02" in text
    assert "maximum-cell-regression 0.005" in text


def test_parameter_noise_waits_for_temperature_frontier() -> None:
    downstream = (
        ROOT / "scripts" / "run_gh200_w2048_parameter_noise_frontier.sh"
    ).read_text(encoding="utf-8")
    assert "MDP_MULTITEMPERATURE_FRONTIER_COMPLETE" in downstream
    assert "HOLDERPO_COMPLETE" not in downstream
