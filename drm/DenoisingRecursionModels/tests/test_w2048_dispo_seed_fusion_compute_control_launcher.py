from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts/run_gh200_w2048_dispo_seed_fusion_compute_control.sh"


def test_control_is_exact_forward_view_matched() -> None:
    text = LAUNCHER.read_text()
    assert "arc15_hard20_arc2_holdout30_aug17_seed20260810" in text
    assert 'evaluators.0.pass_Ks=[1,2,5,8,17]' in text
    assert 'set(vote_totals)=={18} and sum(vote_totals)==1260' in text
    assert '"views_per_query":18' in text
    assert '"total_forward_views":1260' in text
    assert '"identity plus 17 augmentations"' in text
    assert '"two policies, each identity plus 8 augmentations"' in text


def test_control_protects_original_without_copying_and_cleans_it() -> None:
    text = LAUNCHER.read_text()
    assert "ORIGINAL_SHA=e8400740" in text
    assert 'ln "$ORIGINAL" "$PROTECTED"' in text
    assert 'stat -c %d "$ORIGINAL"' in text
    assert 'echo "$ORIGINAL_SHA  $PROTECTED" | sha256sum -c -' in text
    assert 'rm -f "$PROTECTED"' in text
    assert text.index('ln "$ORIGINAL" "$PROTECTED"') < text.index(
        'while ! test -f "$WAIT_MARKER"'
    )


def test_control_waits_for_dose_and_uses_reduced_cohort() -> None:
    text = LAUNCHER.read_text()
    assert "DISPO_C0125_DOSE_REPLICATION_TERMINAL" in text
    assert "hard100" not in text
    assert "full120" not in text
    assert 'assert len(q)==70' in text
    assert 'Counter(r["task_group"] for r in q)' in text
    assert "single_airv17_vs_two_seed_fusion_paired_rank.json" in text
    assert "--paired-samples 100000" in text


def test_control_ranking_is_label_blind_and_serialized() -> None:
    text = LAUNCHER.read_text()
    assert "fuse_candidate_diagnostics.py" in text
    assert "sum vote counts" not in text  # implementation remains the authority
    assert '"ranking_uses_labels":False' in text
    assert "DISPO_SEED_FUSION_COMPUTE_CONTROL_TERMINAL" in text
