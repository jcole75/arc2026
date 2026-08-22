from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_gh200_w1280_muon25k_seed_replication.sh"


def test_w1280_muon_replication_is_reduced_and_single_variable() -> None:
    text = SCRIPT.read_text()
    assert "arc15_hard20_arc2_holdout30_aug0_seed20260810" in text
    assert "arc15_hard20_arc2_holdout30_aug8_seed20260810" in text
    assert "len(q)==70" in text
    assert "full suite" in text.lower()
    assert "AIRV-8" in text
    assert 'TTT_SEED="${DRM_TTT_SEED:-1}"' in text
    assert 'seed="$TTT_SEED" +data_seed_offset="$TTT_SEED"' in text


def test_w1280_muon_replication_freezes_winning_recipe() -> None:
    text = SCRIPT.read_text()
    assert "global_batch_size=32 optimizer=muon lr=1e-4 muon_lr=0.0015" in text
    assert "lr_warmup_steps=50" in text
    assert "--online-steps \"$STEPS\"" in text
    assert "STEPS=830" in text
    assert "--ema-rate 0.9961200154774519" in text
    assert "fresh_online_augmentations" in text


def test_w1280_muon_replication_records_lineage_and_paired_ranks() -> None:
    text = SCRIPT.read_text()
    assert "audit_ttt_eval_lineage.py" in text
    assert "compare_arc_candidate_ranks.py" in text
    assert "original_vs_seed1_paired_rank.json" in text
    assert "source_sha256" in text
