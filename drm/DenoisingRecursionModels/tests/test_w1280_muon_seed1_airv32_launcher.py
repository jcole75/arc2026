from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_gh200_w1280_muon_seed1_airv32.sh"


def test_seed1_airv32_is_bounded_reduced_dev50() -> None:
    text = SCRIPT.read_text()
    assert "arc15_hard20_arc2_holdout30_aug32_seed20260810" in text
    assert 'd["num_aug"]==32' in text
    assert 'd["task_groups"]["arc15_hard20"]["tasks"]==20' in text
    assert 'd["task_groups"]["arc2_holdout30"]["tasks"]==30' in text
    assert "online-steps" not in text and "finetune_checkpoint.py" not in text


def test_seed1_airv32_uses_label_blind_top2_ensemble() -> None:
    text = SCRIPT.read_text()
    assert "materialize_arc_topk_ensemble.py" in text
    assert "--source-top-k 2 --output-k 2" in text
    assert "seed0=" in text and "seed1=" in text
    assert "label-blind equal-source vote" in text
