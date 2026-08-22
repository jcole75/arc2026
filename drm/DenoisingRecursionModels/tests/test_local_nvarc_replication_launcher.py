from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "run_local_nvarc_replication.sh"


def test_launcher_exposes_and_records_independent_training_seed() -> None:
    source = LAUNCHER.read_text(encoding="utf-8")
    assert 'TRAINING_SEED="${DRM_TRAINING_SEED:-0}"' in source
    assert 'seed="$TRAINING_SEED"' in source
    assert '"training_seed": training_seed' in source
    assert '"dataset_seed": manifest["seed"]' in source
    assert '"evaluation_seed": int(os.environ.get(' in source
    assert '"evaluation_task_count": evaluation_tasks' in source
    assert '"evaluation_dataset": str(evaluation_root.resolve())' in source
