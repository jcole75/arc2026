from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import verify_mdlarc_checkpoint_progression as verifier  # noqa: E402


def test_progression_schedule_includes_early_mid_and_final_checkpoints() -> None:
    assert verifier.EPOCHS == (50, 100, 200, 300, 400, 500, 600, 650)
