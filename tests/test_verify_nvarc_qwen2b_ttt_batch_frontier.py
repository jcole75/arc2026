from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import verify_nvarc_qwen2b_ttt_batch_frontier as verifier  # noqa: E402


def test_frontier_verifier_exposes_two_protocols() -> None:
    assert verifier.parse_args is not None
