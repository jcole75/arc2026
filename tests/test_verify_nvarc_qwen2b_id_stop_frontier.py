from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from verify_nvarc_qwen2b_id_stop_frontier import expected_arms  # noqa: E402


def test_expected_id_stop_frontier_is_complete_and_unambiguous() -> None:
    arms = expected_arms()

    assert len(arms) == 13
    assert arms["no_id_s64"] == ("factorized", 1e-4, 0)
    assert arms["shared_plr1e4_ps64"] == ("shared", 1e-4, 64)
    assert arms["factorized_plr1e3_ps4"] == ("factorized", 1e-3, 4)
    assert all(name == "no_id_s64" or prompt_steps > 0 for name, (_, _, prompt_steps) in arms.items())
