from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import verify_nvarc_qwen2b_taskid_short_gate as verifier  # noqa: E402


def test_short_verifier_imports_independent_scoring_helper() -> None:
    score = verifier.independent_score(
        {"task_0": [{"attempt_1": [[1]], "attempt_2": [[0]]}]},
        {"task_0": [[[1]]]},
        ["task_0"],
    )
    assert score["task_hits"] == 1
