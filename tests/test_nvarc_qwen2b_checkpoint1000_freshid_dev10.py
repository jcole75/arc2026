from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from verify_nvarc_qwen2b_checkpoint1000_freshid_dev10 import ARMS  # noqa: E402


def test_gate_has_all_required_checkpoint_ablation_arms() -> None:
    assert ARMS == (
        "original_step17800_no_id",
        "checkpoint1000_continued_no_id",
        "checkpoint1000_factorized_model_no_id",
        "checkpoint1000_factorized_model_fresh_projected_ids",
    )


def test_runner_uses_full_support_dev10_and_airv128_without_holdout30() -> None:
    runner = (ROOT / "scripts/run_gh200b_nvarc_qwen2b_checkpoint1000_freshid_dev10.sh").read_text()
    assert "TASKS=task_3,task_4,task_5,task_7,task_8,task_15,task_20,task_24,task_29,task_30" in runner
    assert "--task-group-size 10 --views 128 --train-views 4" in runner
    assert "STEPS=256" in runner and "PROMPT_STEPS=128" in runner
    assert "--conditioning-checkpoint" in runner
    assert "DEPENDENCY=${REPO}/nvarc_qwen_groupwise_task_id_lora_ttt.py" in runner
    assert "_gh200_compat.py" in runner
    assert "env -u SOLUTIONS -u ARC_SOLUTIONS -u ARC_SOLUTION_PATH" in runner
    assert "holdout30_challenges" not in runner
