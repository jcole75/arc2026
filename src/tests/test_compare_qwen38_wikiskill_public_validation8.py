from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from compare_qwen38_wikiskill_public_validation8 import (  # noqa: E402
    ADDENDUM_SHA256,
    EXPECTED_TASKS,
    compare,
)


def _score(solved: tuple[str, ...], worker_seconds: float) -> dict:
    tasks = []
    for task_id in EXPECTED_TASKS:
        hit = int(task_id in solved)
        tasks.append(
            {
                "task_id": task_id,
                "queries": 1,
                "top1_hits": hit,
                "top1_points": float(hit),
                "top2_hits": hit,
                "top2_points": float(hit),
            }
        )
    points = float(len(solved))
    return {
        "task_count": 8,
        "query_count": 8,
        "protocol_clean_tasks": 8,
        "successful_forbidden_executions": 0,
        "official_top1_points": points,
        "official_top2_points": points,
        "strict_top1_points": points,
        "strict_top2_points": points,
        "fully_solved_tasks_top1": len(solved),
        "fully_solved_tasks_top2": len(solved),
        "query_top1": len(solved),
        "query_top2": len(solved),
        "error_queries": 0,
        "task_time_sum_seconds": worker_seconds,
        "task_time_median_seconds": worker_seconds / 8,
        "orchestrator_wall_seconds": worker_seconds / 4,
        "tasks": tasks,
    }


def _records(addendum: str | None, untouched: tuple[str, ...]) -> dict:
    metadata = {
        "structured_synthesis_prompt": True,
        "arc2_agent_skill_version": "arc2-executable-induction-v1",
        "arc2_agent_skill_sha256": "1882495ccff818371b0bf5af1b8e6d7243a47de4f7bc33f6675b2a27f1c2110b",
        "wikiskill_process_addendum_sha256": addendum,
        "single_code_only": True,
        "code_only_phase2_prompt": True,
        "prompt_only_test_inputs": True,
        "sandboxed": True,
        "sandbox_network_mode": "isolated",
        "concurrency": 4,
        "context_size": 65536,
        "output_limit": 32768,
        "max_unmodified_solver_steps": 6,
        "stop_on_training_pass": False,
        "task_panel": {"task_ids": EXPECTED_TASKS},
    }
    records = []
    for task_id in EXPECTED_TASKS:
        initial = "stub"
        final = initial if task_id in untouched else "def transform(grid): return grid"
        records.append(
            {
                "task_id": task_id,
                "solver_source_initial": initial,
                "solver_source_final": final,
                "training_ok_final": task_id not in untouched,
                "no_write_rescue_ran": task_id in untouched,
                "settings": {"wikiskill_process_addendum_sha256": addendum},
            }
        )
    return {"metadata": metadata, "records": records}


def test_additive_exact_and_fewer_stubs_promotes() -> None:
    control = (EXPECTED_TASKS[0],)
    treatment = (EXPECTED_TASKS[0], EXPECTED_TASKS[1])
    report = compare(
        _score(control, 100),
        _score(treatment, 110),
        _records(None, (EXPECTED_TASKS[3], EXPECTED_TASKS[4])),
        _records(ADDENDUM_SHA256, (EXPECTED_TASKS[3],)),
    )
    assert report["status"] == "promote_to_separate_holdout15"
    assert report["paired"]["fully_solved_additions"] == [EXPECTED_TASKS[1]]


def test_quality_loss_closes_branch_even_if_faster() -> None:
    control = (EXPECTED_TASKS[0], EXPECTED_TASKS[1])
    treatment = (EXPECTED_TASKS[0],)
    report = compare(
        _score(control, 100),
        _score(treatment, 50),
        _records(None, (EXPECTED_TASKS[3], EXPECTED_TASKS[4])),
        _records(ADDENDUM_SHA256, (EXPECTED_TASKS[3],)),
    )
    assert report["status"] == "close_branch"
    assert report["paired"]["fully_solved_losses"] == [EXPECTED_TASKS[1]]
