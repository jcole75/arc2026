from pathlib import Path

from scripts.compare_qwen38_shared_vs_replicas import compare


def _score(points: float, wall: float) -> dict:
    return {
        "task_count": 15,
        "query_count": 25,
        "official_top2_points": points,
        "strict_top2_points": points,
        "fully_solved_tasks_top2": int(points),
        "orchestrator_wall_seconds": wall,
    }


def _metrics(path: Path, predicted: int, accepted: int = 75, drafted: int = 100) -> Path:
    path.write_text(
        "\n".join(
            [
                "llamacpp:prompt_tokens_total 100",
                "llamacpp:prompt_tokens_cached_total 200",
                f"llamacpp:tokens_predicted_total {predicted}",
                "llamacpp:tokens_predicted_seconds_total 10",
                f"llamacpp:spec_decode_num_draft_tokens_total {drafted}",
                f"llamacpp:spec_decode_num_accepted_tokens_total {accepted}",
            ]
        )
        + "\n"
    )
    return path


def test_aggregates_replica_counters_and_uses_wall_rate(tmp_path: Path) -> None:
    shared = _metrics(tmp_path / "shared.txt", 1000)
    replicas = [_metrics(tmp_path / f"r{i}.txt", 500) for i in range(4)]
    report = compare(_score(3.0, 100.0), [shared], _score(2.0, 100.0), replicas)
    assert report["shared_c4"]["predicted_tokens_per_wall_second"] == 10.0
    assert report["four_replicas_c4"]["predicted_tokens_per_wall_second"] == 20.0
    assert report["replica_over_shared_predicted_token_rate"] == 2.0
    assert report["four_replicas_c4"]["speculative_acceptance"] == 0.75
