from scripts.compare_specdecode_easy4_quality import compare


def _score(points: float, wall: float, errors: int = 0) -> dict:
    return {
        "official_top2_points": points,
        "strict_top2_points": points,
        "error_queries": errors,
        "protocol_clean_tasks": 4,
        "orchestrator_wall_seconds": wall,
    }


def _audit(clean: bool = True) -> dict:
    return {
        "tool_trace_audit": {"successful_forbidden_count": 0 if clean else 1},
        "workspace_audit": {"issue_count": 0},
        "runtime_tool_audit": {"clean": clean},
    }


def test_promotes_matched_quality_with_real_wall_speedup() -> None:
    result = compare(
        _score(4.0, 2400),
        _score(4.0, 2000),
        _audit(),
        _audit(),
        {"selected": {"candidate_id": "dflash2_k4"}},
    )
    assert result["promoted"] is True
    assert result["wall_speedup"] == 1.2


def test_rejects_score_regression_even_when_faster() -> None:
    result = compare(
        _score(4.0, 2400),
        _score(3.0, 1800),
        _audit(),
        _audit(),
        {"selected": {"candidate_id": "mtp1"}},
    )
    assert result["promoted"] is False
    assert result["gates"]["no_official_regression"] is False
