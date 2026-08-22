from __future__ import annotations

from scripts.audit_tmux_duplicate_launchers import audit_lines


def _row(session: str, repo: str, launcher: str) -> str:
    return (
        f"{session}\tcd /lambda/nfs/east-3/arc2026-drm/{repo} "
        f"&& bash scripts/{launcher}"
    )


def test_accepts_unique_checkout_launcher_pairs() -> None:
    result = audit_lines(
        [
            _row("first", "repo_a", "run_first.sh"),
            _row("second", "repo_a", "run_second.sh"),
            _row("third", "repo_b", "run_first.sh"),
            "monitor\tbash scripts/monitor_queue.sh",
        ]
    )
    assert result["status"] == "pass"
    assert result["parsed_launcher_sessions"] == 3
    assert result["duplicate_pair_count"] == 0


def test_reports_duplicate_independent_of_session_name() -> None:
    result = audit_lines(
        [
            _row("canonical", "repo_ta", "run_ta.sh"),
            _row("accidental_alias", "repo_ta", "run_ta.sh"),
        ]
    )
    assert result["status"] == "fail"
    assert result["duplicate_pair_count"] == 1
    assert result["duplicates"] == [
        {
            "repo": "repo_ta",
            "launcher": "run_ta.sh",
            "sessions": ["accidental_alias", "canonical"],
        }
    ]


def test_accepts_literal_backslash_t_from_tmux_format() -> None:
    result = audit_lines(
        [_row("first", "repo_a", "run_first.sh").replace("\t", "\\t")]
    )
    assert result["status"] == "pass"
    assert result["parsed_launcher_sessions"] == 1
