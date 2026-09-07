from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "scripts/analyze_nvarc_qwen2b_single_group_frontier.py").read_text()


def test_analysis_markdown_allows_a_frontier_without_group1_baseline() -> None:
    assert 'speedup_text = f"{speedup:.2f}x" if speedup is not None else "n/a"' in SOURCE
    assert "render_single_group(root)" in SOURCE
