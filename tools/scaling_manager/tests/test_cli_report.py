from __future__ import annotations

from pathlib import Path
import shutil

import pytest

from tools.scaling_manager import cli


@pytest.fixture()
def fixture_run(tmp_path: Path) -> tuple[Path, Path]:
    fixtures_root = Path(__file__).resolve().parents[1] / "fixtures" / "sample_run"
    target_run = tmp_path / "sample_run"
    shutil.copytree(fixtures_root, target_run)
    plan_path = tmp_path / "plan.md"
    plan_path.write_text("# Scaling Plan\n\n## 11. Placeholder\n\n## 12. Current Status\n")
    return target_run, plan_path


def test_report_generates_markdown_and_plan_entry(tmp_path: Path, fixture_run: tuple[Path, Path]) -> None:
    run_dir, plan_path = fixture_run
    reports_dir = tmp_path / "reports"
    cli.main(
        [
            "report",
            "sample_run",
            "--path",
            str(run_dir),
            "--output-dir",
            str(reports_dir),
            "--output-label",
            "sample_run_summary",
            "--update-plan",
            "--plan-path",
            str(plan_path),
            "--note",
            "unit test",
        ]
    )

    report_path = reports_dir / "sample_run_summary.md"
    assert report_path.exists(), "Report file should be created"
    report_text = report_path.read_text()
    assert "Scaling Run sample_run_summary" in report_text
    assert "**Run Summary**" in report_text
    assert "**Pretraining**" in report_text
    assert "**Inference & AIR-V**" in report_text

    plan_text = plan_path.read_text()
    assert "## 12. Current Status" in plan_text
    assert "unit test" in plan_text
    assert "sample_run_summary" in plan_text
