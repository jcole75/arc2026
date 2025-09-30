import os
from pathlib import Path
import sys


try:
    from src.modules.scaling_logging import PhaseContext, ScalingMetricsCollector, stage_scaling_logs
except ModuleNotFoundError:  # pragma: no cover - path fallback for direct invocation
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from src.modules.scaling_logging import PhaseContext, ScalingMetricsCollector, stage_scaling_logs

os.environ.setdefault("ARC_SKIP_SKYLOG_STAGE", "1")


def test_finalize_phase_handles_missing_time_values(tmp_path):
    collector = ScalingMetricsCollector(output_dir=tmp_path)
    context = PhaseContext(run_id="run-test", phase="pretrain")
    collector.start_phase(context)
    collector.finalize_phase({"time_start": None, "time_end": None})

    row = collector.last_phase_row()
    assert row is not None
    assert row["run_id"] == "run-test"
    # Values stored via csv module come back as strings; ensure they are numeric.
    assert float(row["time_start"]) >= 0
    assert float(row["time_end"]) >= float(row["time_start"])
    assert float(row["duration_s"]) >= 0


def test_stage_scaling_logs_targets_managed_jobs(tmp_path, monkeypatch):
    """Ensure staging exports to paths harvested by the scaling CLI."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("ARC_SKIP_SKYLOG_STAGE", "0")
    monkeypatch.setenv("SKYPILOT_JOB_ID", "260")
    monkeypatch.setenv("SKYPILOT_JOB_NAME", "arc-run")
    monkeypatch.setenv("SKYPILOT_TASK_ID", "sky-managed-xyz_0")

    source = tmp_path / "source"
    source.mkdir()
    (source / "scaling_metrics.csv").write_text("run_id,phase\nrun-test,pretrain\n")

    stage_scaling_logs(source, "run-xyz", force=True)

    managed_scaling = home / "sky_logs" / "managed_jobs" / "260-arc-run" / "scaling" / "scaling_metrics.csv"
    run_id_scaling = home / "sky_logs" / "managed_jobs" / "run-xyz_scaling" / "scaling_metrics.csv"

    assert managed_scaling.exists(), "Managed jobs directory should receive scaling export"
    assert run_id_scaling.exists(), "Run-id mirror in managed jobs should be created"
