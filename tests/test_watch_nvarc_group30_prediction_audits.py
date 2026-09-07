from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "watch_nvarc_group30_prediction_audits.sh"


def test_watcher_is_solutions_free_and_completion_gated() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    assert "SOLUTIONS=" not in source
    assert "--solutions" not in source
    assert '[[ -f "${run_dir}/COMPLETE" ]]' in source
    assert "audit_nvarc_qwen_prediction_only.py" in source
    assert "summarize_nvarc_prediction_only_frontier.py" in source


def test_watcher_shell_syntax() -> None:
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)
