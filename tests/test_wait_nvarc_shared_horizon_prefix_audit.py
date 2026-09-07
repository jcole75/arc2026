from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "wait_nvarc_shared_horizon_prefix_audit.sh"


def test_waiter_is_completion_and_prediction_audit_gated() -> None:
    source = SCRIPT.read_text()
    assert source.count('prediction_audit.json"') == 2
    assert source.count('/COMPLETE"') == 2
    assert "/FAILED" in source
    assert "--solutions" not in source
    assert "audit_nvarc_shared_horizon_prefix.py" in source


def test_shell_syntax() -> None:
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)
