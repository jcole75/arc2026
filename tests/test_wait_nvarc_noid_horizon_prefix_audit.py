from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "wait_nvarc_noid_horizon_prefix_audit.sh"


def test_waiter_is_prediction_receipt_gated_and_solutions_free() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    assert source.count('prediction_audit.json"') == 2
    assert source.count('/COMPLETE"') == 2
    assert "/FAILED" in source
    assert "--solutions" not in source
    assert "audit_nvarc_noid_horizon_prefix.py" in source


def test_waiter_shell_syntax() -> None:
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)
