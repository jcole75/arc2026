from __future__ import annotations

import ast
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "run_gh200_w2048_pipo_support_trajectory_audit.sh"


def test_launcher_has_valid_shell_and_embedded_python() -> None:
    subprocess.run(["bash", "-n", str(LAUNCHER)], check=True)
    text = LAUNCHER.read_text(encoding="utf-8")
    blocks = re.findall(r"<<'PY_[A-Z_]+'\n(.*?)\nPY_[A-Z_]+", text, re.DOTALL)
    assert len(blocks) == 3
    for block in blocks:
        ast.parse(block)


def test_launcher_is_zero_update_and_label_safe() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "evaluate_checkpoint.py" in text
    assert "finetune_checkpoint.py" not in text
    assert "train_drm_rl.py" not in text
    assert 'manifest["contains_query_labels"] is False' in text
    assert 'manifest["held_pair_excluded_from_context"] is True' in text
    assert 'manifest["additional_ttt_permitted"] is False' in text
    assert '"optimizer_updates": 0' in text


def test_launcher_pins_complete_corrected_checkpoint_trajectory() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "9c871f6d410ec623ffb8d8ffafa573e0d3e82258d40aae2635409b25b00c68d9" in text
    for step in (25, 50, 75, 100, 125):
        assert f"[{step}]=" in text
        assert f'ARM_ROOT/step_$step' in text
        assert f'("step{step}",{step},{step})' in text
    assert 'int(run["checkpoint_interval"]) == 25' in text
    assert 'int(run["steps"]) == 125' in text


def test_launcher_screens_inference_capacity_before_formal_arms() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "for batch in 128 192 256" in text
    assert "compute_matched_views\":768" in text
    assert "cuda_peak_reserved_gib" in text
    assert "evaluators=[]" in text
    assert text.index("for batch in 128 192 256") < text.index("evaluate_arm source")
    assert "selection_uses_labels\":False" in text


def test_launcher_requires_full_758_pseudoquery_artifacts_and_summary() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert 'manifest["source_task_count"] == 220' in text
    assert 'manifest["pseudo_task_count"] == 758' in text
    assert "candidate_diagnostics.json" in text
    assert "analyze_pipo_support_trajectory.py" in text
    assert "PIPO_SUPPORT_TRAJECTORY_AUDIT_COMPLETE" in text
