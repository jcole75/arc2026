from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "run_gh200_w1280_selected_airv64.sh"


def test_w1280_airv64_launcher_is_reduced_and_inference_only() -> None:
    text = LAUNCHER.read_text()
    assert "arc15_hard20_arc2_holdout30_aug64_seed20260810" in text
    assert "--arc15-task-limit 20" in text
    assert "--arc2-group-name arc2_holdout30" in text
    assert "--num-aug 64" in text
    assert "--checkpoint \"$CHECKPOINT\"" in text
    assert "--online-steps" not in text
    assert "finetune_checkpoint.py" not in text
    assert "global_batch_size=128" in text
    assert "evaluators.0.pass_Ks=[1,2,5,10,32,64]" in text
    assert "W1280_SELECTED_AIRV64_COMPLETE" in text


def test_w1280_airv64_embedded_python_is_valid() -> None:
    blocks = re.findall(r"<<'?([A-Z][A-Z0-9_]*)'?\n(.*?)\n\1", LAUNCHER.read_text(), re.DOTALL)
    assert {tag for tag, _ in blocks} == {"PY_DATA", "PY_SUMMARY"}
    for tag, body in blocks:
        compile(body, f"{LAUNCHER}:{tag}", "exec")
