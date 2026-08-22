from __future__ import annotations

import ast
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "run_local_w1280_nvarc_ttt_inference_ablation.sh"


def test_ablation_is_serialized_behind_reviewed_upstream_and_external() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "/media/jcole75/8T" in text
    assert "UPSTREAM_RUN/COMPLETE" in text
    assert "REVIEW_READY" in text
    assert "findmnt -n -o TARGET" in text
    assert "while nvidia-smi --query-compute-apps=pid" in text
    assert "flock -n 9" in text
    assert "touch \"$RUN_ROOT/COMPLETE\"" in text


def test_ablation_resets_each_new_arm_and_isolates_nvarc_factors() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert text.count("train_arm ") == 3
    assert "train_arm legacy_warm200_h3 materialized_epochs 200 3" in text
    assert "train_arm atomic_warm200_h3 online_complete_puzzles 200 3" in text
    assert "train_arm atomic_warm200_h4 online_complete_puzzles 200 4" in text
    assert '--checkpoint "$SOURCE_CHECKPOINT"' in text
    assert 'budget_args=(--online-steps "$TTT_STEPS")' in text
    assert 'budget_args=(--adapt-epochs "$TTT_STEPS" --max-steps "$TTT_STEPS")' in text
    assert '"lr_warmup_steps=$warmup"' in text
    assert '"arch.H_cycles=$train_h"' in text
    assert "legacy_flat_h3" in text and "reused_control_checkpoint" in text


def test_every_adapted_checkpoint_gets_matched_h3_and_h4_airv() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "for eval_h in 3 4" in text
    for arm, train_h in (
        ("legacy_flat_h3", 3),
        ("legacy_warm200_h3", 3),
        ("atomic_warm200_h3", 3),
        ("atomic_warm200_h4", 4),
    ):
        assert f'evaluate_arm {arm} {train_h} "$eval_h"' in text
    assert '"data_paths=[$AIRV_DATA]"' in text
    assert '"data_paths_test=[$AIRV_DATA]"' in text
    assert '"eval_seed=$SEED"' in text
    assert '"arch.H_cycles=$eval_h"' in text


def test_ablation_provenance_and_label_usage_are_explicit() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    for value in (
        "SOURCE_SHA256",
        "CONTROL_SHA256",
        "CHALLENGE_SHA256",
        "runtime_sha256",
        "selection_is_label_informed",
        "diagnostic_only_until_confirmed_on_a_separate_label_free_protocol",
        "online_train_steps",
        "support_complete_puzzles",
    ):
        assert value in text
    assert "score_submission" in text
    assert "controlled_comparisons" in text


def test_launcher_shell_and_embedded_python_are_valid() -> None:
    subprocess.run(["bash", "-n", str(LAUNCHER)], check=True)
    text = LAUNCHER.read_text(encoding="utf-8")
    blocks = re.findall(r"<<'PY_[A-Z_]+'\n(.*?)\nPY_[A-Z_]+", text, re.DOTALL)
    assert len(blocks) >= 6
    for block in blocks:
        ast.parse(block)
