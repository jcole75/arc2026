import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "run_selected_nvarc_qwen2b_private_prediction.sh"
GENERIC_RUNNER = ROOT / "scripts" / "run_nvarc_qwen2b_private_prediction.sh"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_selected_runner_rejects_unfrozen_generic_runner(tmp_path: Path) -> None:
    model = tmp_path / "model"
    model.mkdir()
    manifest = model / "SHA256_MANIFEST.json"
    manifest.write_text("[]\n")
    challenges = tmp_path / "challenges.json"
    challenges.write_text(
        json.dumps({"task": {"train": [], "test": [{"input": [[0]]}]}}) + "\n"
    )
    verification = tmp_path / "verification.json"
    verification.write_text(
        json.dumps(
            {
                "status": "verified",
                "private_selection": {
                    "selection_uses_private_labels": False,
                    "recipe": {
                        "model": str(model),
                        "model_manifest_sha256": digest(manifest),
                        "conditioning_mode": "no-id",
                        "conditioning_projection": None,
                        "conditioning_projection_sha256": None,
                        "train_batch_size": 16,
                        "decode_batch_size": 64,
                        "lora_learning_rate": 5e-5,
                        "prompt_learning_rate": 1e-4,
                        "prompt_steps": 64,
                    },
                    "implementation": {"runner_sha256": "0" * 64},
                },
            }
        )
        + "\n"
    )
    environment = dict(os.environ)
    environment["NVARC_PRIVATE_PYTHON"] = sys.executable
    completed = subprocess.run(
        [str(RUNNER), str(verification), str(challenges), str(tmp_path / "run")],
        text=True,
        capture_output=True,
        env=environment,
        check=False,
    )
    assert completed.returncode == 3
    assert "selected private runner hash mismatch" in completed.stderr


def test_selected_runner_passes_frozen_decode_and_ttt_recipe_from_flat_bundle(
    tmp_path: Path,
) -> None:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    selected_runner = bundle / RUNNER.name
    shutil.copy2(RUNNER, selected_runner)
    generic_runner = bundle / GENERIC_RUNNER.name
    generic_runner.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
mkdir -p "$3"
printf '%s\\n' \
  "$NVARC_PRIVATE_TRAIN_BATCH_SIZE" \
  "$NVARC_PRIVATE_DECODE_BATCH_SIZE" \
  "$NVARC_PRIVATE_LORA_LR" \
  "$NVARC_PRIVATE_PROMPT_LR" \
  "$NVARC_PRIVATE_PROMPT_STEPS" > "$3/selected_recipe.txt"
"""
    )
    generic_runner.chmod(0o755)
    model = tmp_path / "model"
    model.mkdir()
    manifest = model / "SHA256_MANIFEST.json"
    manifest.write_text("[]\n")
    challenges = tmp_path / "challenges.json"
    challenges.write_text(
        json.dumps({"task": {"train": [], "test": [{"input": [[0]]}]}}) + "\n"
    )
    verification = tmp_path / "verification.json"
    verification.write_text(
        json.dumps(
            {
                "status": "verified",
                "private_selection": {
                    "selection_uses_private_labels": False,
                    "recipe": {
                        "model": str(model),
                        "model_manifest_sha256": digest(manifest),
                        "conditioning_mode": "no-id",
                        "conditioning_projection": None,
                        "conditioning_projection_sha256": None,
                        "train_batch_size": 16,
                        "decode_batch_size": 64,
                        "lora_learning_rate": 5e-5,
                        "prompt_learning_rate": 1e-4,
                        "prompt_steps": 8,
                    },
                    "implementation": {"runner_sha256": digest(generic_runner)},
                },
            }
        )
        + "\n"
    )
    run_dir = tmp_path / "run"
    environment = dict(os.environ)
    environment["NVARC_PRIVATE_PYTHON"] = sys.executable
    completed = subprocess.run(
        [str(selected_runner), str(verification), str(challenges), str(run_dir)],
        text=True,
        capture_output=True,
        env=environment,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert (run_dir / "selected_recipe.txt").read_text().splitlines() == [
        "16",
        "64",
        "5e-05",
        "0.0001",
        "8",
    ]


def test_generic_runner_checks_model_artifacts_before_evaluation(tmp_path: Path) -> None:
    model = tmp_path / "model"
    model.mkdir()
    weights = model / "weights.bin"
    weights.write_bytes(b"changed model")
    (model / "SHA256_MANIFEST.json").write_text(
        json.dumps(
            [
                {
                    "path": "weights.bin",
                    "bytes": weights.stat().st_size,
                    "sha256": "0" * 64,
                }
            ]
        )
        + "\n"
    )
    challenges = tmp_path / "challenges.json"
    challenges.write_text(
        json.dumps({"task": {"train": [], "test": [{"input": [[0]]}]}}) + "\n"
    )
    environment = dict(os.environ)
    environment["NVARC_PRIVATE_PYTHON"] = sys.executable
    completed = subprocess.run(
        [
            str(GENERIC_RUNNER),
            str(challenges),
            str(model),
            str(tmp_path / "run"),
            "no-id",
        ],
        text=True,
        capture_output=True,
        env=environment,
        check=False,
    )
    assert completed.returncode != 0
    assert "private model artifact hash mismatch" in completed.stderr
    assert not (tmp_path / "run" / "prediction").exists()


def test_generic_runner_supports_flat_sibling_bundle_and_selected_decode_batch(
    tmp_path: Path,
) -> None:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    runner = bundle / GENERIC_RUNNER.name
    shutil.copy2(GENERIC_RUNNER, runner)
    evaluator = bundle / "nvarc_qwen_task_aug_embedding_lora_ttt.py"
    evaluator.write_text(
        """import json, sys
from pathlib import Path
args = sys.argv[1:]
run_dir = Path(args[args.index('--run-dir') + 1])
run_dir.mkdir(parents=True)
(run_dir / 'argv.json').write_text(json.dumps(args))
"""
    )
    (bundle / "verify_nvarc_qwen2b_private_prediction.py").write_text("# stub\n")
    (bundle / "verify_nvarc_qwen2b_taskid_long_continue.py").write_text("# stub\n")

    model = tmp_path / "model"
    model.mkdir()
    weights = model / "weights.bin"
    weights.write_bytes(b"model")
    (model / "SHA256_MANIFEST.json").write_text(
        json.dumps(
            [
                {
                    "path": weights.name,
                    "bytes": weights.stat().st_size,
                    "sha256": digest(weights),
                }
            ]
        )
        + "\n"
    )
    challenges = tmp_path / "challenges.json"
    challenges.write_text(
        json.dumps(
            {
                "private_task": {
                    "train": [{"input": [[1]], "output": [[2]]}],
                    "test": [{"input": [[3]]}],
                }
            }
        )
        + "\n"
    )
    run_dir = tmp_path / "run"
    environment = dict(os.environ)
    environment.update(
        {
            "NVARC_PRIVATE_PYTHON": sys.executable,
            "NVARC_PRIVATE_DECODE_BATCH_SIZE": "64",
        }
    )
    completed = subprocess.run(
        [str(runner), str(challenges), str(model), str(run_dir), "no-id"],
        text=True,
        capture_output=True,
        env=environment,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    receipt = json.loads((run_dir / "private_run_config.json").read_text())
    assert receipt["evaluator"] == str(evaluator)
    assert receipt["decode_batch_size"] == 64
    evaluator_args = json.loads((run_dir / "prediction" / "argv.json").read_text())
    assert evaluator_args[evaluator_args.index("--decode-batch-size") + 1] == "64"
