import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/prepare_architects_lladamix_qlora_confirm20.py"
SPEC = importlib.util.spec_from_file_location("prepare_architects_lladamix_qlora_confirm20", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def fixture(tmp_path: Path):
    archive = tmp_path / "archive"
    run = archive / "run"
    identities = {}
    run_manifest = []
    for step in (0, 16):
        checkpoint = run / f"checkpoint-{step:06d}"
        checkpoint.mkdir(parents=True)
        (checkpoint / "adapter_model.safetensors").write_bytes(f"model-{step}".encode())
        (checkpoint / "adapter_config.json").write_text("{}\n")
        write_json(checkpoint / "checkpoint_receipt.json", {"step": step})
        identity = MODULE.adapter_identity(checkpoint)
        identities[str(step)] = {
            key: identity[key]
            for key in (
                "adapter_model_sha256",
                "adapter_config_sha256",
                "checkpoint_receipt_sha256",
            )
        }
        for filename, key in (
            ("adapter_model.safetensors", "adapter_model_sha256"),
            ("adapter_config.json", "adapter_config_sha256"),
            ("checkpoint_receipt.json", "checkpoint_receipt_sha256"),
        ):
            run_manifest.append(f"{identity[key]}  checkpoint-{step:06d}/{filename}")
    (archive / "RUN_SHA256SUMS").write_text("\n".join(run_manifest) + "\n")

    task_ids = [f"task_{value}" for value in range(61, 81)]
    source_plan = {
        "confirmation": {"task_ids": task_ids},
        "training": {
            "evaluation_checkpoints": [0, 16, 50],
            "learning_rate": 2e-5,
            "embedding_learning_rate": 2e-6,
            "betas": [0.9, 0.95],
            "weight_decay": 0.01,
            "cosine_cycles": 0.5,
        },
        "evaluation": {
            "seed": 42,
            "recursions": 4,
            "infer_augs": 8,
            "batch_size": 1,
            "num_guesses": 2,
            "shape_source": "symbolic_from_train_pairs_else_input",
        },
        "model": {"path": "/model"},
        "runtime": {
            "llada_runner_sha256": "1" * 64,
            "package_versions": {
                "python": "3.12.3",
                "torch": "2.8.0",
                "transformers": "4.57.0",
                "peft": "0.20.0",
                "bitsandbytes": "0.48.1",
                "safetensors": "0.6.2",
                "accelerate": "1.10.1",
            },
        },
    }
    write_json(archive / "plan.json", source_plan)
    audit = {
        "status": "AUDITED",
        "label_safe": True,
        "hash_clean": True,
        "finite_training_metrics": True,
        "strict_development_gain": True,
        "decision": "ADVANCE_ONE_CHECKPOINT_TO_ARC15_CONFIRM20",
        "selected_checkpoint": 16,
        "adapters": identities,
    }
    write_json(archive / "AUDIT.json", audit)
    (archive / "AUDIT_COMPLETE").write_text(digest(archive / "AUDIT.json") + "\n")
    (archive / "SHA256SUMS").write_text(
        "\n".join(
            f"{digest(archive / relative)}  {relative}" for relative in ("AUDIT.json", "plan.json", "RUN_SHA256SUMS")
        )
        + "\n"
    )

    challenges = tmp_path / "challenges.json"
    write_json(challenges, {task_id: {} for task_id in task_ids})
    panel = tmp_path / "panel.json"
    write_json(
        panel,
        {
            "status": "frozen_panel_preflight_only",
            "natural_task_ids": task_ids,
            "longest_context_first_task_ids": list(reversed(task_ids)),
            "prompt_accounting": {
                "challenge_sha256": digest(challenges),
                "llada_runner_sha256": "1" * 64,
            },
        },
    )
    runner = tmp_path / "runner.py"
    runner.write_text("print('runner')\n")
    return archive, panel, challenges, runner


def test_builds_only_step0_and_selected_confirmation_plans(tmp_path: Path) -> None:
    archive, panel, challenges, runner = fixture(tmp_path)

    plans, receipt = MODULE.build_plans(
        archive=archive,
        panel_preflight=panel,
        challenges=challenges,
        runner=runner,
    )

    assert set(plans) == {"step0", "selected"}
    assert plans["step0"]["initial_adapter"]["source_step"] == 0
    assert plans["selected"]["initial_adapter"]["source_step"] == 16
    assert plans["selected"]["ttt"]["steps"] == 0
    assert plans["selected"]["panel"]["task_ids"][0] == "task_80"
    assert receipt["selected_checkpoint"] == 16
    assert receipt["confirmation_labels_opened"] is False


def test_rejects_adapter_manifest_drift(tmp_path: Path) -> None:
    archive, panel, challenges, runner = fixture(tmp_path)
    checkpoint = archive / "run/checkpoint-000016/adapter_model.safetensors"
    checkpoint.write_bytes(b"drift")

    with pytest.raises(ValueError, match="adapter drift"):
        MODULE.build_plans(
            archive=archive,
            panel_preflight=panel,
            challenges=challenges,
            runner=runner,
        )
