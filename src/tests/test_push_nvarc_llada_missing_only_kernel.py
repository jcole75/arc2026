from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path


PATH = Path(__file__).parents[2] / "scripts/push_nvarc_llada_missing_only_kernel.py"
SPEC = importlib.util.spec_from_file_location("push_nvarc_llada", PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_push_command_is_private_offline_l4_and_has_exact_assets() -> None:
    args = argparse.Namespace(
        kernel_id=MODULE.KERNEL_ID,
        title=MODULE.TITLE,
        min_remaining_gpu_hours=1.0,
        timeout=43200,
    )
    command = MODULE.push_command(args)
    assert "--offline" in command
    assert command[command.index("--machine-shape") + 1] == "NvidiaL4"
    assert command[command.index("--accelerator") + 1] == "NvidiaL4"
    assert MODULE.NVARC_MODEL in command
    assert MODULE.LLADA_DATASET in command
    assert MODULE.LLADA_DATASET.endswith("seed20260901-step8")
    assert "step8-candidate2" in MODULE.KERNEL_ID
    assert MODULE.NVARC_UTILITY_KERNEL in command
    assert "--public" not in command


def test_generator_command_carries_fixed_second_policy_fail_closed() -> None:
    args = argparse.Namespace(
        checkpoint=16,
        llada_reserve_seconds=2400,
        inference_batch_size=2,
        merge_policy="fixed-second",
    )
    command = MODULE.generator_command(args)
    assert command[command.index("--checkpoint") + 1] == "16"
    assert command[command.index("--llada-reserve-seconds") + 1] == "2400"
    assert command[command.index("--inference-batch-size") + 1] == "2"
    assert command[command.index("--merge-policy") + 1] == "fixed-second"
    assert command[command.index("--output") + 1] == str(MODULE.NOTEBOOK)


def test_generator_command_carries_fixed_second_llada2_policy() -> None:
    args = argparse.Namespace(
        checkpoint=16,
        llada_reserve_seconds=2400,
        inference_batch_size=2,
        merge_policy="fixed-second-llada2",
    )
    command = MODULE.generator_command(args)
    assert command[command.index("--merge-policy") + 1] == "fixed-second-llada2"
