from __future__ import annotations

from scripts.push_qwen93k_drm_g3_giotto_cascade_kernel import (
    DATASETS,
    KERNEL_ID,
    SOURCE,
    command,
)


def test_private_offline_l4x4_push_contract():
    cmd = command(43_200)

    assert SOURCE in cmd
    assert KERNEL_ID in cmd
    assert cmd[cmd.index("--machine-shape") + 1] == "NvidiaL4"
    assert cmd[cmd.index("--accelerator") + 1] == "NvidiaL4"
    assert "--offline" in cmd
    assert "--no-default-datasets" in cmd
    assert "--no-default-models" in cmd
    assert "--public" not in cmd
    assert "--submit" not in cmd
    assert "sorokin/pip-install-unsloth-flash-patch" in cmd
    assert "jcole75/nvarc-qwen3-4b-step93000/Transformers/bfloat16/1" in cmd
    for dataset in DATASETS:
        assert dataset in cmd
