#!/usr/bin/env python3
"""CPU tests for the copied real Uno dual-adapter linear classes."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "experimental"))
from prepare_uno_dual_adapter_cpu_20260909 import (  # noqa: E402
    COPY_FILES,
    DEFAULT_FORK,
    prepare_fork,
)

_TEST_STORAGE = tempfile.TemporaryDirectory(
    prefix="uno-dual-adapter-cpu-test-",
    dir=str(DEFAULT_FORK.parent),
)
_TEST_ROOT = Path(_TEST_STORAGE.name)
FORK_ROOT = prepare_fork(output=_TEST_ROOT / "source")
_ADAPTER_ROOT = _TEST_ROOT / "adapters"
_ADAPTER_ROOT.mkdir()
sys.path.insert(0, str(FORK_ROOT))

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from torch import nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from nano_vllm_uno.layers.linear import (  # noqa: E402
    QKVParallelLinear,
    ReplicatedLinear,
)
from nano_vllm_uno.utils.context import (  # noqa: E402
    ContextMode,
    reset_context,
    set_context,
)
from nano_vllm_uno.utils.lora import (  # noqa: E402
    adapter_scaling,
    load_lora_adapter,
)


_DIST_FILE: str | None = None


def setUpModule() -> None:
    global _DIST_FILE
    if not dist.is_available():
        raise RuntimeError("torch.distributed is required for the real Uno linear class")
    if dist.is_initialized():
        return
    fd, path = tempfile.mkstemp(prefix="uno-dual-adapter-dist-")
    os.close(fd)
    os.unlink(path)
    _DIST_FILE = path
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{path}",
        rank=0,
        world_size=1,
    )


def tearDownModule() -> None:
    reset_context()
    if dist.is_initialized():
        dist.destroy_process_group()
    if _DIST_FILE:
        try:
            os.unlink(_DIST_FILE)
        except FileNotFoundError:
            pass


def _adapter_dir(
    *,
    rank: int,
    alpha: float,
    use_rslora: bool | None,
    A: torch.Tensor,
    B: torch.Tensor,
    pattern: dict[str, int] | None = None,
) -> Path:
    directory = Path(
        tempfile.mkdtemp(prefix="uno-dual-adapter-", dir=str(_ADAPTER_ROOT))
    )
    config: dict[str, object] = {
        "base_model_name_or_path": "cpu-test-only",
        "bias": "none",
        "lora_alpha": alpha,
        "peft_type": "LORA",
        "r": rank,
        "target_modules": ["q_proj"],
    }
    if use_rslora is not None:
        config["use_rslora"] = use_rslora
    if pattern is not None:
        config["rank_pattern"] = pattern
    (directory / "adapter_config.json").write_text(
        json.dumps(config, indent=2) + "\n",
        encoding="utf-8",
    )
    torch.save(
        {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": A,
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": B,
        },
        directory / "adapter_model.bin",
    )
    return directory


class _TinyAttention:
    def __init__(self, qkv_proj: QKVParallelLinear):
        self.qkv_proj = qkv_proj


class _TinyLayer:
    def __init__(self):
        self.self_attn = _TinyAttention(
            QKVParallelLinear(
                hidden_size=3,
                head_size=1,
                total_num_heads=2,
                total_num_kv_heads=1,
            )
        )


class _TinyModel:
    def __init__(self):
        self.model = type("ModelContainer", (), {})()
        self.model.layers = [_TinyLayer()]


class DualAdapterLinearTests(unittest.TestCase):
    def test_teacher_is_unconditional_and_proposal_is_masked(self) -> None:
        torch.manual_seed(20260909)
        layer = ReplicatedLinear(3, 4)
        with torch.no_grad():
            layer.weight.copy_(
                torch.tensor(
                    [
                        [0.10, 0.20, 0.30],
                        [0.40, 0.50, 0.60],
                        [0.70, 0.80, 0.90],
                        [1.00, 1.10, 1.20],
                    ]
                )
            )
        teacher_A = torch.tensor([[0.2, -0.3, 0.4], [0.5, 0.6, -0.7]])
        teacher_B = torch.tensor(
            [[0.1, 0.2], [0.3, -0.4], [0.5, 0.6], [-0.7, 0.8]]
        )
        proposal_A = torch.tensor([[0.9, -0.2, 0.1]])
        proposal_B = torch.tensor([[0.2], [-0.3], [0.4], [0.5]])
        layer.add_teacher_lora_slice(teacher_A, teacher_B, scaling=1.5)
        layer.add_lora_slice(proposal_A, proposal_B, scaling=0.75)

        x = torch.tensor(
            [[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0], [0.25, -0.5, 1.5]]
        )
        base = F.linear(x, layer.weight)
        teacher_delta = F.linear(x, teacher_A) @ teacher_B.t() * 1.5
        proposal_delta = F.linear(x, proposal_A) @ proposal_B.t() * 0.75

        set_context(ContextMode.PREFILL, lora_enabled=False)
        prefill_output = layer(x)
        torch.testing.assert_close(prefill_output, base + teacher_delta)

        mask = torch.tensor([0.0, 1.0, 0.0])
        set_context(
            ContextMode.BLOCK_DECODE,
            lora_enabled=True,
            lora_mask=mask,
        )
        mixed_output = layer(x)
        expected = base + teacher_delta + mask[:, None] * proposal_delta
        torch.testing.assert_close(mixed_output, expected)

    def test_fixed_shape_teacher_refresh_preserves_buffer_addresses(self) -> None:
        layer = ReplicatedLinear(3, 2)
        teacher_A = torch.tensor([[1.0, 2.0, 3.0]])
        teacher_B = torch.tensor([[0.5], [-0.25]])
        layer.add_teacher_lora_slice(teacher_A, teacher_B, scaling=1.0)
        slot = layer.teacher_lora_slices[0]
        A_ptr, B_ptr = slot.lora_A.data_ptr(), slot.lora_B.data_ptr()

        x = torch.tensor([[1.0, -1.0, 2.0]])
        set_context(ContextMode.PREFILL, lora_enabled=False)
        before = layer(x)

        refreshed_A = torch.tensor([[-2.0, 0.5, 1.0]])
        refreshed_B = torch.tensor([[0.25], [0.75]])
        layer.refresh_teacher_lora_slice(
            0,
            refreshed_A,
            refreshed_B,
            scaling=1.0,
        )
        self.assertEqual(slot.lora_A.data_ptr(), A_ptr)
        self.assertEqual(slot.lora_B.data_ptr(), B_ptr)
        after = layer(x)
        expected = F.linear(x, layer.weight) + (
            F.linear(x, refreshed_A) @ refreshed_B.t()
        )
        torch.testing.assert_close(after, expected)
        self.assertFalse(torch.equal(before, after))

        A_before_bad_refresh = slot.lora_A.detach().clone()
        B_before_bad_refresh = slot.lora_B.detach().clone()
        with self.assertRaises(ValueError):
            layer.refresh_teacher_lora_slice(
                0,
                torch.zeros_like(refreshed_A),
                torch.zeros_like(refreshed_B),
                scaling=2.0,
            )
        torch.testing.assert_close(slot.lora_A, A_before_bad_refresh)
        torch.testing.assert_close(slot.lora_B, B_before_bad_refresh)

        with self.assertRaises(ValueError):
            layer.refresh_teacher_lora_slice(
                0,
                torch.zeros(2, 3),
                refreshed_B,
            )

    def test_reference_scaling_and_pattern_rejection(self) -> None:
        self.assertEqual(
            adapter_scaling(
                {"r": 64, "lora_alpha": 64, "use_rslora": True}
            )["scaling"],
            8.0,
        )
        self.assertEqual(
            adapter_scaling(
                {"r": 8, "lora_alpha": 16}
            )["scaling"],
            2.0,
        )
        with self.assertRaises(ValueError):
            adapter_scaling(
                {
                    "r": 8,
                    "lora_alpha": 16,
                    "rank_pattern": {"model.layers.0": 4},
                }
            )
        with self.assertRaises(ValueError):
            adapter_scaling(
                {
                    "r": 8,
                    "lora_alpha": 16,
                    "alpha_pattern": {"model.layers.0": 12},
                }
            )
        for bad_alpha in (float("nan"), float("inf"), -float("inf")):
            with self.assertRaises(ValueError):
                adapter_scaling({"r": 8, "lora_alpha": bad_alpha})
        with self.assertRaises(ValueError):
            adapter_scaling(
                {"r": 8, "lora_alpha": 16, "use_rslora": "true"}
            )

    def test_real_loader_routes_teacher_and_proposal_roles(self) -> None:
        A_teacher = torch.ones(2, 3)
        B_teacher = torch.ones(2, 2)
        teacher_dir = _adapter_dir(
            rank=2,
            alpha=4.0,
            use_rslora=True,
            A=A_teacher,
            B=B_teacher,
        )
        teacher_model = _TinyModel()
        teacher_report = load_lora_adapter(
            teacher_model,
            str(teacher_dir),
            role="teacher",
        )
        teacher_layer = teacher_model.model.layers[0].self_attn.qkv_proj
        expected_teacher_scale = 4.0 / math.sqrt(2.0)
        self.assertEqual(teacher_report["role"], "teacher")
        self.assertAlmostEqual(teacher_report["scaling"], expected_teacher_scale)
        self.assertEqual(len(teacher_layer.teacher_lora_slices), 1)
        self.assertEqual(len(teacher_layer.lora_slices), 0)
        self.assertEqual(
            teacher_layer.teacher_lora_slices[0].scaling,
            expected_teacher_scale,
        )

        A_proposal = torch.ones(1, 3)
        B_proposal = torch.ones(2, 1)
        proposal_dir = _adapter_dir(
            rank=1,
            alpha=3.0,
            use_rslora=None,
            A=A_proposal,
            B=B_proposal,
        )
        proposal_model = _TinyModel()
        proposal_report = load_lora_adapter(
            proposal_model,
            str(proposal_dir),
        )
        proposal_layer = proposal_model.model.layers[0].self_attn.qkv_proj
        self.assertEqual(proposal_report["role"], "proposal")
        self.assertEqual(proposal_report["scaling"], 3.0)
        self.assertEqual(len(proposal_layer.teacher_lora_slices), 0)
        self.assertEqual(len(proposal_layer.lora_slices), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
