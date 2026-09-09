#!/usr/bin/env python3
"""CPU validation for the tiny Uno teacher/proposal source fork."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import save_file

from scripts.experimental.prepare_nvarc_uno_tiny_gpu_gate_20260909 import (
    DEFAULT_FORK,
    PATCH_SCHEMA,
    prepare_source_fork,
)
from scripts.run_nvarc_uno_tiny_gpu_correctness_gate_20260909 import (
    _negative_control_accepts,
    _register_hf_teacher,
    _teacher_reference_accepts,
    validate_prepared,
)


class _TinyAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(3, 4, bias=False)


class _TinyLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = _TinyAttention()


class _TinyReferenceModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_TinyLayer()])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.layers[0].self_attn.q_proj(x)


class TinyGpuGatePreparationTests(unittest.TestCase):
    def test_gate_predicates_use_error_and_top1_together(self) -> None:
        # Within the logit tolerance with the same top-1 is accepted.
        self.assertTrue(_teacher_reference_accepts(0.04, 4, 4))
        # A wrong top-1 rejects an otherwise numerically close output.
        self.assertFalse(_teacher_reference_accepts(0.04, 1, 4))
        self.assertFalse(_teacher_reference_accepts(0.06, 4, 4))
        # An identical teacher is accepted by the positive criterion, but an
        # omitted teacher is rejected by the negative control only when it
        # fails that same criterion and has a measurable teacher delta.
        self.assertTrue(_teacher_reference_accepts(0.0, 4, 4))
        self.assertFalse(_negative_control_accepts(0.0, 4, 4, 0.04))
        self.assertTrue(_negative_control_accepts(0.04, 1, 4, 0.04))
        self.assertFalse(_negative_control_accepts(0.04, 4, 4, 0.04))

    def test_hf_teacher_reference_is_additive_and_nonmutating(self) -> None:
        with tempfile.TemporaryDirectory(
            prefix="uno-tiny-hf-teacher-test-",
            dir=str(DEFAULT_FORK.parent.parent),
        ) as temporary:
            adapter = Path(temporary)
            A = torch.tensor(
                [[0.2, -0.3, 0.4], [0.5, 0.6, -0.7]], dtype=torch.float32
            )
            B = torch.tensor(
                [[0.1, 0.2], [0.3, -0.4], [0.5, 0.6], [-0.7, 0.8]],
                dtype=torch.float32,
            )
            (adapter / "adapter_config.json").write_text(
                json.dumps(
                    {
                        "lora_alpha": 4,
                        "peft_type": "LORA",
                        "r": 2,
                        "target_modules": ["q_proj"],
                        "use_rslora": False,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            save_file(
                {
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": A,
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": B,
                },
                str(adapter / "adapter_model.safetensors"),
            )
            model = _TinyReferenceModel().eval()
            base_weight = model.model.layers[0].self_attn.q_proj.weight.detach().clone()
            x = torch.tensor([[1.0, 2.0, -1.0], [0.5, -0.25, 2.0]])
            handles = _register_hf_teacher(model, adapter)
            try:
                output = model(x)
            finally:
                for handle in handles:
                    handle.remove()
            expected = F.linear(x, base_weight) + (
                F.linear(F.linear(x, A), B) * 2.0
            )
            torch.testing.assert_close(output, expected)
            torch.testing.assert_close(
                model.model.layers[0].self_attn.q_proj.weight,
                base_weight,
            )

    def test_fresh_fork_manifest_and_load_order(self) -> None:
        with tempfile.TemporaryDirectory(
            prefix="uno-tiny-gpu-gate-test-",
            dir=str(DEFAULT_FORK.parent.parent),
        ) as temporary:
            source_root = prepare_source_fork(
                output=Path(temporary) / "source",
            )
            validation = validate_prepared(source_root=source_root)
            self.assertEqual(validation["source_root"], str(source_root))
            self.assertTrue(all(validation["contracts"].values()))

            manifest_path = source_root.parent / "SOURCE_MANIFEST.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["schema"], PATCH_SCHEMA)
            self.assertTrue(manifest["gpu_gate_scope"]["tiny_random_qwen3_only"])
            self.assertFalse(manifest["gpu_gate_scope"]["full_4b_checkpoint_loaded"])
            self.assertFalse(manifest["gpu_gate_scope"]["arc_labels_or_queries"])
            self.assertEqual(
                manifest["output"],
                str(source_root),
            )
            self.assertEqual(
                set(manifest["changed_files"]),
                {
                    "nano_vllm_uno/layers/linear.py",
                    "nano_vllm_uno/utils/lora.py",
                    "nano_vllm_uno/config.py",
                    "nano_vllm_uno/engine/model_runner.py",
                },
            )

    def test_existing_fork_is_admission_controlled(self) -> None:
        with tempfile.TemporaryDirectory(
            prefix="uno-tiny-gpu-gate-admission-",
            dir=str(DEFAULT_FORK.parent.parent),
        ) as temporary:
            source_root = Path(temporary) / "source"
            prepare_source_fork(output=source_root)
            with self.assertRaises(FileExistsError):
                prepare_source_fork(output=source_root)


if __name__ == "__main__":
    unittest.main(verbosity=2)
