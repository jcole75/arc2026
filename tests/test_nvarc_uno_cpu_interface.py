from __future__ import annotations

import copy
from pathlib import Path
import sys

import torch


# The repository pytest config adds only ``src`` to pythonpath.  This focused
# test imports the intentionally root-level experimental prototype directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.experimental.nvarc_uno_cpu_interface import (
    attach_noise_only_lora,
    build_proposal_layout,
    denoising_cross_entropy,
    forward_layout,
    make_tiny_qwen3,
)


def _example_inputs() -> tuple[torch.Tensor, torch.Tensor, int]:
    # Positions 0:2 are committed context. Position 2 is the causal seed;
    # positions 3: are proposal/noise positions. The clean stream includes a
    # final lookahead target for the denoising loss.
    clean = torch.tensor([[1, 2, 3, 4, 5, 6, 7]], dtype=torch.long)
    draft = torch.tensor([[3, 9, 10, 11]], dtype=torch.long)
    return clean, draft, 2


def test_clean_logits_match_standalone_ar_and_ignore_draft_rows() -> None:
    clean, draft, context = _example_inputs()
    paired_model = make_tiny_qwen3(seed=11)
    standalone_model = copy.deepcopy(paired_model)
    layout = build_proposal_layout(clean, draft, context_length=context)

    paired_logits = forward_layout(paired_model, layout)
    standalone_logits = standalone_model(
        input_ids=clean,
        position_ids=torch.arange(clean.size(1)).unsqueeze(0),
        use_cache=False,
    ).logits
    torch.testing.assert_close(
        paired_logits[:, layout.clean_slice], standalone_logits, rtol=2e-5, atol=2e-6
    )

    perturbed_layout = build_proposal_layout(
        clean,
        draft_ids=torch.tensor([[3, 15, 14, 13]], dtype=torch.long),
        context_length=context,
    )
    perturbed_logits = forward_layout(paired_model, perturbed_layout)
    torch.testing.assert_close(
        paired_logits[:, layout.clean_slice],
        perturbed_logits[:, perturbed_layout.clean_slice],
        rtol=2e-5,
        atol=2e-6,
    )


def test_draft_rows_cannot_read_future_clean_target() -> None:
    clean, draft, context = _example_inputs()
    model = make_tiny_qwen3(seed=13)
    layout = build_proposal_layout(clean, draft, context_length=context)
    baseline = forward_layout(model, layout)

    # Position 5 is a future clean target relative to draft row 1, whose
    # absolute position is 3. The explicit mask must make this perturbation
    # invisible to draft rows 0 and 1.
    changed_clean = clean.clone()
    changed_clean[:, 5] = 15
    changed_layout = build_proposal_layout(changed_clean, draft, context_length=context)
    changed = forward_layout(model, changed_layout)
    draft_prefix = slice(layout.clean_length, layout.clean_length + 2)
    torch.testing.assert_close(
        baseline[:, draft_prefix], changed[:, changed_layout.clean_length : changed_layout.clean_length + 2],
        rtol=2e-5,
        atol=2e-6,
    )
    # The later draft row may differ because it is allowed to use its own
    # causal prefix, but it still cannot access clean target rows.
    assert torch.allclose(
        baseline[:, layout.draft_slice], changed[:, changed_layout.draft_slice],
        rtol=2e-5,
        atol=2e-6,
    )


def test_denoising_loss_is_finite_and_lora_gradients_are_noise_only() -> None:
    clean, draft, context = _example_inputs()
    model = make_tiny_qwen3(seed=17)
    lora = attach_noise_only_lora(model, rank=2)
    layout = build_proposal_layout(clean, draft, context_length=context)
    logits = forward_layout(model, layout, lora=lora)
    draft_logits = logits[:, layout.draft_slice]
    loss = denoising_cross_entropy(draft_logits, clean, context_length=context)
    assert torch.isfinite(loss)
    loss.backward()
    assert lora.lora_A.grad is not None
    assert lora.lora_B.grad is not None
    assert torch.isfinite(lora.lora_A.grad).all()
    assert torch.isfinite(lora.lora_B.grad).all()
    assert lora.lora_A.grad.abs().sum() > 0
    assert lora.lora_B.grad.abs().sum() > 0

    # A clean-only loss cannot reach the gated adapter: clean rows have no LoRA
    # delta and their causal mask excludes every draft row.
    model.zero_grad(set_to_none=True)
    clean_logits = forward_layout(model, layout, lora=lora)
    clean_only_loss = clean_logits[:, layout.clean_slice].sum()
    clean_only_loss.backward()
    assert lora.lora_A.grad is None or torch.equal(
        lora.lora_A.grad, torch.zeros_like(lora.lora_A.grad)
    )
    assert lora.lora_B.grad is None or torch.equal(
        lora.lora_B.grad, torch.zeros_like(lora.lora_B.grad)
    )
