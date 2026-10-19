"""Verify the checkpoint's nonzero edit prior against its original equations."""
import importlib.util
from pathlib import Path

import pytest
import torch

from drm_model import SupportEditLogitPrior


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_observed_edit_prior_forward_and_gradients_match_source(dtype, monkeypatch):
    path = Path(__file__).resolve().parents[2] / 'drm/DenoisingRecursionModels/models/dense_priors.py'
    monkeypatch.syspath_prepend(str(path.parents[1]))
    spec = importlib.util.spec_from_file_location('reference_dense_priors', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(25)
    actual = SupportEditLogitPrior(64)
    expected = module.SupportEditLogitPrior(hidden_size=64, vocab_size=13,
                                           mask_token_id=12, mode='observed_only_neutral')
    with torch.no_grad():
        actual.gate_weight.normal_(std=0.02)
        actual.gate_bias.fill_(0.15)
    expected.load_state_dict(actual.state_dict(), strict=True)
    query = torch.tensor([[2, 3, 4, 11, 0, 1, 12], [2, 3, 4, 11, 0, 1, 12]])
    support_inputs = torch.tensor([[[2, 3, 4, 0, 0, 0, 0], [2, 3, 0, 0, 0, 0, 0]],
                                   [[2, 3, 4, 0, 0, 0, 0], [2, 3, 0, 0, 0, 0, 0]]])
    support_labels = torch.tensor([[[3, 4, 2, 0, 0, 0, 0], [3, 4, 5, 0, 0, 0, 0]],
                                   [[3, 4, 2, 0, 0, 0, 0], [3, 4, 5, 0, 0, 0, 0]]])
    mask = torch.tensor([[True, True], [False, False]])
    hidden = torch.randn(2, 7, 64, dtype=dtype, requires_grad=True)
    native_hidden = hidden.detach().clone().requires_grad_(True)
    result = actual.logit_delta(hidden, query, support_inputs, support_labels, mask)
    reference, _ = expected.logit_delta(native_hidden, query, support_inputs, support_labels, mask)
    torch.testing.assert_close(result, reference, rtol=0, atol=0)
    result.float().square().sum().backward()
    reference.float().square().sum().backward()
    torch.testing.assert_close(hidden.grad, native_hidden.grad, rtol=0, atol=0)
    for name, parameter in actual.named_parameters():
        torch.testing.assert_close(parameter.grad, dict(expected.named_parameters())[name].grad, rtol=0, atol=0)
