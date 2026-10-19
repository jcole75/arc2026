"""Sampling-distribution contracts for captured actions and differentiable replay."""
from __future__ import annotations

SELECTED = {'temperature': 1.0, 'top_p': 0.95, 'top_k': 20, 'min_p': 0.0,
            'repetition_penalty': 1.0, 'presence_penalty': 0.0, 'frequency_penalty': 0.0}
LEGACY = {**SELECTED, 'top_p': 1.0, 'top_k': -1}


def training_sampling_profile(name='selected'):
    """Explicit training ablations; evaluation defaults are never changed."""
    if name == 'selected':
        return {'name': name, 'parameters': dict(SELECTED),
                'logprobs_mode': 'processed_logprobs', 'serving_profile': 'selected_029'}
    if name == 'full_support':
        return {'name': name, 'parameters': dict(LEGACY),
                'logprobs_mode': 'raw_logprobs', 'serving_profile': 'full_support_029'}
    raise ValueError('unknown explicit training sampling profile')


def capture_sampling(request, receipt):
    """Never equate raw model logprobs with a filtered sampling distribution."""
    actual = {key: request.get(key) for key in SELECTED}
    if actual == SELECTED:
        expected = 'processed_logprobs'
        version = 'selected_topk20_topp095_v1'
    elif actual == LEGACY:
        expected = 'raw_logprobs'
        version = ('full_support_029_v1' if receipt.get('training_sampling_profile') == 'full_support'
                   else 'legacy_unfiltered_v1')
    else:
        raise ValueError('unsupported or incomplete rollout sampling contract')
    mode = receipt.get('logprobs_mode')
    if mode is None and actual == LEGACY and receipt.get('native_rlvr_telemetry') is True:
        mode = 'raw_logprobs'  # Existing unfiltered captures remain readable.
    if mode != expected:
        raise ValueError('captured logprob mode does not match the sampling distribution')
    if (request.get('logprobs') is not True or request.get('return_token_ids') is not True
            or request.get('return_tokens_as_token_ids') is not True):
        raise ValueError('exact rollout token/logprob telemetry is required')
    return {'version': version, 'parameters': actual, 'logprobs_mode': mode}


def sampled_logprobs(logits, targets, contract=None, *, reference=False):
    """Replay vLLM 0.29 temperature, top-k then top-p in FP32.

    The frozen base reference remains its full distribution. The optimized
    policy uses the actual sampling distribution. Unsupported target support
    fails instead of replacing negative infinity with an invented likelihood.
    """
    import torch

    values = logits.float()
    if values.ndim != 2 or targets.shape != values.shape[:1]:
        raise ValueError('logit/target dimensions differ')
    if not torch.isfinite(values).all():
        raise ValueError('nonfinite replay logits')
    if contract is not None:
        parameters = contract.get('parameters')
        expected_mode = ('processed_logprobs' if parameters == SELECTED else
                         'raw_logprobs' if parameters == LEGACY else None)
        if expected_mode is None or contract.get('logprobs_mode') != expected_mode:
            raise ValueError('unrecognized replay sampling contract')
    else:
        parameters = LEGACY
    if not reference and parameters == SELECTED:
        # vLLM's ascending cumulative-tail rule retains the crossing token,
        # and retains ties at the kth logit before applying top-p.
        ordered, indices = values.sort(dim=-1, descending=False)
        threshold = ordered[:, -min(parameters['top_k'], values.shape[1])].unsqueeze(-1)
        ordered = ordered.masked_fill(ordered < threshold, -torch.inf)
        tail = ordered.softmax(dim=-1).cumsum(dim=-1)
        removed = tail <= (1 - torch.tensor(parameters['top_p'], dtype=torch.float32,
                                           device=values.device))
        removed[:, -1] = False
        ordered = ordered.masked_fill(removed, -torch.inf)
        values = torch.empty_like(values).scatter(-1, indices, ordered)
    selected = values.gather(-1, targets[:, None]).squeeze(-1)
    if not torch.isfinite(selected).all():
        raise ValueError('captured action is outside the replay sampling support')
    return selected - values.logsumexp(dim=-1)
