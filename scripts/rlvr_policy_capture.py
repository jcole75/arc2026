#!/usr/bin/env python3
"""Selected ARC policy with exact processed-logprob telemetry for fresh RL."""
from __future__ import annotations

import json
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

import capture_openai_http_traffic as native
from rlvr_eval_capture import prepare as prepare_policy
from rlvr_sampling import SELECTED, capture_sampling, training_sampling_profile


def _tokenize_request(request, *, port=None):
    """Use the completion renderer, whose chat parameters differ from /tokenize.

    Rendering with a one-token allowance performs no generation.  Preserve all
    prompt-affecting fields; only lower the validation-only output allowance.
    The accepted serving receipt below pins this server to a 65,536 window.
    """
    if port is None:
        port = int(sys.argv[sys.argv.index('--upstream-port') + 1])
    payload = dict(request)
    payload['max_tokens'] = 1
    if payload.get('max_completion_tokens') is not None:
        payload['max_completion_tokens'] = 1
    query = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions/render',
        data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(query, timeout=10) as response:
        result = json.load(response)
    tokens = result.get('token_ids')
    if (not isinstance(tokens, list) or not tokens
            or any(type(token) is not int or token < 0 for token in tokens)):
        raise ValueError('completion renderer omitted exact prompt token IDs')
    token_sha = hashlib.sha256(json.dumps(tokens, separators=(',', ':')).encode()).hexdigest()
    return len(tokens), 65536, token_sha


def validate_serving_receipt(path, *, sampling_profile='selected'):
    profile = training_sampling_profile(sampling_profile)
    receipt = json.loads(Path(path).read_text())
    command = receipt.get('command') or []
    image = 'sha256:785fd756b4ae1cacda7612cb859dbf227330e8ced9a6fdea42e9379128bebce0'
    if (receipt.get('image') != image or image not in command
            or receipt.get('logprobs_mode') != profile['logprobs_mode']
            or '--logprobs-mode' not in command
            or command[command.index('--logprobs-mode') + 1] != profile['logprobs_mode']
            or '--max-model-len' not in command
            or command[command.index('--max-model-len') + 1] != '65536'
            or receipt.get('sampling') != profile['parameters']
            or (receipt.get('adapter_effect') or {}).get('status') != 'PASS'):
        raise ValueError('fresh RL requires accepted vLLM 0.29 serving with the declared sampling/logprob profile')
    return receipt


def prepare(body, *, method, path, enabled):
    profile = training_sampling_profile(os.environ.get('ARC2_RLVR_TRAINING_SAMPLING', 'selected'))
    forwarded, receipt = prepare_policy(body, method=method, path=path, enabled=enabled,
                                       sampling=profile['parameters'])
    if method.upper() != 'POST' or path.split('?', 1)[0] != '/v1/chat/completions':
        return forwarded, receipt
    serving = validate_serving_receipt(os.environ['ARC2_RLVR_SERVING_RECEIPT'], sampling_profile=profile['name'])
    request = json.loads(forwarded)
    if request.get('model') != serving.get('policy_id'):
        raise ValueError('rollout request does not route to the accepted current adapter')
    if request.get('n', 1) != 1 or request.get('tool_choice', 'auto') not in ('auto', 'none'):
        raise ValueError('unsupported multiple completions or constrained tool choice')
    if ((request.get('response_format') or {}).get('type', 'text') != 'text'
            or any(request.get(key) for key in (
                'structured_outputs', 'guided_json', 'guided_regex', 'logit_bias',
                'allowed_token_ids', 'bad_words', 'logits_processors', 'thinking_token_budget',
                'reasoning_budget', 'reasoning_budget_tokens', 'min_tokens', 'use_beam_search'))):
        raise ValueError('unsupported masked or forced-token rollout decoding')
    request.update(logprobs=True, top_logprobs=0, return_token_ids=True,
                   return_tokens_as_token_ids=True)
    prompt_tokens, server_limit, prompt_token_sha = _tokenize_request(request)
    limit = min(server_limit, 65536)
    remaining = limit - prompt_tokens - 64
    if remaining <= 0:
        raise ValueError('rollout prompt leaves no full-gradient completion window')
    key = 'max_completion_tokens' if request.get('max_completion_tokens') is not None else 'max_tokens'
    requested = int(request.get(key, 32768))
    if requested <= 0:
        raise ValueError('positive completion allowance required')
    request[key] = min(requested, remaining, 32768)
    altered = {'logprobs', 'top_logprobs', 'return_token_ids', 'return_tokens_as_token_ids'}
    if request[key] != requested:
        altered.add(key)
    receipt['preserved_fields'] = [name for name in receipt.get('preserved_fields', []) if name not in altered]
    receipt.update(native_rlvr_telemetry=True, logprobs_mode=profile['logprobs_mode'],
        training_sampling_profile=profile['name'],
        serving_receipt=str(Path(os.environ['ARC2_RLVR_SERVING_RECEIPT']).resolve()),
        policy_adapter_sha256=serving['serving_adapter_identity']['original_adapter_sha256'],
        context_budget={'prompt_tokens': prompt_tokens, 'max_model_len': limit,
                        'requested_output_tokens': requested, 'forwarded_output_tokens': request[key],
                        'method': 'chat_completion_render_v1',
                        'prompt_token_ids_sha256': prompt_token_sha})
    receipt['sampling_contract'] = capture_sampling(request, receipt)
    return json.dumps(request, ensure_ascii=False, separators=(',', ':')).encode(), receipt


if __name__ == '__main__':
    native.prepare_usage_request = prepare
    native.main()
