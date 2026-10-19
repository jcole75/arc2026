#!/usr/bin/env python3
"""Capture native OpenCode trajectories with exact token telemetry."""

import json
import os
import sys
import urllib.request
from pathlib import Path


SOURCE = Path(os.environ["ARC_RLVR_SOURCE"])
# Token IDs and rollout logprobs are an RL data contract, not part of the
# frozen solver harness.  Always bind the proxy implementation shipped beside
# this wrapper.  The winning harness bundle intentionally contains an older
# transparent proxy without ``prepare_usage_request``; importing it made the
# first smoke fail before any model request was sent.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import capture_openai_http_traffic as native

original = native.prepare_usage_request


def _tokenize_request(request):
    """Ask the serving model for its exact chat-template prompt length."""
    try:
        port = sys.argv[sys.argv.index("--upstream-port") + 1]
    except (ValueError, IndexError) as exc:
        raise ValueError("RL capture requires --upstream-port for context accounting") from exc
    payload = {key: request[key] for key in (
        "model", "messages", "tools", "tool_choice", "chat_template", "chat_template_kwargs",
        "add_generation_prompt", "continue_final_message", "add_special_tokens",
        "documents", "reasoning_effort", "parallel_tool_calls")
               if key in request}
    body = json.dumps(payload, ensure_ascii=False).encode()
    query = urllib.request.Request(
        f"http://127.0.0.1:{int(port)}/tokenize", data=body,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(query, timeout=10) as response:
        result = json.load(response)
    return int(result["count"]), int(result["max_model_len"])


def prepare(request_body, *, method, path, enabled):
    forwarded, info = original(request_body, method=method, path=path, enabled=enabled)
    if method == "POST" and path.split("?")[0] == "/v1/chat/completions":
        request = json.loads(forwarded)
        if request.get("n", 1) != 1:
            raise ValueError("each request must generate exactly one completion")
        # The trainer replays unmasked model logits. Grammar-constrained
        # decoding (e.g. ARC3 action JSON) needs the same masks in the trainer.
        if (request.get("response_format") or {}).get("type", "text") != "text" or any(
            request.get(key) for key in ("structured_outputs", "guided_json", "guided_regex", "logit_bias",
                                         "allowed_token_ids", "bad_words", "logits_processors")
        ):
            raise ValueError("RL replay does not support masked or biased decoding")
        if request.get("tool_choice", "auto") not in ("auto", "none"):
            raise ValueError("RL replay does not support constrained tool choice")
        if any(request.get(key) not in (None, 0) for key in (
            "thinking_token_budget", "reasoning_budget", "reasoning_budget_tokens", "min_tokens"
        )):
            raise ValueError("RL replay does not support forced-token reasoning or minimum-length budgets")
        request.update(
            logprobs=True,
            top_logprobs=0,
            return_token_ids=True,
            return_tokens_as_token_ids=True,
            temperature=1.0,
            top_p=1.0,
            top_k=-1,
            repetition_penalty=1.0,
            min_p=0.0,
            presence_penalty=0.0,
            frequency_penalty=0.0,
        )
        # OpenCode asks for a fixed 32k completion even after its accumulated
        # prompt grows. vLLM rejects prompt + max_tokens > max_model_len before
        # generating anything. The /tokenize endpoint uses the exact serving
        # tokenizer and chat template, including tool schemas.
        max_tokens_key = "max_tokens" if "max_tokens" in request else "max_completion_tokens"
        if max_tokens_key in request:
            prompt_tokens, max_model_len = _tokenize_request(request)
            remaining = max_model_len - prompt_tokens - 64
            if remaining <= 0:
                raise ValueError("RL prompt leaves no room for a model completion")
            requested = int(request[max_tokens_key])
            if requested > remaining:
                request[max_tokens_key] = remaining
                info["preserved_fields"] = [
                    key for key in info["preserved_fields"] if key != max_tokens_key
                ]
            info["context_budget"] = {
                "prompt_tokens": prompt_tokens,
                "max_model_len": max_model_len,
                "requested_output_tokens": requested,
                "forwarded_output_tokens": int(request[max_tokens_key]),
            }
        forwarded = json.dumps(request, ensure_ascii=False).encode()
        info["native_rlvr_telemetry"] = True
        info["sampling_contract"] = "temperature=1,top_p=1,top_k=-1,min_p=0,repetition_penalty=1,presence_penalty=0,frequency_penalty=0"
    return forwarded, info


native.prepare_usage_request = prepare
if __name__ == "__main__":
    # Execute the already-imported module.  Re-running the source with runpy
    # creates a second ``__main__`` module and silently restores its original
    # prepare_usage_request, which drops the exact-token telemetry above.
    native.main()
