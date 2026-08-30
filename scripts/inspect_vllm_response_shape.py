#!/usr/bin/env python3
"""Inspect vLLM message schema without printing generated content."""

import json
import urllib.request


payload = {
    "model": "qwen38-27b-fp8",
    "messages": [
        {
            "role": "user",
            "content": "Briefly explain why transposition is its own inverse.",
        }
    ],
    "max_tokens": 128,
    "temperature": 0,
    "thinking_token_budget": 64,
    "chat_template_kwargs": {"enable_thinking": True},
}
request = urllib.request.Request(
    "http://127.0.0.1:8000/v1/chat/completions",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(request, timeout=120) as response:
    document = json.load(response)

message = document["choices"][0]["message"]
print(
    json.dumps(
        {
            "message_keys": sorted(message),
            "value_lengths": {
                key: len(value) if isinstance(value, (str, list, dict)) else None
                for key, value in message.items()
            },
            "value_types": {
                key: type(value).__name__ for key, value in message.items()
            },
            "finish_reason": document["choices"][0].get("finish_reason"),
            "usage": document.get("usage"),
        },
        sort_keys=True,
    )
)
