#!/usr/bin/env python3
"""Label-free streaming admission check for the uncapped OpenCode policy.

The synthetic request deliberately reserves 32,000 output tokens after a long
prompt, exercising the admission boundary that previously caused HTTP 400s.
Thinking is disabled only for this canary, not for research generation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from urllib.parse import urlsplit
import urllib.request


def payload(model_id: str) -> dict:
    return {
        "model": model_id,
        "messages": [
            {
                "role": "user",
                "content": "This is a transport check. Ignore the filler below.\n"
                + " x" * 40_000
                + "\nReply with only READY.",
            }
        ],
        "max_tokens": 32_000,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }


def check_admission(base_url: str, model_id: str, output: Path) -> dict:  # noqa: PLR0912
    parsed = urlsplit(base_url)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or parsed.path not in {"", "/"}
    ):
        raise ValueError("admission probe requires an explicit loopback base URL")
    output.mkdir(parents=True, exist_ok=False)
    body = payload(model_id)
    (output / "request.json").write_text(json.dumps(body) + "\n")
    started = time.time()
    tick = time.monotonic()
    first_event = None
    usage = None
    content = []
    finishes = []
    models = set()
    done = False
    event_count = 0
    request = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        # Slow compilation is not an automatic benchmark/server teardown trigger.
        # Transport failures still raise and leave request/partial stream evidence.
        with urllib.request.urlopen(request, timeout=None) as response, (output / "stream.sse").open("wb") as trace:
            for line in response:
                trace.write(line)
                trace.flush()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if first_event is None:
                    first_event = time.monotonic() - tick
                if data == b"[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if event.get("error"):
                    raise ValueError(f"model returned stream error: {event['error']}")
                event_count += 1
                if event.get("model"):
                    models.add(event["model"])
                if event.get("usage"):
                    usage = event["usage"]
                for choice in event.get("choices", []):
                    text = (choice.get("delta") or {}).get("content")
                    if text:
                        content.append(text)
                    if choice.get("finish_reason"):
                        finishes.append(choice["finish_reason"])
        if not done or models != {model_id} or not "".join(content).strip() or finishes != ["stop"]:
            raise ValueError("probe did not deliver a natural streamed answer from the requested model")
        prompt_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
        output_tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
        if type(prompt_tokens) is not int or prompt_tokens + body["max_tokens"] <= 65_536:
            raise ValueError("missing token accounting or probe did not cross the former 65536 admission boundary")
        if type(output_tokens) is not int or output_tokens <= 0:
            raise ValueError("missing generated-token accounting")
        receipt = {
            "schema": "rlm-model-admission-smoke-v1",
            "status": "passed",
            "base_url": base_url,
            "model_id": model_id,
            "started_unix": started,
            "finished_unix": time.time(),
            "elapsed_seconds": time.monotonic() - tick,
            "first_stream_event_seconds": first_event,
            "stream_events": event_count,
            "usage": usage,
            "requested_output_allowance": body["max_tokens"],
            "admission_tokens": prompt_tokens + body["max_tokens"],
            "content": "".join(content),
            "synthetic_only": True,
            "thinking_disabled_for_canary_only": True,
            "official_score_claimed": False,
        }
        (output / "RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n")
        return receipt
    except Exception as exc:
        (output / "FAILED.json").write_text(
            json.dumps(
                {
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "started_unix": started,
                    "finished_unix": time.time(),
                    "synthetic_only": True,
                    "partial_stream_retained": (output / "stream.sse").is_file(),
                },
                indent=2,
            )
            + "\n"
        )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(check_admission(args.base_url, args.model_id, args.output)))


if __name__ == "__main__":
    main()
