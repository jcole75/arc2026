#!/usr/bin/env python3
"""Short matched base/LoRA throughput and tool-call probe."""
from __future__ import annotations

import concurrent.futures
import json
import pathlib
import time
import urllib.request

URL = "http://127.0.0.1:8044/v1/chat/completions"
OUT = pathlib.Path("/lambda/nfs/east-3/arc2026-drm/runs/rlvr48_nvfp4_lora_probe_20260922")


def request(model: str, index: int, tool: bool = False) -> dict:
    prompt = (
        "Call write_solver with Python source defining transform(grid) that returns "
        "a copied grid."
        if tool
        else "Write concise Python utilities for ARC connected components, cropping, "
        "reflection, and rotation. Explain only necessary implementation decisions."
    )
    body = {
        "model": model,
        "messages": [{"role": "user", "content": f"Request {index}. {prompt}"}],
        "max_tokens": 1024 if tool else 512,
        "temperature": 0.6,
        "top_p": 0.95,
        "seed": 2026092201 + index,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    if tool:
        body["tools"] = [{
            "type": "function",
            "function": {
                "name": "write_solver",
                "description": "Save Python solver source",
                "parameters": {
                    "type": "object",
                    "properties": {"source": {"type": "string"}},
                    "required": ["source"],
                },
            },
        }]
    started = time.monotonic()
    try:
        req = urllib.request.Request(
            URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=240) as response:
            payload = json.load(response)
        return {"index": index, "seconds": time.monotonic() - started, "response": payload}
    except Exception as exc:
        return {"index": index, "seconds": time.monotonic() - started, "error": str(exc)}


def main() -> None:
    report = []
    for model in ("qwen38-nvfp4", "checkpoint_48"):
        for concurrency in (1, 8, 15):
            started = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                rows = list(pool.map(lambda i: request(model, i), range(concurrency)))
            wall = time.monotonic() - started
            tokens = sum(
                row.get("response", {}).get("usage", {}).get("completion_tokens", 0)
                for row in rows
            )
            report.append({
                "model": model,
                "concurrency": concurrency,
                "wall_seconds": wall,
                "completion_tokens": tokens,
                "aggregate_tokens_per_second": tokens / wall,
                "errors": sum("error" in row for row in rows),
                "requests": rows,
            })
            OUT.joinpath("THROUGHPUT.json").write_text(json.dumps(report, indent=2))
            print(model, concurrency, round(tokens / wall, 2), flush=True)
        tools = [request(model, 101, True), request(model, 102, True)]
        OUT.joinpath(f"TOOLS_{model}.json").write_text(json.dumps(tools, indent=2))
    OUT.joinpath("COMPLETE.json").write_text(json.dumps({"completed_unix": time.time()}, indent=2))


if __name__ == "__main__":
    main()
