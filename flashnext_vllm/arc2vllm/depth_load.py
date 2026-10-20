"""Depth-controlled decode load: N streams, each holding a ~DEPTH-token prompt and generating GEN tokens.

Prompts are public ARC-AGI-2 *training* tasks rendered as text until the target depth; every stream gets a
different task order (no shared prefixes). Uses /v1/completions with ignore_eos, so this measures serving speed
only, never accuracy.
"""
from __future__ import annotations

import json
import random
import threading
import time
import urllib.request
from pathlib import Path


def render_task(tid: str, task: dict) -> str:
    parts = [f"Task {tid}"]
    for i, p in enumerate(task["train"]):
        parts.append(f"Example {i} input: {json.dumps(p['input'])}\nExample {i} output: {json.dumps(p['output'])}")
    for i, p in enumerate(task["test"]):
        parts.append(f"Test {i} input: {json.dumps(p['input'])}")
    return "\n".join(parts)


def build_prompts(training_json: Path, tokenizer_dir: Path, n: int, depth: int, seed: int = 0) -> list[str]:
    tasks = json.loads(training_json.read_text())
    ids = sorted(tasks)
    rendered = {t: render_task(t, tasks[t]) for t in ids}
    try:
        from transformers import AutoTokenizer  # from the job's venv

        tok = AutoTokenizer.from_pretrained(str(tokenizer_dir))
        lengths = {t: len(tok.encode(rendered[t], add_special_tokens=False)) for t in ids}
    except Exception:  # noqa: BLE001 - JSON grids run ~1 token per character ("0, " = 3 tokens)
        lengths = {t: len(rendered[t]) for t in ids}
    prompts = []
    for s in range(n):
        order = ids[:]
        random.Random(seed * 1000 + s).shuffle(order)
        chosen, total = [], 0
        for t in order:
            if total >= depth:
                break
            chosen.append(rendered[t])
            total += lengths[t] + 2
        prompts.append("Study these grid puzzles.\n\n" + "\n\n".join(chosen) + "\n\nNow describe the rules you found:\n")
    return prompts


def _shutdown(resp) -> None:
    """Unblock a reader stuck on a response that has sent nothing yet (a request still queued in vLLM): closing
    the socket makes the server see the disconnect and abort the request."""
    try:
        import socket
        resp.fp.raw._sock.shutdown(socket.SHUT_RDWR)
    except Exception:  # noqa: BLE001
        pass
    try:
        resp.close()
    except Exception:  # noqa: BLE001
        pass


def run_level(base_url: str, model: str, prompts: list[str], streams: int, seconds: float, gen_tokens: int,
              log_path: Path, once: bool = False) -> dict:
    """streams concurrent request loops until `seconds` pass. once=True: each stream sends a single request (one
    resident lane per stream, no second prefill wave) and the level ends when they finish or time runs out."""
    stop_at = time.time() + seconds
    lock = threading.Lock()
    stats = {"requests": 0, "completion_tokens": 0, "errors": 0}
    open_responses = set()

    def worker(i: int):
        k = 0
        while time.time() < stop_at and not (once and k):
            body = {"model": model, "prompt": prompts[(i + k * streams) % len(prompts)], "max_tokens": gen_tokens,
                    "ignore_eos": True, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "stream": True,
                    "stream_options": {"include_usage": True}}
            k += 1
            t = time.time()
            rec = {"stream": i, "start": round(t, 2)}
            try:
                req = urllib.request.Request(base_url + "/v1/completions", data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
                r = urllib.request.urlopen(req, timeout=1500)  # deep prefills can queue for minutes
                with lock:
                    open_responses.add(r)
                try:
                    for raw in r:  # SSE lines; leaving early closes the stream, which aborts the request
                        line = raw.decode(errors="replace").strip()
                        if line.startswith("data: {"):
                            chunk = json.loads(line[6:])
                            if chunk.get("usage"):
                                rec.update(prompt_tokens=chunk["usage"].get("prompt_tokens"),
                                           completion_tokens=chunk["usage"].get("completion_tokens"))
                        if time.time() >= stop_at:
                            rec["cut_at_level_end"] = True
                            break
                finally:
                    with lock:
                        open_responses.discard(r)
                    r.close()
                with lock:
                    stats["requests"] += 1
                    stats["completion_tokens"] += rec.get("completion_tokens") or 0
            except Exception as exc:  # noqa: BLE001
                rec["error"] = repr(exc)[:200]
                with lock:
                    stats["errors"] += 1
                time.sleep(2)
            rec["seconds"] = round(time.time() - t, 1)
            with lock, open(log_path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")

    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(streams)]
    for th in threads:
        th.start()
    while time.time() < stop_at and any(th.is_alive() for th in threads):
        time.sleep(1)
    with lock:
        stuck = list(open_responses)
    for r in stuck:  # level over: abort whatever is still queued or streaming
        _shutdown(r)
    for th in threads:
        th.join(timeout=30)
    stats["aborted_at_end"] = len(stuck)
    return stats
