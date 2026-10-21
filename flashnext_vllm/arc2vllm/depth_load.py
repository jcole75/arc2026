"""Depth-controlled decode load: N streams, each holding a ~DEPTH-token prompt and generating GEN tokens.

Prompts are public ARC-AGI-2 *training* tasks rendered as text until the target depth; every stream gets a
different task order (no shared prefixes). Uses /v1/completions with ignore_eos, so this measures serving speed
only, never accuracy.

Chat workload (build_chat_prompts): the shape of a chained ARC-2 run, for speculative-decoding acceptance. Earlier
training-task conversations (saved traces: the task prompt, the model's reasoning and answer) form the history up to
the target depth, then a new training task in ARC Prize's prompt template; requests go to /v1/chat/completions with
reasoning effort xhigh and the server's default sampling (the checkpoint's generation_config, as Jack's client).
"""
from __future__ import annotations

import gzip
import json
import random
import threading
import time
import urllib.request
from pathlib import Path

# ARC Prize's system_prompt.txt, as Jack's direct_arm.py fills it (JSON grids)
ARC_TEMPLATE = """You are participating in a puzzle solving competition. You are an expert at solving puzzles.

Below is a list of input and output pairs with a pattern. Your goal is to identify the pattern or transformation in the training examples that maps the input to the output, then apply that pattern to the test input to give a final output.

Respond in the format of the training output examples

--Training Examples--
{training_examples}
--End of Training Examples--

--Test Input--
{test_input}
--End of Test Input--

Your response:"""
CHAT_DEFAULTS = {"chat_template_kwargs": {"reasoning_effort": "xhigh"}}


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


def arc_prompt(task: dict, test_index: int = 0) -> str:
    ex = "".join(f"--Example {i}-- \n\n INPUT: \n\n{json.dumps(p['input'])}\n\nOUTPUT: \n\n{json.dumps(p['output'])}\n\n"
                 for i, p in enumerate(task["train"]))
    return ARC_TEMPLATE.format(training_examples=ex, test_input=json.dumps(task["test"][test_index]["input"]))


def load_history(path: Path) -> list[dict]:
    """Finished turns from saved client traces (a .json.gz list, or a directory of per-trace .json.gz files)."""
    path = Path(path)
    if path.is_dir():
        recs = [json.load(gzip.open(f)) for f in sorted(path.glob("*.json.gz"))]
    else:
        recs = json.load(gzip.open(path))
    return [r for r in recs if r.get("finish") == "stop" and (r.get("content") or "").strip() and r.get("messages")]


def build_chat_prompts(training_json: Path, tokenizer_dir: Path, n: int, depth: int, history_path: Path | None,
                       seed: int = 0) -> list[list[dict]]:
    """n chat message lists: earlier turns as history up to ~depth tokens (chat template included), then a new
    training task. depth 0 (or no history file) gives the new task alone. Every stream gets its own order."""
    tasks = json.loads(Path(training_json).read_text())
    history = load_history(history_path) if history_path and depth > 0 else []
    turns = [[{"role": "user", "content": r["messages"][-1]["content"]},
              {"role": "assistant", "content": r["content"], "reasoning_content": r.get("reasoning") or ""}]
             for r in history]
    def plain(msgs):
        return "".join(m["content"] + m.get("reasoning_content", "") for m in msgs)

    try:
        from transformers import AutoTokenizer  # from the job's venv

        tok = AutoTokenizer.from_pretrained(str(tokenizer_dir))

        def count(msgs):
            try:  # the server renders the same template, so this is the prompt length it will see
                text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                               **CHAT_DEFAULTS["chat_template_kwargs"])
            except Exception:  # noqa: BLE001 - a template that refuses these messages: count the text alone
                text = plain(msgs)
            return len(tok.encode(text, add_special_tokens=False))
    except Exception:  # noqa: BLE001 - ~3 characters per token for JSON grids and prose together
        def count(msgs):
            return len(plain(msgs)) // 3

    turn_tokens = [count(t) for t in turns]
    used = {r["task"] for r in history}
    fresh = sorted(t for t in tasks if t not in used)
    prompts = []
    for s in range(n):
        rnd = random.Random(seed * 1000 + s)
        final = [{"role": "user", "content": arc_prompt(tasks[fresh[rnd.randrange(len(fresh))]])}]
        total, msgs = count(final), []
        order = list(range(len(turns)))
        rnd.shuffle(order)
        for i in order:  # greedy fill: skip a turn that would overshoot, try the shorter ones after it
            if total + turn_tokens[i] <= depth:
                msgs += turns[i]
                total += turn_tokens[i]
        prompts.append(msgs + final)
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


def run_level(base_url: str, model: str, prompts: list, streams: int, seconds: float, gen_tokens: int,
              log_path: Path, once: bool = False, chat_extra: dict | None = None) -> dict:
    """streams concurrent request loops until `seconds` pass. once=True: each stream sends a single request (one
    resident lane per stream, no second prefill wave) and the level ends when they finish or time runs out.
    A prompt that is a message list goes to /v1/chat/completions (CHAT_DEFAULTS, or chat_extra merged over them:
    server-default sampling, EOS honored); a string goes to /v1/completions as the speed harness always did."""
    stop_at = time.time() + seconds
    lock = threading.Lock()
    stats = {"requests": 0, "completion_tokens": 0, "errors": 0}
    open_responses = set()

    def worker(i: int):
        k = 0
        while time.time() < stop_at and not (once and k):
            prompt = prompts[(i + k * streams) % len(prompts)]
            if isinstance(prompt, list):
                url = base_url + "/v1/chat/completions"
                body = {"model": model, "messages": prompt, "max_tokens": gen_tokens, "stream": True,
                        "stream_options": {"include_usage": True}, **CHAT_DEFAULTS, **(chat_extra or {})}
            else:
                url = base_url + "/v1/completions"
                body = {"model": model, "prompt": prompt, "max_tokens": gen_tokens, "ignore_eos": True,
                        "temperature": 1.0, "top_p": 0.95, "top_k": 20, "stream": True,
                        "stream_options": {"include_usage": True}}
            k += 1
            t = time.time()
            rec = {"stream": i, "start": round(t, 2)}
            try:
                req = urllib.request.Request(url, data=json.dumps(body).encode(),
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
                            for c in chunk.get("choices") or []:
                                if c.get("finish_reason"):
                                    rec["finish"] = c["finish_reason"]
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
