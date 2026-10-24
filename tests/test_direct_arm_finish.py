"""--adaptive-cap, --long-lanes and --tail-priority finish (Son, 23-Oct): keep playing each puzzle until it has an
answer, then second tries shortest first (CPU-only mock vLLM: /tokenize, /detokenize, streamed chat, completions)."""
import io
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import direct_arm as client

TASKS = {"a": [[3]], "b": [[4]], "c": [[5]]}  # test inputs
PROMPT_TOKENS = 1000


def which(body):
    text = body["messages"][0]["content"].split("--Test Input--")[-1]
    return next(t for t, g in TASKS.items() if json.dumps(g) in text)


def sse(steps, tokens_per_step, grid, finish="stop", hold=0.0):
    """A streamed chat answer: `steps` reasoning chunks of `tokens_per_step` tokens (continuous usage), then the grid."""
    lines = []
    for k in range(1, steps + 1):
        lines.append({"choices": [{"delta": {"reasoning": "think "}, "finish_reason": None}],
                      "usage": {"prompt_tokens": PROMPT_TOKENS, "completion_tokens": k * tokens_per_step}})
    lines.append({"choices": [{"delta": {"content": json.dumps(grid) if grid else "no grid"}, "finish_reason": finish}],
                  "usage": {"prompt_tokens": PROMPT_TOKENS, "completion_tokens": steps * tokens_per_step + 10}})

    class Stream(io.BytesIO):
        def __iter__(self):
            while True:
                raw = self.readline()
                if not raw:
                    return
                time.sleep(hold)
                yield raw
    return Stream(b"".join(b"data: " + json.dumps(x).encode() + b"\n\n" for x in lines) + b"data: [DONE]\n\n")


def run(tmp_path, monkeypatch, extra, chat, completions=None, tasks=("a", "b", "c"), concurrency=1):
    ch = tmp_path / "challenges.json"
    ch.write_text(json.dumps({t: {"train": [{"input": [[1]], "output": [[2]]}] * (1 + i), "test": [{"input": TASKS[t]}]}
                              for i, t in enumerate(tasks)}))
    argv = ["direct", "--challenges", str(ch), "--out", str(tmp_path / "out"), "--model", "m", "--effort", "xhigh",
            "--max-tokens", "65536", "--concurrency", str(concurrency), "--seed-base", "7", "--context-tokens", "98304",
            "--tail-min-tokens", "1000", *extra]
    seen = []

    def urlopen(request, **kwargs):
        body = json.loads(request.data)
        path = request.full_url.split("8042", 1)[1]
        seen.append((path, body))
        if path == "/tokenize":
            if "messages" in body:
                return io.BytesIO(json.dumps({"count": PROMPT_TOKENS, "max_model_len": 98304,
                                              "tokens": [1] * PROMPT_TOKENS}).encode())
            return io.BytesIO(json.dumps({"tokens": [2] * max(1, len(body["prompt"]) // 4)}).encode())
        if path == "/detokenize":
            return io.BytesIO(json.dumps({"prompt": "<|im_start|>assistant\n<think>\n"}).encode())
        if path == "/v1/completions":
            return io.BytesIO(json.dumps(completions(body)).encode())
        return chat(body, sum(1 for p, _ in seen if p == "/v1/chat/completions"))

    real_sleep = time.sleep
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(client.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(client.time, "sleep", lambda s: real_sleep(min(s, 0.02)))
    client.main()
    sub = json.loads((tmp_path / "out/submission.json").read_text())
    recs = [json.loads(l) for l in (tmp_path / "out/records.jsonl").read_text().splitlines()]
    return seen, sub, recs


def test_cut_while_fresh_puzzles_wait_then_resumed_first(tmp_path, monkeypatch):
    """a thinks past 65,536 while b and c wait: cut, then (tail, finish order) resumed from its own reasoning before
    any rerun of the answered b and c; the server-side forced answer budget sits below the context room."""
    def chat(body, n):
        t = which(body)
        assert body["stream"] and body["thinking_token_budget"] == body["max_tokens"] - 4096
        if t == "a" and n == 1:
            return sse(10, 10000, None, "length")
        return sse(2, 5000 if t == "b" else 8000, {"a": [[6]], "b": [[7]], "c": [[8]]}[t])

    def completions(body):
        return {"choices": [{"text": " more\n</think>\n\n[[9]]<|im_end|>", "finish_reason": "stop"}],
                "usage": {"prompt_tokens": len(body["prompt"]), "completion_tokens": 3000}}

    seen, sub, recs = run(tmp_path, monkeypatch, ["--adaptive-cap", "65536", "--tail-pass", "--tail-resume",
                                                  "--tail-priority", "finish", "--tail-max-tries", "2"], chat, completions)
    first = next(r for r in recs if r["task"] == "a" and not r.get("tail"))
    assert first["finish"] == "length" and first["adaptive"]["cut_at_soft_cap"]
    assert first["adaptive"]["room"] == 98304 - PROMPT_TOKENS - 64
    tail = [r for r in recs if r.get("tail")]
    assert tail[0]["task"] == "a" and tail[0]["resumed"] and tail[0]["attempt"] == 1, "unanswered output plays on first"
    assert sub["a"][0]["attempt_1"] == [[9]]
    reruns = [r["task"] for r in tail[1:]]
    assert reruns[:2] == ["b", "c"], f"second tries shortest first-pass answer first: {reruns}"


def test_in_place_once_queue_is_empty(tmp_path, monkeypatch):
    """The last puzzle thinks past the soft cap after the queue is empty: it keeps going in place and answers."""
    def chat(body, n):
        return sse(9, 10000, [[6]])

    seen, sub, recs = run(tmp_path, monkeypatch, ["--adaptive-cap", "65536"], chat, tasks=("a",))
    r = recs[0]
    assert r["finish"] == "stop" and not r["adaptive"]["cut_at_soft_cap"] and r["adaptive"]["past_soft_cap"]
    assert sub["a"][0]["attempt_1"] == [[6]]


def test_long_lanes_cap_how_many_think_on(tmp_path, monkeypatch):
    """Two puzzles pass the soft cap at the same time with an empty queue and --long-lanes 1: one keeps thinking in
    place, the other is cut (and would be resumed once the long slot frees)."""
    def chat(body, n):
        return sse(9, 10000, [[6]] if which(body) == "a" else [[7]], hold=0.02)

    seen, sub, recs = run(tmp_path, monkeypatch, ["--adaptive-cap", "65536", "--long-lanes", "1"], chat,
                          tasks=("a", "b"), concurrency=2)
    cut = [r for r in recs if r["adaptive"]["cut_at_soft_cap"]]
    kept = [r for r in recs if not r["adaptive"]["cut_at_soft_cap"]]
    assert len(cut) == 1 and len(kept) == 1 and kept[0]["finish"] == "stop"


def test_resume_at_its_limit_gets_a_forced_answer(tmp_path, monkeypatch):
    """A resumed output that runs out of room still thinking gets FORCE_ANSWER and a short answer request."""
    def chat(body, n):
        return sse(10, 10000, None, "length") if n == 1 else sse(1, 1000, [[7]])

    calls = []

    def completions(body):
        calls.append(body)
        if len(calls) == 1:
            return {"choices": [{"text": " still thinking", "finish_reason": "length"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": body["max_tokens"]}}
        return {"choices": [{"text": "[[9]]<|im_end|>", "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 5}}

    seen, sub, recs = run(tmp_path, monkeypatch, ["--adaptive-cap", "65536", "--tail-pass", "--tail-resume",
                                                  "--tail-priority", "finish", "--tail-max-tries", "1"],
                          chat, completions, tasks=("a", "b"))
    res = next(r for r in recs if r.get("resumed"))
    assert res["forced"] and res["parsed"] and sub["a"][0]["attempt_1"] == [[9]]
    assert calls[1]["max_tokens"] == 2048 and len(calls[1]["prompt"]) > len(calls[0]["prompt"])


def test_second_attempts_fewest_thinking_tokens_first(tmp_path, monkeypatch):
    """Once every output has an answer, each gets a second attempt, fewest first-pass thinking tokens first; an
    output whose slot 2 then holds a distinct answer gets no third attempt."""
    tokens = {"a": 30000, "b": 5000, "c": 15000}

    def chat(body, n):
        t = which(body)
        return sse(1, tokens[t], [[n]])

    seen, sub, recs = run(tmp_path, monkeypatch, ["--adaptive-cap", "65536", "--tail-pass", "--tail-priority", "finish",
                                                  "--tail-max-tries", "3"], chat)
    order = [r["task"] for r in recs if r.get("tail")]
    assert order == ["b", "c", "a"], order
    for t in "abc":
        assert sub[t][0]["attempt_2"] not in (None, [[0]]) and sub[t][0]["attempt_2"] != sub[t][0]["attempt_1"]


def refused(prompt_tokens, max_tokens):
    """vLLM 0.30's context refusal: it tokenizes up to the room left, so it states only a lower bound."""
    import urllib.error
    left = 98304 - max_tokens
    body = {"error": {"message": f"This model's maximum context length is 98304 tokens. However, you requested "
                                 f"{max_tokens} output tokens and your prompt contains at least {left + 1} input "
                                 f"tokens, for a total of at least {98304 + 1} tokens.", "code": 400}}
    return urllib.error.HTTPError("http://127.0.0.1:8042/v1/chat/completions", 400, "Bad Request", {},
                                  io.BytesIO(json.dumps(body).encode()))


def chain_run(tmp_path, monkeypatch, history_tokens):
    """One task with two test inputs (--chain-tests): step 2 carries step 1's turn, which /tokenize undercounts; the
    mock server refuses any request whose real prompt + max_tokens exceeds 98,304."""
    ch = tmp_path / "challenges.json"
    ch.write_text(json.dumps({"a": {"train": [{"input": [[1]], "output": [[2]]}],
                                    "test": [{"input": [[3]]}, {"input": [[4]]}]}}))
    argv = ["direct", "--challenges", str(ch), "--out", str(tmp_path / "out"), "--model", "m", "--effort", "xhigh",
            "--max-tokens", "65536", "--concurrency", "1", "--seed-base", "7", "--context-tokens", "98304",
            "--chain-tests", "--adaptive-cap", "65536"]
    chats = []

    def urlopen(request, **kwargs):
        body = json.loads(request.data)
        path = request.full_url.split("8042", 1)[1]
        if path == "/tokenize":
            return io.BytesIO(json.dumps({"count": PROMPT_TOKENS, "max_model_len": 98304}).encode())
        real = PROMPT_TOKENS + (history_tokens if len(body["messages"]) > 1 else 0)
        chats.append((len(body["messages"]), body["max_tokens"]))
        if real + body["max_tokens"] > 98304:
            raise refused(real, body["max_tokens"])
        return sse(1, history_tokens - 10 if len(body["messages"]) == 1 else 2000, [[6]] if len(body["messages"]) == 1 else [[7]])

    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(client.urllib.request, "urlopen", urlopen)
    client.main()
    sub = json.loads((tmp_path / "out/submission.json").read_text())
    recs = [json.loads(l) for l in (tmp_path / "out/records.jsonl").read_text().splitlines()]
    return chats, sub, recs


def test_chain_step_room_from_history_usage(tmp_path, monkeypatch):
    """Step 2's room comes from step 1's usage, so the first request already fits (no refusal)."""
    chats, sub, recs = chain_run(tmp_path, monkeypatch, 40000)
    assert sub["a"][1]["attempt_1"] == [[7]] and not any("error" in r for r in recs)
    assert [n for n, _ in chats] == [1, 3], chats


def test_refusal_with_a_lower_bound_backs_off(tmp_path, monkeypatch):
    """The real prompt (30k) is far above /tokenize's count (1k) and no usage floor applies: the refusals state only
    "at least", so the room is halved until the request fits, and the output still answers."""
    tmp2 = tmp_path / "second"
    tmp2.mkdir()
    ch = tmp2 / "challenges.json"
    ch.write_text(json.dumps({"a": {"train": [{"input": [[1]], "output": [[2]]}], "test": [{"input": [[3]]}]}}))
    argv = ["direct", "--challenges", str(ch), "--out", str(tmp2 / "out"), "--model", "m", "--effort", "xhigh",
            "--max-tokens", "65536", "--concurrency", "1", "--seed-base", "7", "--context-tokens", "98304",
            "--adaptive-cap", "65536"]
    sent = []

    def urlopen(request, **kwargs):
        body = json.loads(request.data)
        if request.full_url.endswith("/tokenize"):
            return io.BytesIO(json.dumps({"count": PROMPT_TOKENS, "max_model_len": 98304}).encode())
        sent.append(body["max_tokens"])
        if 30000 + body["max_tokens"] > 98304:
            raise refused(30000, body["max_tokens"])
        return sse(1, 5000, [[8]])

    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(client.urllib.request, "urlopen", urlopen)
    client.main()
    sub2 = json.loads((tmp2 / "out/submission.json").read_text())
    assert sub2["a"][0]["attempt_1"] == [[8]] and len(sent) == 2 and sent[1] + 30000 <= 98304, sent


def json_reply(grid, tokens=500):
    return io.BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(grid) if grid else "no grid",
                                                           "reasoning_content": "r"}, "finish_reason": "stop"}],
                                  "usage": {"prompt_tokens": 10, "completion_tokens": tokens}}).encode())


def slots_run(tmp_path, monkeypatch, first, followup, rerun, rerun_followup=None):
    """One output: first pass `first` + its follow-up `followup`, then one tail rerun `rerun` (and the rerun's own
    follow-up, if the client asks for it). Returns (slots, the requests' kinds in order)."""
    kinds = []

    def chat(body, n):
        tail = body["seed"] != 7 and body["seed"] != 7 + 500
        if len(body["messages"]) > 1:  # a follow-up turn
            kinds.append("rerun_followup" if tail else "followup")
            return json_reply(rerun_followup if tail else followup)
        kinds.append("rerun" if tail else "first")
        return sse(1, 5000, rerun if tail else first)

    seen, sub, recs = run(tmp_path, monkeypatch, ["--adaptive-cap", "65536", "--tail-pass", "--tail-priority", "finish",
                                                  "--tail-max-tries", "1", "--second-guess"], chat, tasks=("a",))
    return [sub["a"][0]["attempt_1"], sub["a"][0]["attempt_2"]], kinds


def test_slots_first_try_of_each_attempt(tmp_path, monkeypatch):
    """Slot 1 = attempt 1's try 1, slot 2 = attempt 2's try 1 (ahead of attempt 1's follow-up); every attempt asks
    its try 2."""
    slots, kinds = slots_run(tmp_path, monkeypatch, [[1]], [[2]], [[3]], rerun_followup=[[5]])
    assert slots == [[[1]], [[3]]] and kinds == ["first", "followup", "rerun", "rerun_followup"]


def test_slots_dedup_takes_attempt_1_second_try(tmp_path, monkeypatch):
    """The two first tries agree: slot 2 = attempt 1's try 2 (the rerun's own try 2 comes after it)."""
    slots, kinds = slots_run(tmp_path, monkeypatch, [[1]], [[2]], [[1]], rerun_followup=[[5]])
    assert slots == [[[1]], [[2]]] and kinds == ["first", "followup", "rerun", "rerun_followup"]


def test_slots_dedup_asks_the_rerun_for_its_second_try(tmp_path, monkeypatch):
    """The two first tries agree and attempt 1's follow-up repeated its answer: the rerun asks its own follow-up,
    which fills slot 2."""
    slots, kinds = slots_run(tmp_path, monkeypatch, [[1]], [[1]], [[1]], rerun_followup=[[4]])
    assert slots == [[[1]], [[4]]] and kinds == ["first", "followup", "rerun", "rerun_followup"]


def test_long_first_try_still_gets_its_try_2(tmp_path, monkeypatch):
    """A first try that thought on in place to ~92k tokens leaves no room for its follow-up in the full
    conversation: the follow-up still runs, on the prompt and the answer without the reasoning."""
    sent = []

    def chat(body, n):
        if len(body["messages"]) > 1:
            sent.append(body)
            return json_reply([[2]])
        return sse(1, 92000, [[1]])

    seen, sub, recs = run(tmp_path, monkeypatch, ["--adaptive-cap", "65536", "--tail-pass", "--tail-priority", "finish",
                                                  "--tail-max-tries", "1", "--second-guess"], chat, tasks=("a",))
    fu = [r for r in recs if r.get("second_guess") and not r.get("tail")]
    assert fu and fu[0].get("slim_history") and sub["a"][0]["attempt_2"] == [[2]]
    assert all("reasoning_content" not in m for m in sent[0]["messages"])


def test_resumed_attempt_1_gets_its_try_2(tmp_path, monkeypatch):
    """Attempt 1 cut at the soft cap and finished by its resume still gets its try 2, which fills slot 2."""
    def chat(body, n):
        t = which(body)
        if len(body["messages"]) > 1:
            return json_reply([[4]])
        if t == "a" and n == 1:
            return sse(10, 10000, None, "length")
        return sse(1, 5000, [[7]])

    def completions(body):
        return {"choices": [{"text": " more\n</think>\n\n[[9]]<|im_end|>", "finish_reason": "stop"}],
                "usage": {"prompt_tokens": len(body["prompt"]), "completion_tokens": 3000}}

    seen, sub, recs = run(tmp_path, monkeypatch, ["--adaptive-cap", "65536", "--tail-pass", "--tail-resume",
                                                  "--tail-priority", "finish", "--tail-max-tries", "1", "--second-guess"],
                          chat, completions, tasks=("a", "b"))
    res = next(r for r in recs if r.get("resumed"))
    t2 = [r for r in recs if r.get("tail_followup") and r["task"] == "a"]
    assert res["parsed"] and t2 and t2[0]["tail_attempt"] == 1
    assert sub["a"][0]["attempt_1"] == [[9]] and sub["a"][0]["attempt_2"] == [[4]]
