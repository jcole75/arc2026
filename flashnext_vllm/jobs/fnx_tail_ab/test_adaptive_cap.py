"""--adaptive-cap (Son, 22-Oct): cut at the soft cap only while fresh main jobs wait; otherwise keep thinking in place to
the context limit, with the answer forced by the server's thinking budget. CPU-only mock server (streamed SSE)."""
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import direct_arm as client  # noqa: E402

MAX_LEN = 98304


def sse(tokens, grid, step=4096, finish="stop"):
    """A streamed reply: reasoning deltas with continuous usage every `step` tokens, then the answer (if any)."""
    lines, n = [], 0
    while n < tokens:
        n = min(tokens, n + step)
        lines.append({"choices": [{"delta": {"reasoning": "x"}, "finish_reason": None}],
                      "usage": {"prompt_tokens": 100, "completion_tokens": n}})
    if grid is not None:
        lines.append({"choices": [{"delta": {"content": json.dumps(grid)}, "finish_reason": finish}],
                      "usage": {"prompt_tokens": 100, "completion_tokens": n + 10}})
    else:
        lines[-1]["choices"][0]["finish_reason"] = finish
    return io.BytesIO(("".join(f"data: {json.dumps(l)}\n\n" for l in lines) + "data: [DONE]\n\n").encode())


def run(tmp_path, monkeypatch, tasks, extra, answer):
    ch = tmp_path / "challenges.json"
    ch.write_text(json.dumps({t: {"train": [{"input": [[1]], "output": [[2]]}], "test": [{"input": [[v]]}]}
                              for t, v in tasks.items()}))
    argv = ["direct", "--challenges", str(ch), "--out", str(tmp_path / "out"), "--model", "m", "--effort", "xhigh",
            "--max-tokens", "65536", "--concurrency", "1", "--seed-base", "7", "--context-tokens", str(MAX_LEN),
            "--adaptive-cap", "65536", *extra]
    bodies = []

    def urlopen(request, **kwargs):
        body = json.loads(request.data)
        if request.full_url.endswith("/tokenize"):
            return io.BytesIO(json.dumps({"count": 100, "max_model_len": MAX_LEN}).encode())
        bodies.append(body)
        return answer(body, len(bodies))

    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(client.urllib.request, "urlopen", urlopen)
    client.main()
    sub = json.loads((tmp_path / "out/submission.json").read_text())
    recs = [json.loads(l) for l in (tmp_path / "out/records.jsonl").read_text().splitlines()]
    return bodies, sub, recs


def test_cut_at_soft_cap_while_fresh_jobs_wait_then_in_place_when_queue_empty(tmp_path, monkeypatch):
    # two puzzles, one lane: the first runs while the second waits (cut at 65,536); the second runs with the queue
    # empty, so it thinks past the soft cap in place and answers at 80k
    bodies, sub, recs = run(tmp_path, monkeypatch, {"a": 3, "b": 4}, [],
                            lambda body, n: sse(80000, [[5]]))
    first = [r for r in recs if r.get("attempt") == 1 and not r.get("tail")]
    cut = [r for r in first if r["adaptive"]["cut_at_soft_cap"]]
    kept = [r for r in first if not r["adaptive"]["cut_at_soft_cap"]]
    assert len(cut) == 1 and cut[0]["finish"] == "length" and not cut[0]["parsed"]
    assert len(kept) == 1 and kept[0]["finish"] == "stop" and kept[0]["parsed"] and kept[0]["adaptive"]["past_soft_cap"]
    assert sub[kept[0]["task"]][0]["attempt_1"] == [[5]] and sub[cut[0]["task"]][0]["attempt_1"] == [[0]]
    for b in bodies:  # room to the context limit, answer forced 4,096 tokens before it, streamed with usage
        assert b["stream"] and b["max_tokens"] == MAX_LEN - 100 - 64
        assert b["thinking_token_budget"] == MAX_LEN - 100 - 64 - 4096
        assert b["stream_options"] == {"include_usage": True, "continuous_usage_stats": True}


def test_answer_under_the_soft_cap_is_untouched(tmp_path, monkeypatch):
    _, sub, recs = run(tmp_path, monkeypatch, {"a": 3, "b": 4}, [], lambda body, n: sse(20000, [[6]]))
    assert all(r["parsed"] and not r["adaptive"]["cut_at_soft_cap"] for r in recs)
    assert sub["a"][0]["attempt_1"] == [[6]] and sub["b"][0]["attempt_1"] == [[6]]


def test_tail_rerun_of_a_cut_output_is_streamed_without_the_soft_cut(tmp_path, monkeypatch):
    def answer(body, n):
        return sse(80000, [[7]]) if n > 1 else sse(80000, [[5]])
    bodies, sub, recs = run(tmp_path, monkeypatch, {"a": 3, "b": 4}, ["--tail-pass", "--tail-max-tries", "1"], answer)
    tail = [r for r in recs if r.get("tail")]
    assert tail, "the cut output is re-run in the tail"
    assert all(not r["adaptive"]["cut_at_soft_cap"] for r in tail)
    assert all(sub[t][0]["attempt_1"] not in (None, [[0]]) for t in ("a", "b")), "every output ends with an answer"


def test_a_refused_room_is_retried_with_the_servers_input_count(tmp_path, monkeypatch):
    # 23-Oct eval60: /tokenize undercounted chain steps, the room overshot the context and the server answered 400
    import urllib.error
    calls = {"n": 0}

    def answer(body, n):
        calls["n"] += 1
        if calls["n"] == 1:
            msg = (b'{"error": {"message": "max_tokens is too large: 98140. This model\'s maximum context length is '
                   b'98304 tokens and your request has 500 input tokens (98140 > 98304 - 500)."}}')
            raise urllib.error.HTTPError("http://x/v1/chat/completions", 400, "Bad Request", {}, io.BytesIO(msg))
        return sse(20000, [[6]])
    bodies, sub, recs = run(tmp_path, monkeypatch, {"a": 3}, [], answer)
    assert sub["a"][0]["attempt_1"] == [[6]], "the retried request answered"
    assert bodies[-1]["max_tokens"] == MAX_LEN - 500 - 64, bodies[-1]["max_tokens"]
