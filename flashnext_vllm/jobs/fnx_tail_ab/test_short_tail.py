"""--tail-priority short (Son, 23-Oct): reruns from a min-heap, shortest first answers first, no-answer outputs last,
every output's second try before any third; a different rerun takes slot 2, a matching one leaves both slots alone."""
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import direct_arm as client  # noqa: E402

FIRST = {"a": (30000, [[1]]), "b": (5000, [[2]]), "c": (65536, None)}  # first pass: tokens, grid (None = capped)


def reply(grid, tokens, finish="stop"):
    content = json.dumps(grid) if grid is not None else "still thinking"
    return io.BytesIO(json.dumps({"choices": [{"message": {"content": content, "reasoning_content": "r"},
          "finish_reason": finish}], "usage": {"prompt_tokens": 10, "completion_tokens": tokens}}).encode())


def run(tmp_path, monkeypatch, tries):
    ch = tmp_path / "challenges.json"
    ch.write_text(json.dumps({t: {"train": [{"input": [[1]], "output": [[2]]}], "test": [{"input": [[v]]}]}
                              for t, v in (("a", 3), ("b", 4), ("c", 5))}))
    order = []

    def urlopen(request, **kwargs):
        body = json.loads(request.data)
        task = {"[[3]]": "a", "[[4]]": "b", "[[5]]": "c"}[body["messages"][0]["content"].split("--Test Input--")[-1]
                                                          .split("--End")[0].strip().replace("\n", "")]
        if body["seed"] == 7:  # first pass
            toks, grid = FIRST[task]
            return reply(grid, toks, "stop" if grid is not None else "length")
        order.append(task)
        return reply([[8]] if task != "b" else [[2]], 1000)  # a: different rerun, b: matching rerun, c: an answer

    argv = ["direct", "--challenges", str(ch), "--out", str(tmp_path / "out"), "--model", "m", "--effort", "xhigh",
            "--max-tokens", "65536", "--concurrency", "1", "--seed-base", "7", "--tail-pass", "--tail-priority",
            "short", "--tail-max-tries", str(tries)]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(client.urllib.request, "urlopen", urlopen)
    client.main()
    sub = json.loads((tmp_path / "out/submission.json").read_text())
    return order, sub


def test_short_first_then_no_answer_last(tmp_path, monkeypatch):
    order, sub = run(tmp_path, monkeypatch, 1)
    assert order == ["b", "a", "c"], order
    assert sub["a"][0] == {"attempt_1": [[1]], "attempt_2": [[8]]}, "a different rerun keeps both answers"
    assert sub["b"][0]["attempt_1"] == [[2]], "a matching rerun confirms the first answer"
    assert sub["c"][0]["attempt_1"] == [[8]], "the no-answer output gets its rerun's answer"


def test_every_second_try_before_any_third(tmp_path, monkeypatch):
    order, _ = run(tmp_path, monkeypatch, 2)
    assert order == ["b", "a", "c", "b", "a", "c"], order
