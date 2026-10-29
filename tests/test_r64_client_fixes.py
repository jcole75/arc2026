"""r64 client fixes (10-28, GPT-6 Astra review items 2, 5, 6 + table): the farm copy of Son's r64 client
(flashnext_vllm/jobs/fnx_acc/farm/direct_arm_r64farm.py) run in-process against a fake vLLM (urlopen patched) and a
fake clock. Covers: one deadline bounds every request path (adaptive streams are cut at it), resumes hold back time and
tokens for the forced answer, a capped output with no room to think still gets a forced answer, an answer that began
before the soft cap is completed (and a cut partial answer is completed by the tail), the 30x30-grid answer allowance,
failures that ran no reasoning do not use up tail tries, --dp-affinity headers on every request kind (persisted), and
the strict grid validator / [[0]] as a real answer."""
import importlib.util
import io
import json
import os
import sys
import threading
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

import pytest

ROOT = Path(__file__).resolve().parents[1]
# R64_CLIENT=<path> runs the same tests on another copy (e.g. Son's original client with the fixes patch applied)
FARM = Path(os.environ.get("R64_CLIENT") or ROOT / "flashnext_vllm/jobs/fnx_acc/farm/direct_arm_r64farm.py")
sys.path.insert(0, str(ROOT / "scripts"))  # answer_repair for --repair-on-eos


def load():
    spec = importlib.util.spec_from_file_location("r64farm_under_test", FARM)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M = load()
RATE = 18.0  # fake server decode rate per request = the client's --tail-tokens-per-second

# the flags the r64 client runs with (r64_client_flags.json, 10-28) minus the deadline, which each test sets
R64 = ["--effort", "xhigh", "--attempts", "1", "--max-tokens", "65536", "--context-tokens", "98304",
       "--min-useful-tokens", "49152", "--stream-tokens-per-second", "0.0", "--save-traces", "--chain-tests",
       "--second-guess", "--second-guess-max-tokens", "16384", "--tail-pass", "--tail-tokens-per-second", "18.0",
       "--tail-priority", "finish", "--tail-resume", "--tail-resume-total", "98304", "--adaptive-cap", "65536",
       "--adaptive-answer-tokens", "4096", "--long-lanes", "24", "--tail-force-tokens", "2048", "--tail-max-tries", "3"]


def flags(*switches, drop=(), **over):
    """R64 with values overridden (k=v), store_true switches added and flags dropped (with their value if any)."""
    out = list(R64)
    for k in drop:
        i = out.index(k)
        del out[i:i + (1 if i + 1 == len(out) or out[i + 1].startswith("--") else 2)]
    out += list(switches)
    for k, v in over.items():
        k = "--" + k.replace("_", "-")
        if k in out:
            out[out.index(k) + 1] = str(v)
        else:
            out += [k, str(v)]
    return out


def task(mark, n_tests=1, extra_pairs=0):
    """A task whose every grid carries its marker colour (identifies the task in any request text)."""
    g = [[mark] * 3, [0, mark, 0]]
    return {"train": [{"input": g, "output": g[::-1]} for _ in range(1 + extra_pairs)],
            "test": [{"input": [[mark] * 3, [mark, 0, 0]]} for _ in range(n_tests)]}


MARKS = {7: "A", 8: "B", 9: "C"}  # marker colour -> task id


class Clock:
    def __init__(self):
        self.now = 1_000_000.0
        self.lock = threading.Lock()

    def time(self):
        return self.now

    def sleep(self, dt):
        self.advance(dt)

    def advance(self, dt):
        with self.lock:
            self.now += dt


def http_error(code=500, msg="engine boom"):
    return urllib.error.HTTPError("http://fake", code, msg, {}, io.BytesIO(msg.encode()))


class JSONResp:
    def __init__(self, obj):
        self.data = json.dumps(obj).encode()

    def read(self, *a):
        d, self.data = self.data, b""
        return d

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class StreamResp:
    def __init__(self, gen):
        self.gen = gen

    def __iter__(self):
        return self.gen

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.gen.close()
        return False


class Server:
    """Fake vLLM: char = token. chat(task, kind, body) -> script dict; completion(task, prompt_text, body) ->
    (text, finish) or an exception to raise. Scripts: reasoning (tokens), content (text), finish, endless
    (reasoning forever, ignoring max_tokens), budget (honour thinking_token_budget, default True)."""

    def __init__(self, clock, chat, completion=None, ctx=98304):
        self.clock, self.chat, self.completion, self.ctx = clock, chat, completion, ctx
        self.reqs = []
        self.counts = {}

    @staticmethod
    def render(messages):
        parts = []
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n")
            if m.get("reasoning_content"):
                parts.append("<think>\n" + m["reasoning_content"] + "\n</think>\n\n")
            parts.append((m.get("content") or "") + "<|im_end|>\n")
        return "".join(parts) + "<|im_start|>assistant\n<think>\n"

    def text_of(self, path, body):
        if "messages" in body:
            return self.render(body["messages"])
        p = body.get("prompt", body.get("tokens"))
        return "".join(map(chr, p)) if isinstance(p, list) else (p or "")

    def task_of(self, text):
        for mark, t in MARKS.items():
            if f"[{mark}, {mark}, {mark}]" in text or f"<{t}>" in text:
                return t
        return None

    def kind_of(self, body):
        msgs = body["messages"]
        if body.get("continue_final_message"):
            return "repair"
        last = msgs[-1]["content"]
        if last.startswith("Suppose your answer above is wrong"):
            return "second_guess"
        if sum(m["role"] == "user" for m in msgs) > 1:
            return "chain"
        return "first"

    def __call__(self, req, timeout=None):
        path = urlparse(req.full_url).path
        body = json.loads(req.data)
        text = self.text_of(path, body)
        hdrs = {k.lower(): v for k, v in req.header_items()}
        t = self.task_of(text) or (self.reqs[-1]["task"] if self.reqs else None)
        rec = {"path": path, "body": body, "task": t, "rank": hdrs.get("x-data-parallel-rank"), "at": self.clock.now,
               "text": text, "timeout": timeout}
        self.reqs.append(rec)
        self.clock.advance(0.5)  # network + queue
        if path == "/tokenize":
            toks = [ord(c) for c in text]
            return JSONResp({"count": len(toks), "tokens": toks, "max_model_len": self.ctx})
        if path == "/detokenize":
            return JSONResp({"prompt": text})
        if path == "/v1/completions":
            out = self.completion(t, text, body)
            if isinstance(out, Exception):
                raise out
            gen, finish = out
            if len(gen) > body["max_tokens"]:
                gen, finish = gen[:body["max_tokens"]], "length"
            self.clock.advance(len(gen) / RATE)
            return JSONResp({"choices": [{"text": gen, "finish_reason": finish}],
                             "usage": {"prompt_tokens": len(body["prompt"]), "completion_tokens": len(gen)}})
        assert path == "/v1/chat/completions", path
        kind = self.kind_of(body)
        rec["kind"] = kind
        n = self.counts[(t, kind)] = self.counts.get((t, kind), 0) + 1
        script = self.chat(t, kind, n, body)
        if isinstance(script, Exception):
            raise script
        n_prompt = len(text)
        if body.get("stream"):
            return StreamResp(self.stream(t, script, body, n_prompt))
        reasoning = f"<{t}> " * (script.get("reasoning", 100) // 4)
        content, finish = script.get("content", ""), script.get("finish", "stop")
        n_out = len(reasoning) + len(content)
        if n_out > body["max_tokens"]:
            content, finish = "", "length"
            n_out = body["max_tokens"]
        self.clock.advance(n_out / RATE)
        return JSONResp({"choices": [{"message": {"content": content, "reasoning_content": reasoning},
                                      "finish_reason": finish}],
                         "usage": {"prompt_tokens": n_prompt, "completion_tokens": n_out}})

    def stream(self, t, script, body, n_prompt):
        n, max_tokens = 0, body["max_tokens"]
        budget = body.get("thinking_token_budget") if script.get("budget", True) else None
        endless = script.get("endless", False)

        def chunk(delta, k, finish=None):
            self.clock.advance(k / RATE)
            return ("data: " + json.dumps({"choices": [{"delta": delta, "finish_reason": finish}],
                                           "usage": {"prompt_tokens": n_prompt, "completion_tokens": n}}) + "\n").encode()

        piece = (f"<{t}> " * 25)[:100]
        want = script.get("reasoning", 100)
        while endless or n < want:
            if not endless and ((budget and n >= budget) or n >= max_tokens):
                break
            k = 100 if endless else min(100, want - n, max_tokens - n, (budget or 10 ** 9) - n)
            n += k
            yield chunk({"reasoning_content": piece[:k]}, k)
            yield b"\n"
        content = script.get("content", "")
        i, finish = 0, script.get("finish", "stop")
        while i < len(content):
            if n >= max_tokens:
                finish = "length"
                break
            k = min(20, len(content) - i, max_tokens - n)
            n += k
            yield chunk({"content": content[i:i + k]}, k)
            i += k
        if not content and n >= max_tokens:
            finish = "length"
        yield chunk({}, 0, finish)
        yield b"data: [DONE]\n"


def run_client(tmp_path, monkeypatch, server, tasks, targets, extra, clock, out_name="out"):
    tmp_path.mkdir(parents=True, exist_ok=True)
    ch = tmp_path / "c.json"
    ch.write_text(json.dumps(tasks))
    tg = tmp_path / "t.json"
    tg.write_text(json.dumps(targets))
    out = tmp_path / out_name
    monkeypatch.setattr(M, "time", SimpleNamespace(time=clock.time, sleep=clock.sleep))
    monkeypatch.setattr(M.urllib.request, "urlopen", server)
    monkeypatch.setattr(sys, "argv", ["direct_arm", "--challenges", str(ch), "--targets", str(tg), "--out", str(out),
                                      "--base-url", "http://fake", "--model", "m", "--concurrency", "1",
                                      *[str(x) for x in extra]])
    start = clock.now
    M.main()
    recs = [json.loads(x) for x in (out / "records.jsonl").read_text().splitlines()]
    return start, out, recs, json.loads((out / "submission.json").read_text())


def clock_bound(deadline_abs, at):
    """What the client may ask at fake time `at`: the time left minus the 30 s margin at 95% of 18 tokens/s."""
    return int((deadline_abs - at - M.DEADLINE_MARGIN) * 0.95 * RATE)


GRID = "[[1, 2], [3, 4]]"


# ---------------------------------------------------------------------------------------------------------- clock
def test_adaptive_first_pass_capped_by_clock_and_every_request_bounded(tmp_path, monkeypatch):
    clock = Clock()

    def chat(t, kind, n, body):
        if kind == "first":
            return {"reasoning": 10 ** 6, "content": "Answer:\n" + GRID}  # thinks until the server forces the answer
        return {"reasoning": 200, "content": "[[4, 3], [2, 1]]"}  # second guess

    srv = Server(clock, chat)
    start, out, recs, sub = run_client(tmp_path, monkeypatch, srv, {"A": task(7)}, [["A", 0]],
                                       flags(hard_deadline_seconds=1000), clock)
    deadline = start + 1000
    first = [r for r in srv.reqs if r.get("kind") == "first"][0]
    # the adaptive request asks for the time left, not the 98k context room (which it used to ask regardless)
    assert first["body"]["max_tokens"] <= clock_bound(deadline, first["at"]) < 20000
    assert first["body"]["thinking_token_budget"] == first["body"]["max_tokens"] - 4096
    assert sub["A"][0]["attempt_1"] == [[1, 2], [3, 4]]
    for r in srv.reqs:  # every request, every path: sent before the deadline, capped by the time left
        assert r["at"] < deadline
        if "max_tokens" in r["body"]:
            assert r["body"]["max_tokens"] <= clock_bound(deadline, r["at"]) + 1, r["path"]
        assert r["timeout"] <= deadline - r["at"] + 1e-6
    assert clock.now < deadline


def test_stream_cut_at_deadline_while_bytes_keep_coming(tmp_path, monkeypatch):
    clock = Clock()
    srv = Server(clock, lambda t, kind, n, body: {"endless": True})  # ignores max_tokens and keeps streaming
    start, out, recs, sub = run_client(tmp_path, monkeypatch, srv, {"A": task(7)}, [["A", 0]],
                                       flags(hard_deadline_seconds=600), clock)
    deadline = start + 600
    first = [r for r in recs if r.get("attempt") == 1 and not r.get("tail")][0]
    assert first["finish"] == "deadline" and first["adaptive"]["cut_at_deadline"]
    assert deadline <= clock.now < deadline + 100 / RATE + 1  # cut within one chunk of the deadline
    assert all(r["at"] < deadline for r in srv.reqs), "nothing launched after the deadline"
    assert sub["A"][0]["attempt_1"] == [[0]]


def test_resume_reserves_time_and_tokens_for_forced_answer(tmp_path, monkeypatch):
    clock = Clock()

    def chat(t, kind, n, body):
        if t == "A" and kind == "first":
            return {"reasoning": 10 ** 6}  # cut at the soft cap (B still queued)
        return {"reasoning": 100, "content": GRID}

    def completion(t, text, body):
        if text.endswith(M.FORCE_ANSWER):
            return "[[5]]<|im_end|>", "stop"
        return f"<{t}> " * 10 ** 5, "length"  # thinks on until its cap

    srv = Server(clock, chat, completion, ctx=20000)
    tasks = {"A": task(7), "B": task(8, extra_pairs=1)}
    start, out, recs, sub = run_client(tmp_path, monkeypatch, srv, tasks, [["A", 0], ["B", 0]],
                                       flags(hard_deadline_seconds=1100, context_tokens=20000, adaptive_cap=5000,
                                             second_guess_max_tokens=2048), clock)
    deadline = start + 1100
    comps = [r for r in srv.reqs if r["path"] == "/v1/completions"]
    resume, force = comps
    force_tokens = M.ANSWER_FLOOR  # --tail-force-tokens 2048 is raised to the 30x30 allowance
    assert force["body"]["max_tokens"] == force_tokens
    # the resume's own cap leaves the forced answer its tokens (context) and its time (decode + re-prefill)
    ctx_room = 20000 - len(resume["body"]["prompt"]) - 64
    assert resume["body"]["max_tokens"] <= ctx_room - force_tokens
    reserve = M.FORCE_PREFILL_SECONDS + force_tokens / RATE
    assert resume["body"]["max_tokens"] <= int((deadline - resume["at"] - M.DEADLINE_MARGIN - reserve) * 0.95 * RATE)
    assert resume["body"]["max_tokens"] >= 8192, "time-bound but still a real resume"
    assert force["at"] < deadline - M.DEADLINE_MARGIN and clock.now < deadline
    assert sub["A"][0]["attempt_1"] == [[5]]
    rec = [r for r in recs if r.get("tail") and r["task"] == "A"][0]
    assert rec["resumed"] and rec["forced"] and rec["parsed"]


def test_no_room_to_think_but_forced_answer_fits(tmp_path, monkeypatch):
    clock = Clock()

    def chat(t, kind, n, body):
        if t == "A" and kind == "first":
            return {"reasoning": 10 ** 6}
        return {"reasoning": 100, "content": GRID}

    def completion(t, text, body):
        assert text.endswith(M.FORCE_ANSWER), "only a forced answer fits"
        return "[[6, 6]]<|im_end|>", "stop"

    srv = Server(clock, chat, completion, ctx=9000)
    tasks = {"A": task(7), "B": task(8, extra_pairs=1)}
    start, out, recs, sub = run_client(tmp_path, monkeypatch, srv, tasks, [["A", 0], ["B", 0]],
                                       flags(context_tokens=9000, adaptive_cap=3000, second_guess_max_tokens=2048),
                                       clock)
    comps = [r for r in srv.reqs if r["path"] == "/v1/completions"]
    assert len(comps) == 1 and comps[0]["body"]["max_tokens"] == M.ANSWER_FLOOR
    rec = [r for r in recs if r.get("tail") and r["task"] == "A"][0]
    assert rec["force_only"] and rec["parsed"] and rec["finish"] == "stop"
    assert sub["A"][0]["attempt_1"] == [[6, 6]]


# ------------------------------------------------------------------------------------------------- capped rescue
def test_answer_begun_before_soft_cap_is_completed(tmp_path, monkeypatch):
    clock = Clock()
    long = "[[" + ", ".join(["1"] * 30) + "]" + "".join(", [" + ", ".join(["2"] * 30) + "]" for _ in range(5)) + "]"

    def chat(t, kind, n, body):
        if t == "A" and kind == "first":
            return {"reasoning": 2900, "content": "Answer:\n" + long}  # crosses the 3,000 soft cap mid-grid
        return {"reasoning": 100, "content": GRID}

    srv = Server(clock, chat)
    tasks = {"A": task(7), "B": task(8, extra_pairs=1)}
    start, out, recs, sub = run_client(tmp_path, monkeypatch, srv, tasks, [["A", 0], ["B", 0]],
                                       flags(adaptive_cap=3000, drop=["--tail-pass"]), clock)
    first = [r for r in recs if r["task"] == "A" and r["attempt"] == 1][0]
    assert first["finish"] == "stop" and first["parsed"] and not first["adaptive"]["cut_at_soft_cap"]
    assert first["adaptive"]["answer_at"] == 2900 and first["adaptive"]["past_soft_cap"]
    assert sub["A"][0]["attempt_1"] == json.loads(long)


def test_partial_answer_cut_at_allowance_is_kept_and_completed(tmp_path, monkeypatch):
    clock = Clock()
    head = "[[1, 2], [3, "

    def chat(t, kind, n, body):
        if t == "A" and kind == "first":  # an answer that rambles past its allowance mid-grid
            return {"reasoning": 2900, "content": head + " " * 6000 + "4]]"}
        return {"reasoning": 100, "content": GRID}

    def completion(t, text, body):
        assert "</think>\n\n" + head in text, "the resume continues the cut answer, not the reasoning"
        return "4]]<|im_end|>", "stop"

    srv = Server(clock, chat, completion)
    tasks = {"A": task(7), "B": task(8, extra_pairs=1)}
    start, out, recs, sub = run_client(tmp_path, monkeypatch, srv, tasks, [["A", 0], ["B", 0]],
                                       flags(adaptive_cap=3000, second_guess_max_tokens=2048), clock)
    first = [r for r in recs if r["task"] == "A" and r["attempt"] == 1 and not r.get("tail")][0]
    assert first["finish"] == "length" and first["adaptive"]["cut_at_soft_cap"] and not first["parsed"]
    assert 2900 + 4096 <= first["usage"]["completion_tokens"] <= 2900 + 4096 + 20  # allowance from the answer start
    comps = [r for r in srv.reqs if r["path"] == "/v1/completions"]
    assert len(comps) == 1 and comps[0]["body"]["max_tokens"] == M.ANSWER_FLOOR
    tail = [r for r in recs if r.get("tail") and r["task"] == "A"][0]
    assert tail["answer_completion"] and tail["parsed"]
    assert sub["A"][0]["attempt_1"] == [[1, 2], [3, 4]]


def test_30x30_grid_fits_forced_allowance():
    big = [[(i * j) % 10 for j in range(30)] for i in range(30)]
    rows = "[\n" + ",\n".join(json.dumps(r) for r in big) + "\n]"
    for text in (json.dumps(big), rows, "```json\n" + rows + "\n```"):
        assert len(text) < M.ANSWER_FLOOR <= 4096  # one token per character is an upper bound for grid text
    assert M.ANSWER_FLOOR >= 2763 + 200  # measured FN tokenizer count, one row per line (10-28), plus a lead-in
    assert M.grid_answer_tokens(30, 30) == M.ANSWER_FLOOR > M.grid_answer_tokens(10, 10)


def test_effective_allowances_in_manifest(tmp_path, monkeypatch):
    clock = Clock()
    srv = Server(clock, lambda t, kind, n, body: {"reasoning": 100, "content": GRID})
    start, out, recs, sub = run_client(tmp_path, monkeypatch, srv, {"A": task(7)}, [["A", 0]], flags(), clock)
    args = json.loads((out / "run_manifest.json").read_text())["args"]
    assert args["tail_force_tokens"] == 2048 and args["force_tokens"] == M.ANSWER_FLOOR
    assert args["answer_tokens"] == 4096


# ------------------------------------------------------------------------------------------------ retry accounting
def test_transport_failures_do_not_use_tail_tries(tmp_path, monkeypatch):
    clock = Clock()
    calls = []

    def chat(t, kind, n, body):
        calls.append(kind)
        if kind == "first" and n <= 3:  # first pass and the first two tail reruns fail at the server
            return http_error()
        return {"reasoning": 100, "content": GRID}

    srv = Server(clock, chat)
    start, out, recs, sub = run_client(tmp_path, monkeypatch, srv, {"A": task(7)}, [["A", 0]],
                                       flags(tail_max_tries=1), clock)
    tails = [r for r in recs if r.get("tail") and not r.get("second_guess")]
    assert [bool(r.get("infra_failure")) for r in tails] == [True, True, False]
    assert sub["A"][0]["attempt_1"] == [[1, 2], [3, 4]]


def test_permanent_failure_is_bounded(tmp_path, monkeypatch):
    clock = Clock()
    srv = Server(clock, lambda t, kind, n, body: http_error(503))
    start, out, recs, sub = run_client(tmp_path, monkeypatch, srv, {"A": task(7)}, [["A", 0]],
                                       flags(tail_max_tries=3), clock)
    assert len([r for r in recs if r.get("tail")]) == 3
    assert sub["A"][0]["attempt_1"] == [[0]]


def test_failed_resume_keeps_capped_reasoning(tmp_path, monkeypatch):
    clock = Clock()

    def chat(t, kind, n, body):
        if t == "A" and kind == "first":
            return {"reasoning": 10 ** 6}
        return {"reasoning": 100, "content": GRID}

    seen = []

    def completion(t, text, body):
        seen.append(text)
        if len(seen) == 1:
            return http_error(502)
        return "</think>\n\n[[7]]<|im_end|>", "stop"

    srv = Server(clock, chat, completion)
    tasks = {"A": task(7), "B": task(8, extra_pairs=1)}
    start, out, recs, sub = run_client(tmp_path, monkeypatch, srv, tasks, [["A", 0], ["B", 0]],
                                       flags(adaptive_cap=3000, tail_max_tries=1, second_guess_max_tokens=2048), clock)
    assert len(seen) == 2 and seen[0] == seen[1], "the retry resumes the same reasoning, not a fresh rerun"
    assert not [r for r in srv.reqs if r.get("kind") == "first" and r["task"] == "A"][1:]
    assert sub["A"][0]["attempt_1"] == [[7]]


def test_failed_rerun_does_not_block_a_later_rerun(tmp_path, monkeypatch):
    clock = Clock()

    def chat(t, kind, n, body):
        if kind == "first":
            return [{"reasoning": 100, "content": GRID}, http_error(500),
                    {"reasoning": 100, "content": "[[9, 9]]"}][min(n, 3) - 1] if n <= 3 else {"content": GRID}
        if kind == "second_guess":
            return {"reasoning": 100, "content": "[[4, 3], [2, 1]]"}

    srv = Server(clock, chat)
    start, out, recs, sub = run_client(tmp_path, monkeypatch, srv, {"A": task(7)}, [["A", 0]],
                                       flags(tail_max_tries=1), clock)
    reruns = [r for r in recs if r.get("tail") and not r.get("second_guess")]
    assert [bool(r.get("infra_failure")) for r in reruns] == [True, False]
    assert reruns[0]["tail_attempt"] is None and reruns[1]["tail_attempt"] == 2
    assert sub["A"][0]["attempt_1"] == [[1, 2], [3, 4]]


# ---------------------------------------------------------------------------------------------------- DP affinity
def affinity_run(tmp_path, monkeypatch, out_name, seed=None):
    clock = Clock()

    def chat(t, kind, n, body):
        if t == "B" and kind == "first":
            return {"reasoning": 10 ** 6}  # capped: tail resume + forced answer
        if t == "A" and kind == "chain":
            return {"reasoning": 100, "content": "no grid here"}  # finish stop, no grid: repair
        if kind == "repair":
            return {"reasoning": 0, "content": GRID}
        return {"reasoning": 100, "content": GRID}

    def completion(t, text, body):
        if text.endswith(M.FORCE_ANSWER):
            return "[[5]]<|im_end|>", "stop"
        return f"<{t}> " * 10 ** 5, "length"

    srv = Server(clock, chat, completion)
    tasks = {"A": task(7, n_tests=2, extra_pairs=2), "B": task(8)}
    out = tmp_path / out_name
    if seed:
        out.mkdir(parents=True)
        (out / "dp_affinity.json").write_text(json.dumps(seed))
    run_client(tmp_path, monkeypatch, srv, tasks, [["A", 0], ["A", 1], ["B", 0]],
               flags("--repair-on-eos", dp_affinity=2, adaptive_cap=3000, second_guess_max_tokens=2048), clock,
               out_name)
    return srv, json.loads((out / "dp_affinity.json").read_text())


def test_affinity_header_on_every_request_and_persisted(tmp_path, monkeypatch):
    srv, saved = affinity_run(tmp_path, monkeypatch, "run1")
    assert saved == {"n": 2, "ranks": {"B": 0, "A": 1}}  # round-robin in task order (B is smaller, so first)
    kinds = {(r["path"], r.get("kind")) for r in srv.reqs}
    for want in [("/v1/chat/completions", "first"), ("/v1/chat/completions", "chain"),
                 ("/v1/chat/completions", "second_guess"), ("/v1/chat/completions", "repair"),
                 ("/v1/completions", None), ("/tokenize", None), ("/detokenize", None)]:
        assert want in kinds, want
    assert len([r for r in srv.reqs if r["path"] == "/v1/completions"]) == 2, "resume + forced answer"
    for r in srv.reqs:
        assert r["task"] in ("A", "B") and r["rank"] == str(saved["ranks"][r["task"]]), (r["path"], r.get("kind"))
    # a restart keeps a saved assignment (here the opposite of what round-robin would pick)
    srv2, saved2 = affinity_run(tmp_path, monkeypatch, "run2", seed={"n": 2, "ranks": {"A": 0, "B": 1}})
    assert saved2["ranks"] == {"A": 0, "B": 1}
    assert all(r["rank"] == str(saved2["ranks"][r["task"]]) for r in srv2.reqs)


def test_affinity_off_sends_no_header(tmp_path, monkeypatch):
    clock = Clock()
    srv = Server(clock, lambda t, kind, n, body: {"reasoning": 100, "content": GRID})
    start, out, recs, sub = run_client(tmp_path, monkeypatch, srv, {"A": task(7)}, [["A", 0]], flags(), clock)
    assert srv.reqs and all(r["rank"] is None for r in srv.reqs)
    assert not (out / "dp_affinity.json").exists()


def test_assign_affinity_balanced_and_sticky(tmp_path):
    p = tmp_path / "aff.json"
    assert M.assign_affinity(p, ["t1", "t2", "t3", "t4", "t5"], 2) == {"t1": 0, "t2": 1, "t3": 0, "t4": 1, "t5": 0}
    again = M.assign_affinity(p, ["t5", "t6", "t1", "t7"], 2)  # restart with a new task order and new tasks
    assert {k: again[k] for k in ("t1", "t5")} == {"t1": 0, "t5": 0} and (again["t6"], again["t7"]) == (1, 0)
    assert json.loads(p.read_text())["ranks"] == again


# ------------------------------------------------------------------------------------------------- grid validity
@pytest.mark.parametrize("g,ok", [
    ([[0]], True), ([[9] * 30] * 30, True), ([[1, 2], [3, 4]], True),
    ([], False), ([[]], False), ([[1, 2], [3]], False), ([[10]], False), ([[-1]], False), ([[True]], False),
    ([[1.0]], False), ([[0] * 31], False), ([[0]] * 31, False), ([1, 2], False), ([[[1]]], False), (None, False),
])
def test_valid_grid(g, ok):
    assert M.valid_grid(g) is ok


def test_parse_grid_uses_validator():
    assert M.parse_grid("x [[1, 2], [3, 4]] then [[10, 2], [3, 4]]") == [[1, 2], [3, 4]]
    assert M.parse_grid(json.dumps([[0] * 31])) is None
    assert M.parse_grid("[[1, 2], [3]]") is None
    assert M.all_grids("[[0]] [[5, 5]]") == [[[0]], [[5, 5]]]  # one bracket run, two grids
    assert M.parse_grid("Answer:\n[[1, 2]]\n\n[[3, 4]]\n") == [[3, 4]]
    assert M.parse_grid("[[1, 2], [3, 4]] [[1, 2], [3") == [[1, 2], [3, 4]]


def test_zero_grid_is_a_real_answer(tmp_path, monkeypatch):
    clock = Clock()

    def chat(t, kind, n, body):
        if kind == "second_guess":
            return {"reasoning": 100, "content": "[[1]]"}
        return {"reasoning": 100, "content": "[[0]]"}

    srv = Server(clock, chat)
    start, out, recs, sub = run_client(tmp_path, monkeypatch, srv, {"A": task(7)}, [["A", 0]],
                                       flags(tail_max_tries=1), clock)
    assert sub["A"][0] == {"attempt_1": [[0]], "attempt_2": [[1]]}
    tails = [r for r in recs if r.get("tail") and not r.get("second_guess")]
    assert tails and all(r["attempt"] == 2 for r in tails), "[[0]] answered: no 'no answer' rerun of attempt 1"
