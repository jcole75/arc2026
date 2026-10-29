#!/usr/bin/env python3
"""Rolling-window continuation test (Son, 24-Oct): does a capped trace still solve if, at the 64k cap, its context is
compressed to the prompt + the first 2k + the last 10k reasoning tokens and it keeps thinking?

For every capped first pass in the traces file (task, test_index, the chat messages it was sent, and its reasoning),
two continuations run against the served model, each for up to --more new tokens:
  full        the chat prompt + all of its reasoning (what --tail-resume or a longer cap would continue from)
  compressed  the chat prompt + the first --head reasoning tokens + a one-line gap marker + the last --tail tokens
The prompt is rebuilt the way direct_arm's --tail-resume does it: /tokenize on the messages with the same
reasoning_effort, then the reasoning tokens, sent as a raw /v1/completions prompt. A continuation that reaches its
limit still thinking also gets direct_arm's FORCE_ANSWER and --force tokens to answer; both the unforced and the
forced outcome are recorded. Grids are parsed with direct_arm.parse_grid; scoring against the solutions happens off
the box. No solutions here.

Rolling compression (Son, 25-Oct: "System Prompt -> Puzzle -> Solving 64k; System Prompt -> Puzzle -> First 8k, Last
16k -> Continue reasoning"), --arms full,roll:
  roll  round 1 continues from the prompt + the first --head reasoning tokens + the gap marker + the last --tail ones
        until the reasoning context is --round-cap tokens again; still thinking, it compresses again (the same first
        --head tokens of the original reasoning, the last --tail of everything so far) and goes on, up to --rounds
        rounds; then FORCE_ANSWER as above. rounds[] records each round's context, new tokens and finish
  full  with --more 0: continues to the server's context limit (--max-len, minus the prompt and the forced-answer room),
        what the entry's --tail-resume does today
  rolling_window_test.py ... --arms full,roll --head 8192 --tail 16384 --round-cap 65536 --rounds 3 --more 0
Roll at overflow (Son, 25-Oct: "just allow 98304 from the get go ... and then roll when it overflows"), --arms fullroll:
  fullroll  the full arm (think to the context limit; its forced answer is written at once as arm "full", today's
            entry), then, still thinking at the limit, the same output rolls instead: the first --head tokens of the
            original reasoning + the gap + the last --tail of everything so far, thinking until the context overflows
            again (--round-cap 0), up to --rounds rounds, then the forced answer. arm "fullroll_partial" records each
            round that ended still thinking
  rolling_window_test.py ... --arms fullroll --head 8192 --tail 16384 --round-cap 0 --rounds 2 --more 0
Roll inside the server (Son, 28-Oct: "keep 40k and put them in using splicing ... and keep going"), --arms splice:
  splice    the full context, max_tokens --splice-tokens past it; a server with ARC2_FNX_ROLL (kv_roll.py) rolls the
            request at the window in place, reusing the kept KV and GDN state, so one request thinks until it answers
            or reaches --splice-tokens (or the RoPE table); then the forced answer from the client's own text roll of
            everything so far (first --head + gap + last --tail)
  rolling_window_test.py ... --arms splice --splice-tokens 160000 --head 8192 --tail 16384

  rolling_window_test.py BASE_URL TRACES.json OUT.jsonl [--model fnx] [--effort xhigh] [--head 2000] [--tail 10000]
                         [--more 16384] [--force 2048] [--workers 64] [--arms compressed,full] [--rounds 3]
                         [--round-cap 65536] [--max-len 98304]
"""
import argparse
import json
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from direct_arm import FORCE_ANSWER, parse_grid  # noqa: E402

GAP = "\n\n[... earlier reasoning omitted ...]\n\n"


def post(base, path, body, timeout=86400):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def answer(text):
    content = text.split("</think>", 1)[1] if "</think>" in text else ""
    return parse_grid(content.split("<|im_end|>", 1)[0])


_FORCE_IDS: list = []


def force_room(args, kw) -> int:
    """Context left free for the forced answer: FORCE_ANSWER's tokens + --force new tokens + 32 for re-tokenising the
    generated text (the full arm's forced prompt re-tokenises it), so prompt + max_tokens stays within --max-len."""
    if not _FORCE_IDS:
        _FORCE_IDS.extend(post(args.base_url, "/tokenize", {**kw, "prompt": FORCE_ANSWER, "add_special_tokens": False},
                               60)["tokens"])
    return len(_FORCE_IDS) + args.force + 32


def run_one(args, tr, arm, emit=None):
    kw = {"model": args.model}
    base = args.base_url
    prompt = post(base, "/tokenize", {**kw, "messages": tr["messages"], "add_generation_prompt": True,
                                      "chat_template_kwargs": {"reasoning_effort": args.effort}}, 300)["tokens"]
    text = tr["reasoning"]
    if "<think>" not in post(base, "/detokenize", {**kw, "tokens": prompt[-8:]}, 60).get("prompt", ""):
        text = "<think>\n" + text  # the template did not open the think block, so the model wrote it itself
    reasoning = post(base, "/tokenize", {**kw, "prompt": text, "add_special_tokens": False}, 300)["tokens"]
    if arm == "roll":
        return run_roll(args, tr, kw, prompt, reasoning)
    if arm == "splice":
        return run_splice(args, tr, kw, prompt, reasoning)
    if arm == "compressed" and len(reasoning) > args.head + args.tail:
        gap = post(base, "/tokenize", {**kw, "prompt": GAP, "add_special_tokens": False}, 60)["tokens"]
        context = reasoning[:args.head] + gap + reasoning[-args.tail:]
    else:
        context = reasoning
    rec = {"task": tr["task"], "test_index": tr["test_index"], "arm": arm, "prompt_tokens": len(prompt),
           "reasoning_tokens": len(reasoning), "context_reasoning_tokens": len(context)}
    t = time.time()
    more = args.more or args.max_len - len(prompt) - len(context) - force_room(args, kw)  # 0: to the context limit
    rec["max_tokens"] = more
    body = {**kw, "prompt": prompt + context, "max_tokens": more, "skip_special_tokens": False,
            **({"return_token_ids": True} if arm == "fullroll" else {})}
    c = post(base, "/v1/completions", body)
    out = c["choices"][0].get("text") or ""
    rec.update(finish=c["choices"][0].get("finish_reason"), new_tokens=(c.get("usage") or {}).get("completion_tokens"),
               answered="</think>" in out)
    grid = answer(out)
    rec["grid"] = grid
    if grid is None and "</think>" not in out and rec["finish"] == "length" and args.force:
        more = post(base, "/tokenize", {**kw, "prompt": out + FORCE_ANSWER, "add_special_tokens": False}, 300)["tokens"]
        f = post(base, "/v1/completions", dict(body, prompt=prompt + context + more, max_tokens=args.force))
        rec["forced_grid"] = answer(out + FORCE_ANSWER + (f["choices"][0].get("text") or ""))
        rec["forced_tokens"] = (f.get("usage") or {}).get("completion_tokens")
    rec["seconds"] = round(time.time() - t, 1)
    if arm != "fullroll":
        return rec
    # fullroll: the above is today's entry (think to the context limit, then the forced answer): written at once as
    # arm "full"; still thinking at the limit, the same output rolls from there instead of being forced
    if emit:
        emit(dict(rec, arm="full"))
    if rec["answered"] or rec["finish"] != "length":
        return dict(rec, rolled=False)
    ch = c["choices"][0]
    ids = ch.get("token_ids") or post(base, "/tokenize", {**kw, "prompt": out, "add_special_tokens": False}, 300)["tokens"]
    roll = run_roll(args, tr, kw, prompt, reasoning + ids, arm="fullroll", emit=emit)
    roll.update(rolled=True, full_new_tokens=rec["new_tokens"], full_forced_grid=rec.get("forced_grid"),
                first_pass_reasoning_tokens=len(reasoning))
    return roll


def run_splice(args, tr, kw, prompt, reasoning):
    """--arms splice: one request past the window; the server rolls it in place (see the module doc)."""
    base = args.base_url
    rec = {"task": tr["task"], "test_index": tr["test_index"], "arm": "splice", "prompt_tokens": len(prompt),
           "reasoning_tokens": len(reasoning), "max_tokens": args.splice_tokens}
    t = time.time()
    c = post(base, "/v1/completions", {**kw, "prompt": prompt + reasoning, "max_tokens": args.splice_tokens,
                                         "skip_special_tokens": False, "return_token_ids": True,
                                         # the roll keeps the chat prompt, not the earlier reasoning sent with it
                                         "vllm_xargs": {"arc2_roll_head": len(prompt)}})
    ch = c["choices"][0]
    out = ch.get("text") or ""
    rec.update(finish=ch.get("finish_reason"), new_tokens=(c.get("usage") or {}).get("completion_tokens"),
               answered="</think>" in out, grid=answer(out))
    if rec["grid"] is None and "</think>" not in out and rec["finish"] == "length" and args.force:
        ids = ch.get("token_ids") or post(base, "/tokenize", {**kw, "prompt": out, "add_special_tokens": False},
                                          300)["tokens"]
        so_far = list(reasoning) + list(ids)
        gap = post(base, "/tokenize", {**kw, "prompt": GAP, "add_special_tokens": False}, 60)["tokens"]
        force = post(base, "/tokenize", {**kw, "prompt": FORCE_ANSWER, "add_special_tokens": False}, 60)["tokens"]
        context = so_far[:args.head] + gap + so_far[-args.tail:]
        f = post(base, "/v1/completions", {**kw, "prompt": prompt + context + force, "max_tokens": args.force,
                                             "skip_special_tokens": False})
        rec["forced_grid"] = answer(out + FORCE_ANSWER + (f["choices"][0].get("text") or ""))
        rec["forced_tokens"] = (f.get("usage") or {}).get("completion_tokens")
    rec["tail_text"] = out[-1500:]  # read by hand: coherent after the rolls?
    rec["seconds"] = round(time.time() - t, 1)
    return rec


def run_roll(args, tr, kw, prompt, reasoning, arm="roll", emit=None):
    """--arms roll: rounds of (first --head + gap + last --tail reasoning tokens) -> think until the reasoning context
    is --round-cap again (0: until the context overflows), compressing anew between rounds; the forced answer after
    the last round. emit gets a progress record (arm + "_partial") after every round that ends still thinking."""
    base = args.base_url
    gap = post(base, "/tokenize", {**kw, "prompt": GAP, "add_special_tokens": False}, 60)["tokens"]
    head, so_far = reasoning[:args.head], list(reasoning)
    rec = {"task": tr["task"], "test_index": tr["test_index"], "arm": arm, "prompt_tokens": len(prompt),
           "reasoning_tokens": len(reasoning), "rounds": []}
    t, out, context, ids, finish = time.time(), "", [], [], None
    for r in range(1, args.rounds + 1):
        context = head + gap + so_far[-args.tail:] if len(so_far) > args.head + args.tail else so_far
        room = min(args.round_cap - len(context) if args.round_cap else 1 << 30,
                   args.max_len - len(prompt) - len(context) - force_room(args, kw))
        c = post(base, "/v1/completions", {**kw, "prompt": prompt + context, "max_tokens": room,
                                             "skip_special_tokens": False, "return_token_ids": True})
        ch = c["choices"][0]
        out, finish = ch.get("text") or "", ch.get("finish_reason")
        ids = ch.get("token_ids") or post(base, "/tokenize", {**kw, "prompt": out, "add_special_tokens": False},
                                          300)["tokens"]
        rec["rounds"].append({"round": r, "context_tokens": len(context), "max_tokens": room, "finish": finish,
                              "new_tokens": (c.get("usage") or {}).get("completion_tokens"), "answered": "</think>" in out})
        if "</think>" in out or finish != "length":
            break
        so_far += ids
        if emit and r < args.rounds:
            emit({"task": tr["task"], "test_index": tr["test_index"], "arm": arm + "_partial", "rounds": list(rec["rounds"])})
    rec.update(finish=finish, answered="</think>" in out, context_reasoning_tokens=len(context),
               answered_round=len(rec["rounds"]) if "</think>" in out else None,
               new_tokens=sum(x["new_tokens"] or 0 for x in rec["rounds"]), grid=answer(out))
    if rec["grid"] is None and "</think>" not in out and finish == "length" and args.force:
        force = post(base, "/tokenize", {**kw, "prompt": FORCE_ANSWER, "add_special_tokens": False}, 60)["tokens"]
        f = post(base, "/v1/completions", {**kw, "prompt": prompt + context + ids + force, "max_tokens": args.force,
                                             "skip_special_tokens": False})
        rec["forced_grid"] = answer(out + FORCE_ANSWER + (f["choices"][0].get("text") or ""))
        rec["forced_tokens"] = (f.get("usage") or {}).get("completion_tokens")
    rec["seconds"] = round(time.time() - t, 1)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base_url")
    ap.add_argument("traces")
    ap.add_argument("out")
    ap.add_argument("--model", default="fnx")
    ap.add_argument("--effort", default="xhigh")
    ap.add_argument("--head", type=int, default=2000)
    ap.add_argument("--tail", type=int, default=10000)
    ap.add_argument("--more", type=int, default=16384)
    ap.add_argument("--force", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--arms", default="compressed,full", help="any of compressed, full, roll, fullroll, splice")
    ap.add_argument("--rounds", type=int, default=3, help="roll: compress-and-continue rounds before the forced answer")
    ap.add_argument("--round-cap", type=int, default=65536, help="roll: reasoning context that ends a round")
    ap.add_argument("--max-len", type=int, default=98304, help="the server's --max-model-len")
    ap.add_argument("--splice-tokens", type=int, default=160000, help="splice: max_tokens past the trace")
    ap.add_argument("--limit", type=int, default=0, help="only the first N traces (a smoke)")
    args = ap.parse_args()
    traces = json.loads(Path(args.traces).read_text(encoding="utf-8"))
    if args.limit:
        traces = traces[:args.limit]
    done_keys = set()  # a Spot restart reruns the arm: keep finished continuations, redo the rest
    if Path(args.out).exists():
        for line in Path(args.out).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if "error" not in r:
                    done_keys.add((r["task"], r["test_index"], r["arm"]))
    jobs = [(tr, arm) for tr in traces for arm in args.arms.split(",")
            if (tr["task"], tr["test_index"], arm) not in done_keys]
    lock = threading.Lock()
    done = {"n": 0}
    with open(args.out, "a") as fh, ThreadPoolExecutor(args.workers) as ex:
        def emit(rec):  # an interim record (fullroll's forced-at-the-limit baseline, a finished roll round)
            with lock:
                fh.write(json.dumps(rec) + "\n")
                fh.flush()

        def work(job):
            tr, arm = job
            try:
                rec = run_one(args, tr, arm, emit)
            except Exception as exc:  # noqa: BLE001 - one bad request must not stop the rest
                rec = {"task": tr["task"], "test_index": tr["test_index"], "arm": arm, "error": repr(exc)[:300]}
            with lock:
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                done["n"] += 1
                print(f"{done['n']}/{len(jobs)} {rec['task']} {rec['test_index']} {arm} {rec.get('finish')} "
                      f"answered={rec.get('answered')} grid={rec.get('grid') is not None}", flush=True)
        list(ex.map(work, jobs))


if __name__ == "__main__":
    main()
