#!/usr/bin/env python3
"""Replay saved attempt-1 conversations with a follow-up asking for a different second answer.

For each saved trace (direct_arm.py --save-traces) that ended normally with a parsed grid, send
trace.messages + the assistant turn (content + reasoning) + SECOND_GUESS, capped at --max-tokens.
Only the follow-up is generated, so the cost measured here is the extra cost of a second answer
in the same conversation (on Kaggle the history would also be prefix-cached).
usage: replay_second_guess.py TRACES_DIR OUT_DIR --base-url URL --model NAME [--max-tokens 16384]
"""
import argparse, concurrent.futures as cf, glob, gzip, json, os, sys, threading, time, urllib.request

sys.path.insert(0, os.environ.get("DIRECT_ARM_DIR", os.path.dirname(os.path.abspath(__file__)) + "/.."))
from direct_arm import parse_grid  # noqa: E402

PROMPTS = {
    "alt": ("Suppose your answer above is wrong. Re-examine the training examples and find a different "
            "interpretation of the transformation that is also consistent with all of them (for example one "
            "you considered and rejected). Apply that alternative to the test input and give a second output "
            "grid that differs from your first answer. Be brief. End with only the grid."),
    # OPSD-style privileged feedback (Tufa's self-distillation law, arXiv 2605.30070): the gap between plain accuracy
    # and accuracy with privileged context predicts the RL/self-distillation gain. Research screen only: uses labels.
    "feedback": ("Your answer above is wrong. It has the {shape} and differs from the correct output at these cells "
                 "(row, column), 0-indexed: {cells}. Re-examine the training examples with this in mind, find the rule "
                 "you missed, and give a corrected output grid. Be brief. End with only the grid."),
}
SOL = None

ap = argparse.ArgumentParser()
ap.add_argument("traces"); ap.add_argument("out")
ap.add_argument("--base-url", required=True); ap.add_argument("--model", required=True)
ap.add_argument("--max-tokens", type=int, default=16384)
ap.add_argument("--effort", default="xhigh")
ap.add_argument("--prompt", default="alt", choices=sorted(PROMPTS))
ap.add_argument("--concurrency", type=int, default=4)
ap.add_argument("--seed", type=int, default=1000)
ap.add_argument("--sampling", default=None,
                help="explicit temperature,top_k,top_p sent per request (e.g. 1.0,20,0.95) for servers that ignore the model's "
                     "generation config (3090: --generation-config vllm); default: none sent, the server's defaults apply")
ap.add_argument("--solutions", default=None, help="evaluation solutions JSON (needed by --prompt feedback)")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
if args.prompt == "feedback":
    SOL = json.load(open(args.solutions))
lock = threading.Lock()
done = set()
rec_path = os.path.join(args.out, "records.jsonl")
if os.path.exists(rec_path):
    done = {(r["task"], r["test_index"]) for r in map(json.loads, open(rec_path))}


def post(body):
    req = urllib.request.Request(args.base_url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=7200) as r:
        return json.loads(r.read())


def one(path):
    d = json.load(gzip.open(path, "rt"))
    first = parse_grid(d.get("content") or "")
    rec = {"task": d["task"], "test_index": d["test_index"], "chain_step": d.get("chain_step"),
           "first_finish": d.get("finish"), "first": first}
    if first is None or d.get("finish") != "stop":
        rec["skipped"] = "no first answer"
    else:
        text = PROMPTS[args.prompt]
        if args.prompt == "feedback":
            gold = SOL[d["task"]][d["test_index"]]
            if first == gold:
                rec["skipped"] = "first answer correct"
                with lock, open(rec_path, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                return
            if len(first) != len(gold) or len(first[0]) != len(gold[0]):
                shape = f"wrong shape ({len(first)}x{len(first[0])}; the correct output is {len(gold)}x{len(gold[0])})"
                cells = "n/a"
            else:
                diff = [(r, c) for r in range(len(gold)) for c in range(len(gold[0])) if first[r][c] != gold[r][c]]
                shape = "right shape"
                cells = ", ".join(f"({r},{c})" for r, c in diff[:60]) + (f" and {len(diff) - 60} more" if len(diff) > 60 else "")
            text = text.format(shape=shape, cells=cells)
        msgs = d["messages"] + [{"role": "assistant", "content": d["content"], "reasoning_content": d["reasoning"]},
                                {"role": "user", "content": text}]
        body = {"model": args.model, "messages": msgs, "max_tokens": args.max_tokens,
                "chat_template_kwargs": {"reasoning_effort": args.effort}, "seed": args.seed}
        if args.sampling:
            _t, _k, _p = args.sampling.split(",")
            body.update(temperature=float(_t), top_k=int(_k), top_p=float(_p))
        t = time.time()
        try:
            resp = post(body); c = resp["choices"][0]
            content = c["message"].get("content") or ""
            reasoning = c["message"].get("reasoning") or c["message"].get("reasoning_content") or ""
            g = parse_grid(content)
            rec.update(finish=c.get("finish_reason"), usage=resp.get("usage"), second=g,
                       same_as_first=(g == first), reasoning_chars=len(reasoning), content_tail=content[-300:])
        except Exception as e:  # noqa: BLE001
            rec["error"] = repr(e)[:300]
        rec["seconds"] = round(time.time() - t, 1)
    with lock, open(rec_path, "a") as fh:
        fh.write(json.dumps(rec) + "\n")


paths = []
for p in sorted(glob.glob(os.path.join(args.traces, "*_a1.json.gz"))):
    b = os.path.basename(p).split("_")
    if (b[0], int(b[1])) not in done:
        paths.append(p)
print(f"replaying {len(paths)} traces", flush=True)
with cf.ThreadPoolExecutor(args.concurrency) as ex:
    list(ex.map(one, paths))
print("SECOND_GUESS_DONE", flush=True)
