"""Lean program-synthesis loop for ARC-AGI-2 (replacement for the OpenCode agent).

Per task:
  round 0: one chat request with n samples -> extract `transform` -> run on train
           inputs + test inputs in a label-free sandbox.
  rounds 1..R: for the best failing programs, one short feedback turn showing the
           train-pair mismatches (no reasoning replayed, no file tools, no compaction).
  stop as soon as `stop_after` distinct train-passing programs exist or the task
  time box expires.

Attempts per test output = test outputs of train-passing programs, grouped by
identical output and ranked by vote count, then by earliest discovery.
Only challenge files are read; scoring lives in score.py.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from sandbox import run_program

SYSTEM = (
    "You are an expert at ARC-AGI puzzles and Python. Each puzzle maps an input grid to an "
    "output grid by one hidden rule shared by all examples. Grids are lists of rows; cells are "
    "colors 0-9 (0 is usually background)."
)

INSTRUCTIONS = """Find the rule and implement it as a Python function:

```python
def transform(grid: list[list[int]]) -> list[list[int]]:
    ...
```

Requirements:
- The same function must reproduce EVERY training output exactly and generalize to the test input(s).
- You may use numpy and the standard library (scipy.ndimage is available). No I/O.
- Be efficient in your reasoning: identify the rule, check it against each example, then write the code.
- End your answer with exactly one ```python code block containing the complete function (and any helpers)."""


def grid_text(g: list[list[int]]) -> str:
    return "\n".join("".join(str(v) for v in row) for row in g)


def task_prompt(task: dict) -> str:
    parts = []
    for i, pair in enumerate(task["train"], 1):
        gi, go = pair["input"], pair["output"]
        parts.append(
            f"## Example {i}\nInput ({len(gi)}x{len(gi[0])}):\n{grid_text(gi)}\n"
            f"Output ({len(go)}x{len(go[0])}):\n{grid_text(go)}"
        )
    for j, pair in enumerate(task["test"], 1):
        gi = pair["input"]
        parts.append(f"## Test input {j} ({len(gi)}x{len(gi[0])}):\n{grid_text(gi)}")
    return "\n\n".join(parts) + "\n\n" + INSTRUCTIONS


CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def extract_code(text: str) -> str | None:
    blocks = [b for b in CODE_RE.findall(text or "") if "def transform" in b]
    return blocks[-1] if blocks else None


def feedback_prompt(task: dict, results: list[dict]) -> str:
    lines = ["Your function does not reproduce all training examples. Details:"]
    shown = 0
    for i, (pair, res) in enumerate(zip(task["train"], results), 1):
        if res.get("ok") and res["output"] == pair["output"]:
            lines.append(f"- Example {i}: correct.")
            continue
        if not res.get("ok"):
            lines.append(f"- Example {i}: ERROR\n{res.get('error', '')[-800:]}")
            continue
        got, exp = res["output"], pair["output"]
        if shown < 2:
            if len(got) == len(exp) and len(got[0]) == len(exp[0]):
                wrong = sum(a != b for ra, rb in zip(got, exp) for a, b in zip(ra, rb))
                lines.append(f"- Example {i}: {wrong} wrong cells. Your output:\n{grid_text(got)}\n"
                             f"Expected:\n{grid_text(exp)}")
            else:
                lines.append(f"- Example {i}: wrong shape {len(got)}x{len(got[0])}, expected "
                             f"{len(exp)}x{len(exp[0])}. Your output:\n{grid_text(got)}")
            shown += 1
        else:
            lines.append(f"- Example {i}: wrong output.")
    lines.append("Reconsider the rule (it may be different from what you assumed), then give the "
                 "complete corrected function in one ```python block.")
    return "\n".join(lines)


SALVAGE = ("\n\nI'm out of thinking time. I'll commit to my best hypothesis and write the "
           "implementation now.\n</think>\n\n```python\n")


def render(messages: list[dict]) -> str:
    """Qwen ChatML with an open thinking block for the next assistant turn."""
    text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    return text + "<|im_start|>assistant\n<think>\n"


class Client:
    def __init__(self, base_url: str, model: str, timeout: float, temperature: float):
        self.url = base_url.rstrip("/") + "/v1/completions"
        self.model, self.timeout, self.temperature = model, timeout, temperature
        self.lock = threading.Lock()
        self.prompt_tokens = self.completion_tokens = 0

    def complete(self, prompt: str, n: int, max_tokens: int, seed: int, timeout: float):
        payload = {"model": self.model, "prompt": prompt, "n": n, "max_tokens": max_tokens,
                   "temperature": self.temperature, "top_p": 0.95, "top_k": 20, "seed": seed,
                   "skip_special_tokens": False}
        req = urllib.request.Request(self.url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=max(5.0, min(timeout, self.timeout))) as r:
            res = json.loads(r.read())
        usage = res.get("usage") or {}
        with self.lock:
            self.prompt_tokens += usage.get("prompt_tokens", 0)
            self.completion_tokens += usage.get("completion_tokens", 0)
        return res["choices"], usage


def solve_task(task_id: str, task: dict, client: Client, args, global_deadline: float) -> dict:
    t0 = time.time()
    deadline = min(t0 + args.task_seconds, global_deadline)
    n_train, n_test = len(task["train"]), len(task["test"])
    inputs = [p["input"] for p in task["train"]] + [p["input"] for p in task["test"]]
    base_msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task_prompt(task)}]
    log = {"task_id": task_id, "rounds": [], "prompt_tokens": 0, "completion_tokens": 0}
    passing: list[dict] = []  # {code, test_outputs, round}
    seen_codes: set[str] = set()
    pool: list[dict] = []  # failing candidates for feedback: {code, score, results}

    def evaluate(code: str, rnd: int, parent_msgs: list[dict]):
        if code in seen_codes:
            return
        seen_codes.add(code)
        res = run_program(code, inputs, timeout=args.exec_timeout)
        train_res, test_res = res[:n_train], res[n_train:]
        exact = [r.get("ok") and r["output"] == p["output"] for r, p in zip(train_res, task["train"])]
        if all(exact) and all(r.get("ok") for r in test_res):
            passing.append({"code": code, "round": rnd, "test_outputs": [r["output"] for r in test_res]})
        else:
            score = sum(exact) + 0.5 * sum(bool(r.get("ok")) for r in train_res) / max(1, n_train)
            pool.append({"code": code, "score": score, "results": train_res, "msgs": parent_msgs})

    def call(prompt, n, max_tokens, seed):
        remaining = deadline - time.time()
        if remaining < 10:
            return []
        for attempt in range(3):
            try:
                choices, usage = client.complete(prompt, n, max_tokens, seed, deadline - time.time())
                break
            except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError) as exc:
                log["rounds"].append({"error": f"{type(exc).__name__}: {exc}"[:300]})
                if attempt == 2 or deadline - time.time() < 40:
                    return []
                time.sleep(10 * (attempt + 1))
        log["prompt_tokens"] += usage.get("prompt_tokens", 0)
        log["completion_tokens"] += usage.get("completion_tokens", 0)
        return choices

    def request(msgs, n, seed):
        """Sample n answers; force an answer for samples that exhaust the thinking budget.
        Returns (texts, finish_reasons, n_salvaged)."""
        prompt = render(msgs)
        choices = call(prompt, n, args.think_tokens, seed)
        texts, finish, cut = [], [], []
        for c in choices:
            t = c.get("text") or ""
            finish.append(c.get("finish_reason"))
            if c.get("finish_reason") == "length" and "</think>" not in t:
                cut.append(t)
            else:
                texts.append(t.split("</think>")[-1])
        if cut and args.answer_tokens > 0:
            def salvage(i_t):
                i, t = i_t
                ch = call(prompt + t + SALVAGE, 1, args.answer_tokens, seed + 7919 + i)
                return "```python\n" + ch[0].get("text", "") if ch else ""
            with cf.ThreadPoolExecutor(len(cut)) as ex:
                texts.extend(ex.map(salvage, enumerate(cut)))
        return texts, finish, len(cut)

    # Round 0: n independent samples sharing the prompt prefix.
    r0 = time.time()
    texts, finish, n_cut = request(base_msgs, args.samples, args.seed)
    codes = [extract_code(t) for t in texts]
    for code in codes:
        if code:
            evaluate(code, 0, base_msgs + [{"role": "assistant", "content": f"```python\n{code}```"}])
    log["rounds"].append({"round": 0, "n": len(texts), "with_code": sum(1 for c in codes if c),
                          "finish": finish, "salvaged": n_cut, "passing": len(passing),
                          "seconds": round(time.time() - r0, 1)})

    # Feedback rounds on the best failing programs.
    for rnd in range(1, args.rounds + 1):
        if len(passing) >= args.stop_after or not pool or deadline - time.time() < 30:
            break
        pool.sort(key=lambda d: -d["score"])
        parents, pool[:] = pool[: args.repair_width], []
        r0 = time.time()

        def repair(i_parent):
            i, parent = i_parent
            msgs = parent["msgs"] + [{"role": "user", "content": feedback_prompt(task, parent["results"])}]
            texts, _, _ = request(msgs, 1, args.seed + 1000 * rnd + i)
            out = []
            for t in texts:
                code = extract_code(t)
                if code:
                    out.append((code, msgs + [{"role": "assistant", "content": f"```python\n{code}```"}]))
            return out

        with cf.ThreadPoolExecutor(len(parents)) as ex:
            for out in ex.map(repair, enumerate(parents)):
                for code, msgs in out:
                    evaluate(code, rnd, msgs)
        log["rounds"].append({"round": rnd, "parents": len(parents), "passing": len(passing),
                              "seconds": round(time.time() - r0, 1)})

    # Rank test outputs of passing programs by votes, then discovery order.
    attempts = []
    for j in range(n_test):
        votes: dict[str, list] = {}
        for k, p in enumerate(passing):
            key = json.dumps(p["test_outputs"][j])
            votes.setdefault(key, [0, k, p["test_outputs"][j]])[0] += 1
        ranked = sorted(votes.values(), key=lambda v: (-v[0], v[1]))
        attempts.append([{"grid": v[2], "votes": v[0]} for v in ranked[:2]])
    log.update({"seconds": round(time.time() - t0, 1), "n_passing": len(passing),
                "attempts": attempts, "passing_codes": [p["code"] for p in passing[:4]]})
    return log


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--challenges", required=True)
    ap.add_argument("--task-ids", default="", help="comma list or file; default all")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8042")
    ap.add_argument("--model", default="q27")
    ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--repair-width", type=int, default=3)
    ap.add_argument("--stop-after", type=int, default=2)
    ap.add_argument("--think-tokens", type=int, default=8192, help="budget before forced answer")
    ap.add_argument("--answer-tokens", type=int, default=3072, help="forced-answer budget; 0 disables")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--task-seconds", type=float, default=900)
    ap.add_argument("--total-seconds", type=float, default=3600)
    ap.add_argument("--concurrency", type=int, default=8, help="tasks in flight")
    ap.add_argument("--exec-timeout", type=float, default=20)
    ap.add_argument("--request-timeout", type=float, default=7200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tasks = json.loads(Path(args.challenges).read_text())
    ids = sorted(tasks)
    if args.task_ids:
        p = Path(args.task_ids)
        wanted = p.read_text().split() if p.exists() else args.task_ids.split(",")
        ids = [t for t in wanted if t in tasks]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    client = Client(args.base_url, args.model, args.request_timeout, args.temperature)
    start = time.time()
    deadline = start + args.total_seconds
    done = {}
    results_path = out / "tasks.jsonl"
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            rec = json.loads(line)
            done[rec["task_id"]] = rec
    todo = [t for t in ids if t not in done]
    with cf.ThreadPoolExecutor(args.concurrency) as ex, results_path.open("a") as fh:
        futs = {ex.submit(solve_task, t, tasks[t], client, args, deadline): t for t in todo}
        for fut in cf.as_completed(futs):
            rec = fut.result()
            rec["finished_at"] = round(time.time() - start, 1)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            done[rec["task_id"]] = rec
            print(f"[{rec['finished_at']:7.1f}s] {rec['task_id']} passing={rec['n_passing']} "
                  f"tok={rec['prompt_tokens']}/{rec['completion_tokens']} t={rec['seconds']}s", flush=True)
    submission = {}
    for t in ids:
        rec = done.get(t)
        atts = rec["attempts"] if rec else [[] for _ in tasks[t]["test"]]
        submission[t] = [{"attempt_1": (a[0]["grid"] if len(a) > 0 else [[0]]),
                          "attempt_2": (a[1]["grid"] if len(a) > 1 else (a[0]["grid"] if a else [[0]]))}
                         for a in atts]
    (out / "submission.json").write_text(json.dumps(submission))
    summary = {"tasks": len(ids), "finished": len(done), "wall_seconds": round(time.time() - start, 1),
               "prompt_tokens": client.prompt_tokens, "completion_tokens": client.completion_tokens,
               "tasks_with_passing": sum(1 for r in done.values() if r["n_passing"])}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
