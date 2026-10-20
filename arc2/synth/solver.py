"""
Author: Claude Opus 5.5
Date: 12-October-2026
PURPOSE: The program-writing ARC solver (Boss's ask: program synthesis in Johan Land's style, 11-Oct).
    For one task, Qwen thinks, then calls arc_python_executor with a transform(grid); the code runs on
    every training input; the checker's reply (NVIDIA's layout) goes back; repeat until every training
    example passes and the program also runs on the test input(s), or the round / token / clock budget
    is spent. Thinking is capped per round and closed by hand when the cap is hit (budget forcing), so
    a round always ends in code. Prompt and tool schema are NVIDIA's Nemotron-SFT-ARC-AGI-v1 ones
    (as in arc2/codeagent/codeagent_eval.py) so a model fine-tuned on those traces is measured the same
    way. Earlier thinking is dropped from the history (cache hygiene from Son's arc3-speed notes).
    Returns a record with the best program, whether it is verified, its test outputs and its cost.
SRP/DRY check: Pass - the loop only; rendering is qwen_render.py, running code sandbox.py, wording
    feedback.py, transport client.py.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, asdict

from .client import Client, ContextFull, ServerGone
from .feedback import check_run, grid_text, reply_text
from .qwen_render import parse_code, render, split_thinking
from .sandbox import run_transform

SYSTEM = ("You are an expert at solving ARC-AGI (Abstraction and Reasoning Corpus) puzzles.\n"
          "Your goal is to analyze the training examples, identify the transformation rule, and "
          "generate the correct output for the test input.\n\n**Response Format:**\nBefore your tool "
          "call, provide your reasoning in approximately 2 sentences.\nYou MUST call one of the "
          "available tools. Pure reasoning without a tool call will be rejected.\n\n**Strategy:**\n"
          "1. Analyze the training examples to understand the transformation pattern\n"
          "2. Use arc_python_executor to generate your solution")

CONCISE = ("\n\n**Thinking style:**\n"
           "- Be economical. Find the rule, check it against one or two examples, then write the code.\n"
           "- Do not copy grids out cell by cell and do not re-derive a conclusion you already reached; "
           "the checker runs every training example and shows you exactly what differs.\n"
           "- When the checker reports a failure, fix that specific mistake rather than starting over, "
           "unless the rule itself is wrong.")

TOOL = {"type": "function", "function": {
    "name": "arc_python_executor",
    "description": ("Executes Python code to transform grids. Code is tested on all training examples, "
                    "then applied to test input. Use this for algorithmic solutions involving rotations, "
                    "reflections, color mappings, pattern detection, or complex transformations.\n\n"
                    "AVAILABLE LIBRARIES: numpy, scipy\n\nCRITICAL - Avoid Overfitting:\nFind the "
                    "SIMPLEST general pattern - avoid memorizing training-specific details.\nDo NOT use "
                    "case-by-case logic for each example (switch-case on shapes/patterns).\nDo NOT "
                    "hardcode specific grid dimensions or values from training.\nPrefer concise, general "
                    "transformations over complex conditional logic.\n\nReturns pass/fail for each "
                    "training example with detailed metrics and error tracebacks if failed."),
    "parameters": {"type": "object", "required": ["code"], "properties": {"code": {
        "type": "string",
        "description": ("Python code with transform(grid) function in markdown format. REQUIRED: "
                        "```python\\ndef transform(grid: list[list[int]]) -> list[list[int]]: return "
                        "result\\n```. The grid parameter is a 2D list of integers (0-9).")}}}}}

FORCE_CLOSE = ("\n\nI am out of thinking time. I will now write my best transform and call "
               "arc_python_executor.\n</think>\n\n")
NO_CODE_REPLY = "❌ Failed to extract valid content from input"


@dataclass
class SolveConfig:
    effort: str = "xhigh"         # reasoning-effort line in the system turn (xhigh, medium, low)
    max_rounds: int = 6           # checker calls per conversation
    token_cap: int = 60000        # completion tokens per conversation, all rounds together
    think_first: int = 28000      # thinking tokens before the first program
    think_next: int = 10000       # thinking tokens in each later round
    answer_cap: int = 3000        # tokens for the visible answer (the tool call) after thinking
    min_round_tokens: int = 2500  # do not start a round with less than this left
    ctx: int = 65536              # the server's context window (prompt + completion must fit)
    ctx_margin: int = 256         # slack kept free under the context window
    keep_thinking: bool = False   # carry earlier rounds' thinking in the history; off = blanked
                                  # (the template keeps it inside a tool loop, so it is blanked here)
    concise: bool = True          # add the economical-thinking instructions
    per_grid_s: float = 5.0       # sandbox time limit per grid


def user_prompt(task: dict) -> str:
    s = "Please solve this ARC-AGI problem:\n**Allowed Tools:** ['arc_python_executor']\n\n"
    for i, ex in enumerate(task["train"], 1):
        s += f"Train Example {i}:\n\nInput:\n{grid_text(ex['input'])}\n\nOutput:\n{grid_text(ex['output'])}\n\n"
    tests = task["test"]
    if len(tests) == 1:
        return s + f"Test Input:\n{grid_text(tests[0]['input'])}\n\n"
    for j, t in enumerate(tests, 1):
        s += f"Test Input {j}:\n{grid_text(t['input'])}\n\n"
    return s + f"(The same transform will be applied to all {len(tests)} test inputs.)\n\n"


def _room(client: Client, prompt: str, cfg: SolveConfig) -> int:
    """Completion tokens that still fit in the context window after this prompt."""
    return cfg.ctx - client.count_tokens(prompt) - cfg.ctx_margin


def _better(a: dict | None, b: dict) -> bool:
    """Is candidate b better than a? More training examples passed, then higher cell accuracy,
    then a program that also runs on every test input."""
    if a is None:
        return True
    ka = (a["n_pass"], round(a["acc"], 6), a["test_ok"])
    kb = (b["n_pass"], round(b["acc"], 6), b["test_ok"])
    return kb > ka


def solve(task: dict, client: Client, cfg: SolveConfig, seed: int = 0, deadline: float | None = None,
          sandbox_python: str | None = None, task_id: str = "") -> dict:
    deadline = deadline or (time.time() + 10 ** 7)
    system = SYSTEM + (CONCISE if cfg.concise else "")
    train, tests = task["train"], task["test"]
    grids = [ex["input"] for ex in train] + [t["input"] for t in tests]
    msgs = [{"role": "user", "content": user_prompt(task)}]
    rec = {"task": task_id, "seed": seed, "config": asdict(cfg), "rounds": 0, "tokens": 0, "verified": False,
           "status": "started", "forced_rounds": 0, "no_code_rounds": 0, "log": [], "best": None}
    t0 = time.time()
    try:
        for rnd in range(1, cfg.max_rounds + 1):
            left = cfg.token_cap - rec["tokens"]
            if left < cfg.min_round_tokens:
                rec["status"] = "token_cap"
                break
            if time.time() > deadline - 30:
                rec["status"] = "deadline"
                break
            think = min(cfg.think_first if rnd == 1 else cfg.think_next, left - cfg.answer_cap)
            prompt = render(system, msgs, tools=[TOOL], effort=cfg.effort, keep_thinking=cfg.keep_thinking)
            room = _room(client, prompt, cfg)
            if room < cfg.min_round_tokens + 2 * cfg.answer_cap:
                rec["status"] = "context"
                break
            # Reserve two answers' room: the first call may spend its own on thinking, and the forced
            # close then still needs one to write the code.
            think = min(think, room - 2 * cfg.answer_cap)
            text, fin, n1 = client.complete(prompt, think + cfg.answer_cap, seed=seed * 1000 + rnd,
                                            deadline=deadline)
            rec["tokens"] += n1
            reasoning, answer, closed = split_thinking(text)
            forced = False
            if not closed and "<tool_call>" in reasoning and "</tool_call>" in reasoning:
                # The model called the tool without closing its thinking first: use that call.
                reasoning, answer = reasoning.split("<tool_call>", 1)
                answer, closed = "<tool_call>" + answer, True
            if not closed:
                # Thinking ran into the cap (or stopped without closing): close it by hand and ask for code.
                forced = True
                rec["forced_rounds"] += 1
                more, fin, n2 = client.complete(prompt + text + FORCE_CLOSE,
                                                max(64, min(cfg.answer_cap, room - n1 - 64)),
                                                seed=seed * 1000 + rnd, deadline=deadline)
                rec["tokens"] += n2
                answer = more.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
            code, _calls = parse_code(answer)
            rec["rounds"] = rnd
            entry = {"round": rnd, "tokens": rec["tokens"], "forced": forced, "finish": fin}
            if code is None:
                rec["no_code_rounds"] += 1
                reply = NO_CODE_REPLY
                entry["n_pass"] = None
            else:
                chk = check_run(run_transform(code, grids, python=sandbox_python, per_grid_s=cfg.per_grid_s),
                                train, len(tests))
                reply = reply_text(chk)
                test_ok = chk["ran"] and all(g is not None for g in chk["test_outputs"])
                cand = {"round": rnd, "code": code, "n_pass": chk["n_pass"], "n_train": len(train),
                        "acc": chk["mean_cell_accuracy"], "test_ok": test_ok, "forced": forced,
                        "test_outputs": chk["test_outputs"]}
                entry.update(n_pass=chk["n_pass"], acc=round(chk["mean_cell_accuracy"], 4), test_ok=test_ok,
                             error=None if chk["ran"] else chk["error"][:200])
                if _better(rec["best"], cand):
                    rec["best"] = cand
                if chk["n_pass"] == len(train) and test_ok:
                    rec["verified"] = True
                    rec["status"] = "verified"
                    rec["log"].append(entry)
                    break
            rec["log"].append(entry)
            # Earlier thinking is blanked: the code and the checker's reply carry what the next round
            # needs, and the history stays short (no context overflow, cheap re-reads).
            msgs.append({"role": "assistant", "content": answer,
                         "reasoning": reasoning if cfg.keep_thinking else ""})
            msgs.append({"role": "tool", "content": reply})
        else:
            rec["status"] = "rounds"
    except ServerGone as e:
        rec["status"], rec["error"] = "server_gone", str(e)[:300]
    except ContextFull as e:
        rec["status"], rec["error"] = "context", str(e)[:300]
    except TimeoutError as e:
        rec["status"], rec["error"] = "deadline", str(e)[:300]
    except Exception as e:  # noqa: BLE001 - one task's failure must never stop the run
        rec["status"], rec["error"] = "error", f"{type(e).__name__}: {e}"[:300]
    rec["seconds"] = round(time.time() - t0, 1)
    return rec
