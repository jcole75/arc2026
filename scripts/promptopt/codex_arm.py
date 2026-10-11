#!/usr/bin/env python3
"""Prompt-variant arm on the Codex CLI (gpt-6.1-sol, low effort) with tools disabled: a cheap proxy for prompt
optimization of the Kaggle 27B direct prompt (production = chain over a task's test inputs + one same-conversation
second guess per answered output).

Per task: turn 1 = the variant's first prompt for test input 0; each further test input is a resumed turn in the same
thread (production --chain-tests); after each answered output an optional second-guess turn runs in a FORK of the
thread (production's follow-up does not enter the chain history). Every turn's usage is recorded; a turn whose events
show any tool call is flagged (tools are disabled; the flag is a guard, the solution files are never offered).

usage: codex_arm.py --variants V.json --variant NAME --tasks ids.json --out DIR [--second-guess] [--concurrency 6]
"""
import argparse, json, os, re, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import direct_arm as DA  # noqa: E402  (fmt, _build_prompt, parse_grid, parse_joint)

ap = argparse.ArgumentParser()
ap.add_argument("--variants", required=True); ap.add_argument("--variant", required=True)
ap.add_argument("--tasks", required=True, help="JSON list of task ids (all test inputs of each are chained)")
ap.add_argument("--split", default="evaluation"); ap.add_argument("--out", required=True)
ap.add_argument("--second-guess", action="store_true"); ap.add_argument("--concurrency", type=int, default=6)
ap.add_argument("--model", default="gpt-6.1-sol"); ap.add_argument("--effort", default="low")
ap.add_argument("--timeout", type=int, default=1800)
ap.add_argument("--codex-home", default=os.environ.get("PROMPTOPT_CODEX_HOME", ""))
args = ap.parse_args()

V = json.load(open(args.variants))[args.variant]
TEMPLATE = (ROOT / V.get("template_file", "notebooks/lab_prompts/kaggle.txt")).read_text() if "template" not in V else V["template"]
EXTRA = V.get("extra", "")
PREAMBLE = V.get("preamble", "")  # inserted before --Training Examples--
SG_GATE = V.get("sg_gate", "")  # regex: when the first answer matches it, skip the second guess (confidence gate)
CHAIN = V.get("chain", "Now apply the same transformation to this new test input.\n\n--Test Input--\n{test_input}\n--End of Test Input--\n\nYour response:")
SECOND = V.get("second", DA.SECOND_GUESS)
DA.GRID_FORMAT = V.get("grid_format", "json")
if DA.GRID_FORMAT == "compact":  # JSON without spaces: 2 o200k tokens per cell instead of 3, one token per cell digit
    DA.GRID_FORMAT = "json"
    DA.fmt = lambda grid: json.dumps(grid, separators=(",", ":"))
CH = json.load(open(ROOT / f"data/arc-agi-2_{args.split}_challenges.json"))
SOL = json.load(open(ROOT / f"data/arc-agi-2_{args.split}_solutions.json"))
OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
REC = OUT / "records.jsonl"; LOCK = threading.Lock()
WORK = OUT / "cwd"; WORK.mkdir(exist_ok=True)  # empty working dir

FLAGS = ["-m", args.model, "-c", f"model_reasoning_effort={args.effort}", "--ignore-user-config", "--skip-git-repo-check",
         "--json"]
for f in ("shell_tool", "browser_use", "browser_use_external", "in_app_browser", "image_generation", "apps",
          "skill_search", "sleep_tool", "code_mode_host", "computer_use"):
    FLAGS += ["--disable", f]
ENV = dict(os.environ)
if args.codex_home:
    ENV["CODEX_HOME"] = args.codex_home


def first_prompt(task, j):
    p = DA._build_prompt(TEMPLATE, task, j)
    if PREAMBLE:
        p = p.replace("--Training Examples--", PREAMBLE.strip() + "\n\n--Training Examples--", 1)
    if EXTRA:
        p = p.replace("Your response:", EXTRA.strip() + "\n\nYour response:") if "Your response:" in p else p + "\n\n" + EXTRA
    return p


def codex(sub, prompt):
    """Run one codex turn; returns dict(thread, text, usage, tools, error, seconds)."""
    cmd = (["codex", "exec"] + sub[:1] + FLAGS + sub[1:] + (["-"] if prompt is not None else []) if sub
           else ["codex", "exec"] + FLAGS + ["--sandbox", "read-only", "-"])
    t = time.time()
    r = {"thread": None, "text": "", "usage": {}, "tools": [], "error": None}
    try:
        io = {"input": prompt} if prompt is not None else {"stdin": subprocess.DEVNULL}
        p = subprocess.run(cmd, **io, capture_output=True, text=True, timeout=args.timeout, cwd=WORK, env=ENV)
        msgs = []
        for line in p.stdout.splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            ty = e.get("type")
            if ty == "thread.started":
                r["thread"] = e.get("thread_id")
            elif ty == "item.completed":
                it = e.get("item") or {}
                if it.get("type") == "agent_message":
                    msgs.append(it.get("text") or "")
                elif it.get("type") not in ("reasoning", "error"):
                    r["tools"].append(it.get("type"))
            elif ty == "turn.completed":
                r["usage"] = e.get("usage") or {}
            elif ty in ("turn.failed", "error"):
                r["error"] = json.dumps(e)[:300]
        r["text"] = msgs[-1] if msgs else ""
        if p.returncode and not r["error"]:
            r["error"] = f"rc={p.returncode} {p.stderr[-300:]}"
    except subprocess.TimeoutExpired:
        r["error"] = "timeout"
    r["seconds"] = round(time.time() - t, 1)
    return r


def log(rec):
    with LOCK, open(REC, "a") as fh:
        fh.write(json.dumps(rec) + "\n")


def run_task(tid):
    task, sol = CH[tid], SOL[tid]
    if V.get("joint") and len(task["test"]) > 1:  # one request for all test inputs (production --joint-tests)
        idx = tuple(range(len(task["test"])))
        p = DA.build_joint_prompt(TEMPLATE, task, idx)
        if PREAMBLE:
            p = p.replace("--Training Examples--", PREAMBLE.strip() + "\n\n--Training Examples--", 1)
        if EXTRA:
            p = p.replace("Your response:", EXTRA.strip() + "\n\nYour response:")
        r = codex(None, p)
        grids = DA.parse_joint(r["text"], len(idx))
        for j, g in zip(idx, grids):
            log({"variant": args.variant, "task": tid, "test_index": j, "kind": "first" if j == 0 else "joint",
                 "thread": r["thread"], "snap": None, "grid": g, "correct": g == sol[j],
                 "usage": r["usage"] if j == 0 else {}, "tools": r["tools"], "error": r["error"],
                 "seconds": r["seconds"], "text_tail": r["text"][-400:], "text_chars": len(r["text"])})
        return
    thread = None
    for j in range(len(task["test"])):
        if thread is None:
            r = codex(None, first_prompt(task, j)); kind = "first"
        else:
            r = codex(["resume", thread], CHAIN.format(test_input=DA.fmt(task["test"][j]["input"]))); kind = "chain"
        thread = thread or r["thread"]
        g = DA.parse_grid(r["text"])
        snap = codex(["fork", thread], None)["thread"] if thread and g is not None else None
        rec = {"variant": args.variant, "task": tid, "test_index": j, "kind": kind, "thread": thread, "snap": snap, "grid": g, "correct": g == sol[j],
               "usage": r["usage"], "tools": r["tools"], "error": r["error"], "seconds": r["seconds"],
               "text_tail": r["text"][-400:], "text_chars": len(r["text"])}
        log(rec)
        if r["error"] and thread is None:
            return
        if SG_GATE and re.search(SG_GATE, r["text"], re.I):
            log({"variant": args.variant, "task": tid, "test_index": j, "kind": "second", "grid": None, "correct": False,
                 "first_correct": g == sol[j], "same_as_first": True, "gated": True, "usage": {}, "tools": [],
                 "error": None, "seconds": 0})
            continue
        if args.second_guess and g is not None and snap:
            f = codex(["fork", snap], SECOND)
            g2 = DA.parse_grid(f["text"])
            log({"variant": args.variant, "task": tid, "test_index": j, "kind": "second", "grid": g2,
                 "correct": g2 == sol[j], "first_correct": g == sol[j], "same_as_first": g2 == g, "usage": f["usage"],
                 "tools": f["tools"], "error": f["error"], "seconds": f["seconds"], "text_tail": f["text"][-400:]})


tids = json.load(open(args.tasks))
done = set()
if REC.exists():
    done = {r["task"] for r in map(json.loads, open(REC)) if r["kind"] != "second"}
todo = [t for t in tids if t not in done]
print(f"{args.variant}: {len(todo)} tasks to run ({len(done)} done)", flush=True)
with ThreadPoolExecutor(args.concurrency) as ex:
    list(ex.map(run_task, todo))
print("DONE", flush=True)
