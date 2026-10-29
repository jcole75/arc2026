#!/usr/bin/env python3
"""Direct-prompt ARC arm against an OpenAI-compatible server (ARC Prize baseline).

Prompt = ARC Prize's system_prompt.txt template with training pairs rendered as "--Example i--" /
"INPUT:" / "OUTPUT:" JSON grids and the test input as JSON. One chat request per (task, test input,
attempt) with the template's reasoning_effort set via chat_template_kwargs; the answer is the last JSON
grid in the reply content. Writes submission.json (attempt_1/attempt_2 per test input) and records.jsonl
with usage and finish_reason per request. Nothing here reads solutions.

Usage: direct_arm.py --challenges c.json --out dir --base-url http://127.0.0.1:8042 --model ID
       [--effort xhigh] [--max-tokens 65536] [--attempts 1] [--concurrency 8] [--template system_prompt.txt]
       [--repair-on-eos]  # one <=4096-token answer continuation for stop/no-grid responses
       [--augment rot90] [--color-perm SEED]  # prompts in this frame; saved grids inverted
"""
import argparse, gzip, hashlib
import collections
import http.client
import json
import random
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def atomic_json(path, value):
    """One writer under the caller's lock; readers always see a complete bank."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value) + "\n")
    temporary.replace(path)


def valid_grid(g):
    """The one grid predicate for parsing and banking: rectangular, 1..30 rows and columns, ints 0..9."""
    return (isinstance(g, list) and 1 <= len(g) <= 30 and isinstance(g[0], list) and 1 <= len(g[0]) <= 30
            and all(isinstance(r, list) and len(r) == len(g[0])
                    and all(type(v) is int and 0 <= v <= 9 for v in r) for r in g))


def grid_answer_tokens(h=30, w=30):
    """Conservative answer allowance for an h x w grid without a tokenizer: one token per character of the grid
    written one JSON row per line, plus 256 for a short lead-in and the end of turn. Measured on the Flash-Next
    tokenizer (10-28): a 30x30 grid is 2,700 tokens as json.dumps, 2,763 one row per line, 1,801 compact; the
    client's chars/2 estimate (1,380) undercounts grids, so it is not used here."""
    return len("[\n" + ",\n".join(json.dumps([9] * w) for _ in range(h)) + "\n]") + 256


ANSWER_FLOOR = grid_answer_tokens()  # 3,018: every forced/answer allowance fits a 30x30 grid
RESUME_SCHEMA = "arc2-direct-resume-v2"  # v2: a missing answer is null internally (v1: [[0]])
DEADLINE_MARGIN = 30.0  # seconds held back from --hard-deadline-seconds for banking and publication
FORCE_PREFILL_SECONDS = 60.0  # a forced answer re-reads its whole prompt (no prefix cache assumed)


def blank(g):
    """No answer in this slot. Internally a missing answer is None; [[0]] only stands for one in the published
    submission.json (a real [[0]] answer is a valid grid and is kept)."""
    return not valid_grid(g)


def submission_view(sub):
    """The published submission format: every slot a valid grid, a missing answer as [[0]]."""
    return {t: [{k: (g if valid_grid(g) else [[0]]) for k, g in row.items()} for row in rows] for t, rows in sub.items()}


class DeadlineRefused(RuntimeError):
    """A request that cannot finish before --hard-deadline-seconds was not sent (or was cut at the deadline)."""


def assign_affinity(path, tasks, n):
    """--dp-affinity: task -> data-parallel rank, balanced round-robin by task order. The assignment is persisted
    at `path`, and a restart keeps every saved rank (tasks new to this run go to the least-loaded rank)."""
    ranks = {}
    try:
        saved = json.loads(Path(path).read_text())
        if saved.get("n") == n:
            ranks = {str(t): int(r) for t, r in saved.get("ranks", {}).items() if 0 <= int(r) < n}
    except (OSError, ValueError, AttributeError, TypeError):
        pass
    load = collections.Counter(ranks.values())
    for t in tasks:
        if t not in ranks:
            r = min(range(n), key=lambda x: (load[x], x))
            ranks[t] = r
            load[r] += 1
    atomic_json(path, {"n": n, "ranks": ranks})
    return ranks

FALLBACK_TEMPLATE = (
    "You are participating in a puzzle solving competition. You are an expert at solving puzzles.\n\n"
    "Below is a list of input and output pairs with a pattern. Your goal is to identify the pattern or "
    "transformation in the training examples that maps the input to the output, then apply that pattern "
    "to the test input to give a final output.\n\nRespond in the format of the training output examples\n\n"
    "--Training Examples--\n{training_examples}\n--End of Training Examples--\n\n--Test Input--\n{test_input}\n--End of Test Input--\n\n"
    "Your response:"
)


GRID_FORMAT = "json"  # set from --grid-format; "digits" renders rows of digits, one row per line (1 token per cell vs 3)

AUGMENTS = ("none", "rot90", "rot180", "rot270", "flip_h", "flip_v", "transpose")
INVERSE_AUGMENT = {name: name for name in AUGMENTS} | {"rot90": "rot270", "rot270": "rot90"}


def transform_grid(grid, augment):
    """Rotations are counterclockwise; flip_h is left/right and flip_v is top/bottom."""
    if grid is None:
        return None
    if augment == "none":
        return [list(row) for row in grid]
    if augment == "rot90":
        return [list(column) for column in zip(*grid)][::-1]
    if augment == "rot180":
        return [row[::-1] for row in grid[::-1]]
    if augment == "rot270":
        return [list(column) for column in zip(*grid[::-1])]
    if augment == "flip_h":
        return [row[::-1] for row in grid]
    if augment == "flip_v":
        return [list(row) for row in grid[::-1]]
    if augment == "transpose":
        return [list(column) for column in zip(*grid)]
    raise ValueError("Unknown augmentation: " + augment)


class GridFrame:
    """One deterministic spatial/color frame for the entire conversation and run."""

    def __init__(self, augment="none", color_seed=None):
        if augment not in AUGMENTS:
            raise ValueError("Unknown augmentation: " + augment)
        self.augment, self.color_seed = augment, color_seed
        palette = list(range(1, 10))
        if color_seed is not None:
            random.Random(color_seed).shuffle(palette)
        self.colors = dict(enumerate([0] + palette))
        self.inverse_colors = {value: key for key, value in self.colors.items()}

    def forward(self, grid):
        colored = [[self.colors.get(cell, cell) for cell in row] for row in grid]
        return transform_grid(colored, self.augment)

    def inverse(self, grid):
        if grid is None:
            return None
        original = transform_grid(grid, INVERSE_AUGMENT[self.augment])
        return [[self.inverse_colors.get(cell, cell) for cell in row] for row in original]

    def task(self, task):
        return {**task,
                "train": [{**pair, "input": self.forward(pair["input"]), "output": self.forward(pair["output"])}
                          for pair in task["train"]],
                "test": [{**pair, "input": self.forward(pair["input"])} for pair in task["test"]]}

    def metadata(self):
        return {"augment": self.augment, "color_perm_seed": self.color_seed,
                "color_perm": [self.colors[i] for i in range(10)]}

    def record(self, rec, raw_grid, raw_grid2=None):
        """Leave model-frame variables intact for history; only artifact candidates are inverted."""
        grid = ({j: self.inverse(g) for j, g in raw_grid.items()} if isinstance(raw_grid, dict)
                else self.inverse(raw_grid))
        rec.update(raw_grid=raw_grid, grid=grid)
        if raw_grid2 is not None:
            rec.update(raw_grid_2=raw_grid2, grid_2=self.inverse(raw_grid2))
        return grid


def fmt(grid):
    return "\n".join("".join(map(str, r)) for r in grid) if GRID_FORMAT == "digits" else json.dumps(grid)


EXTRA_INSTRUCTION = ""  # set from --extra-instruction
SAMPLING = {}  # set from --temperature/--top-p/--top-k/--min-p/--presence-penalty/--repetition-penalty


def build_prompt(template, task, test_index):
    if EXTRA_INSTRUCTION:
        p = _build_prompt(template, task, test_index)
        return p.replace("Your response:", EXTRA_INSTRUCTION.strip() + "\n\nYour response:") if "Your response:" in p else p + "\n\n" + EXTRA_INSTRUCTION
    return _build_prompt(template, task, test_index)


def _build_prompt(template, task, test_index):
    ex = "".join(f"--Example {i}-- \n\n INPUT: \n\n{fmt(p['input'])}\n\nOUTPUT: \n\n{fmt(p['output'])}\n\n"
                 for i, p in enumerate(task["train"]))
    return template.format(training_examples=ex, test_input=fmt(task["test"][test_index]["input"]))


def build_joint_prompt(template, task, test_indices):
    """One prompt for several test inputs of the same task: the rule is derived once and applied to each input."""
    n = len(test_indices)
    ex = "".join(f"--Example {i}-- \n\n INPUT: \n\n{fmt(p['input'])}\n\nOUTPUT: \n\n{fmt(p['output'])}\n\n"
                 for i, p in enumerate(task["train"]))
    tests = "\n\n".join(f"Test Input {k + 1}:\n{fmt(task['test'][j]['input'])}" for k, j in enumerate(test_indices))
    prompt = template.format(training_examples=ex, test_input=tests)
    instruction = (f"There are {n} test inputs. The same transformation applies to all of them. Give the output grid for "
                   f"each test input in order, each on its own after a line 'Test Output k:' (k = 1..{n}).\n\n")
    return prompt.replace("Your response:", instruction + "Your response:") if "Your response:" in prompt else prompt + "\n\n" + instruction


RULE_REQUEST = ("After the output grid, write a line 'Rule:' followed by a short explanation (at most 6 sentences, no grids) "
                "of the transformation, precise enough that another solver can apply it to a different test input of "
                "this same puzzle.\n\n")
RULE_HINT = ("A solver who studied this puzzle described the transformation as follows. It may contain mistakes, so check "
             "it against the training examples before using it.\nRule: {rule}\n\n")

SECOND_GUESS = ("Suppose your answer above is wrong. Re-examine the training examples and find a different "
                "interpretation of the transformation that is also consistent with all of them (for example one "
                "you considered and rejected). Apply that alternative to the test input and give a second output "
                "grid that differs from your first answer. Be brief. End with only the grid.")

# --tail-resume with --tail-force-tokens: closes a resumed output's thinking at its limit (the end phrase of the server's
# --reasoning-config, so a forced answer reads the same whether the server or the client forced it)
FORCE_ANSWER = "\n\nI must stop thinking now and give my final answer.\n</think>\n\n"
NOGRID_WAIT = "\n\nWait,"  # --nogrid-resume (farm port, Lattice 28-Oct): appended to a no-grid reply's reasoning

# 10-21 near-miss analysis: 18-19% of eval120 outputs are same-shape answers with <=5% wrong cells on every stack, so the
# follow-up turn is spent on execution checking instead of an alternative hypothesis (--self-check replaces SECOND_GUESS).
SELF_CHECK = ("Before your answer is final, verify your rule on training Example {k}. Starting from its INPUT grid, "
              "apply your rule step by step and write out the grid it produces. Compare that grid cell by cell with the "
              "given OUTPUT of Example {k}. If every cell matches, re-check your test output for execution slips "
              "(dimensions, off-by-one shifts, colours, counts) and give the final test output grid. If any cell differs, "
              "your rule or its execution is wrong: find the correction, re-derive the test output with it, and give the "
              "corrected grid. Be brief. End with only the final test output grid.")


def self_check_prompt(task):
    """SELF_CHECK on the training example with the most output cells (the most constraining check)."""
    k = max(range(len(task["train"])), key=lambda i: len(task["train"][i]["output"]) * len(task["train"][i]["output"][0]))
    return SELF_CHECK.format(k=k + 1)


TWO_ANSWERS = ("Before answering, find two different hypotheses for the transformation that are consistent with all "
               "training examples, and check each against every example. Then give two output grids for the test input: "
               "'Answer 1:' followed by the grid for the most likely hypothesis, and 'Answer 2:' followed by the grid for "
               "the best alternative, which must differ from Answer 1.")


def parse_two(text):
    """(Answer 1 grid, Answer 2 grid) from a --two-answers response; falls back to the last two distinct grids."""
    text = text or ""
    m1 = [m.end() for m in re.finditer(r"answer\s*1\s*[:\-]", text, re.I)]
    m2 = [m.end() for m in re.finditer(r"answer\s*2\s*[:\-]", text, re.I)]
    if m1 and m2 and m2[-1] > m1[-1]:
        g1, g2 = parse_first_grid(text[m1[-1]:m2[-1]]), parse_first_grid(text[m2[-1]:])
        if g1 is not None:
            return g1, g2
    grids = []
    for g in all_grids(text):
        if g in grids:
            grids.remove(g)
        grids.append(g)
    if len(grids) >= 2:
        return grids[-2], grids[-1]
    return (grids[-1] if grids else None), None


def with_before_response(prompt, text):
    return prompt.replace("Your response:", text + "Your response:") if "Your response:" in prompt else prompt + "\n\n" + text


def hinted_prompt(prompt, rule):
    """Use the existing rule-transfer wording for an external task-level hint."""
    if not isinstance(rule, str) or len(rule.strip()) < 40 or any(
            token in rule for token in ("```", "def transform(", "<think>", "</think>", "<|im_start|>", "<|im_end|>")):
        raise ValueError("Hint must be a standalone explanation without code/chat markup")
    return with_before_response(prompt, RULE_HINT.format(rule=rule.strip()))


def extract_rule(content):
    m = re.search(r"Rule:\s*(.+)", content or "", re.S)
    if not m:
        return None
    rule = re.sub(r"\[\s*\[[\d,\s\[\]]*\]\s*\]", "", m.group(1)).strip()
    return rule[:2000] or None


def parse_joint(text, n):
    """Grids for n test outputs: after 'Test Output k' labels when present, else the last n grids in order."""
    text = text or ""
    labelled = []
    for k in range(1, n + 1):
        m = list(re.finditer(rf"Test Output\s*{k}\b", text))
        if not m:
            labelled = None
            break
        start = m[-1].end()
        nxt = re.search(rf"Test Output\s*{k + 1}\b", text[start:]) if k < n else None
        labelled.append(parse_first_grid(text[start:start + nxt.start()] if nxt else text[start:]))
    if labelled and all(g is not None for g in labelled):
        return labelled
    if labelled:  # some labels found but not all parsed: keep what parsed
        return labelled
    grids = all_grids(text)
    return grids[-n:] if len(grids) >= n else [None] * n


def digit_blocks(text):
    """Blocks of >=1 consecutive lines made only of digits, all the same length (digit-row grids)."""
    out, cur = [], []
    for line in (text or "").splitlines() + [""]:
        t = line.strip().strip("`")
        if t.isdigit() and (not cur or len(t) == len(cur[0])):
            cur.append(t)
            continue
        if cur and valid_grid(g := [[int(c) for c in r] for r in cur]):
            out.append(g)
        cur = [t] if t.isdigit() else []
    return out


GRID_RE = re.compile(r"\[\s*\[[\d,\s\[\]]*\]\s*\]")


def json_grids(text):
    """Valid grids written as JSON in the text, in order. A bracket run that is not one JSON value (grids separated
    only by whitespace, e.g. "[[1]]\n[[2]]") is split at each "[[" instead of being dropped whole."""
    out = []
    for m in GRID_RE.finditer(text or ""):
        try:
            found = [json.loads(m.group(0))]
        except ValueError:
            found, s, i = [], m.group(0), 0
            dec = json.JSONDecoder()
            while (i := s.find("[", i)) >= 0:
                try:
                    g, end = dec.raw_decode(s, i)
                except ValueError:
                    i += 1
                    continue
                found.append(g)
                i = end
        out += [g for g in found if valid_grid(g)]
    return out


def all_grids(text):
    if GRID_FORMAT == "digits":
        blocks = digit_blocks(text)
        if blocks:
            return blocks
    return json_grids(text)


def parse_first_grid(text):
    grids = all_grids(text)
    return grids[0] if grids else None


PROGRAM_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)
PROGRAM_HARNESS = r"""
import json, sys, resource
resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
data = json.loads(sys.stdin.read())
ns = {"__name__": "arc_program"}
exec(compile(data["code"], "<program>", "exec"), ns)
f = ns["transform"]
def norm(g):
    try:
        import numpy as _np
        if isinstance(g, _np.ndarray):
            g = g.tolist()
    except Exception:
        pass
    return [[int(v) for v in row] for row in g]
res = {"train": [], "test": None, "got": []}
for pair in data["train"]:
    try:
        g = norm(f([row[:] for row in pair["input"]]))
        res["train"].append(g == pair["output"])
        res["got"].append(None if g == pair["output"] else g)
    except Exception as exc:
        res["train"].append(False)
        res["got"].append("error: " + repr(exc)[:160])
try:
    res["test"] = norm(f([row[:] for row in data["test"]]))
except Exception as exc:
    res["test_error"] = repr(exc)[:200]
print(json.dumps(res))
"""


def run_program(text, task, test_input, timeout=10.0):
    """(info, test_grid): run the reply's last transform(grid) program on the task's training pairs and test input.
    info = {found, train_pass, train_n, error}; test_grid is None unless the program produced a rectangular int grid."""
    import subprocess
    blocks = [b for b in PROGRAM_RE.findall(text or "") if "def transform" in b]
    if not blocks:
        return {"found": False}, None
    payload = json.dumps({"code": blocks[-1], "train": task["train"], "test": test_input})
    try:
        p = subprocess.run([sys.executable, "-I", "-c", PROGRAM_HARNESS], input=payload, capture_output=True,
                           text=True, timeout=timeout)
        res = json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else {}
    except Exception as exc:  # noqa: BLE001 - timeouts, crashes, bad JSON: a failed program, not a failed request
        return {"found": True, "error": repr(exc)[:200]}, None
    train = res.get("train") or []
    g = res.get("test")
    ok_grid = valid_grid(g)
    info = {"found": True, "train_pass": sum(1 for x in train if x), "train_n": len(train),
            **({"error": (p.stderr or res.get("test_error") or "")[-200:]} if not ok_grid else {})}
    info["_got"] = res.get("got") or []  # popped before the record is written
    return info, (g if ok_grid else None)


def apply_program(args, task, test_input, content, grid, rec):
    """--program: (grid, grid2) after checking the reply's program on the training pairs (see --program)."""
    info, pg = run_program(content, task, test_input, args.program_timeout)
    info.pop("_got", None)
    rec["program"] = info
    verified = info.get("found") and info.get("train_n") and info.get("train_pass") == info.get("train_n") and pg
    if verified:
        rec["program"]["verified"] = True
        return pg, (grid if grid != pg else None)
    if grid is None and pg is not None:  # no grid in the reply: the unverified program's output is still an answer
        return pg, None
    return grid, (pg if pg is not None and pg != grid else None)


def parse_grid(text):
    """Last well-formed 2D integer grid in the text (JSON list of lists, or digit rows with --grid-format digits)."""
    if GRID_FORMAT == "digits":
        blocks = digit_blocks(text)
        if blocks:
            return blocks[-1]
    grids = json_grids(text)
    return grids[-1] if grids else None


def deepconf_summary(lp, window=2048, block=1024):
    """DeepConf token confidence c_i = -mean(top-k logprobs); returns trace-level summaries and a block series."""
    toks = (lp or {}).get("content") or []
    conf = []
    for e in toks:
        top = [x.get("logprob", 0.0) for x in (e.get("top_logprobs") or [])]
        conf.append(-sum(top) / len(top) if top else 0.0)
    n = len(conf)
    if not n:
        return {"tokens": 0}
    cs = [0.0]
    for v in conf:
        cs.append(cs[-1] + v)
    w = min(window, n)
    groups = sorted((cs[i + w] - cs[i]) / w for i in range(0, n - w + 1))
    k = max(1, len(groups) // 10)
    return {"tokens": n, "mean": round(cs[-1] / n, 4), "tail": round((cs[n] - cs[n - w]) / w, 4),
            "lowest_group": round(groups[0], 4), "bottom10": round(sum(groups[:k]) / k, 4),
            "blocks": [round((cs[min(i + block, n)] - cs[i]) / (min(i + block, n) - i), 3) for i in range(0, n, block)]}


def nvarc_top_grids(path):
    """(task, test_index) -> NVARC's top grid, as the direct_first merge picks it (first valid non-[[0]] attempt;
    [[0]] is NVARC's own missing-answer placeholder in its submission file)."""
    def valid(g):
        return valid_grid(g) and g != [[0]]
    top = {}
    for t, rows in json.load(open(path)).items():
        for j, row in enumerate(rows if isinstance(rows, list) else []):
            grids = [row.get(k) for k in ("attempt_1", "attempt_2")] if isinstance(row, dict) else []
            grids = [g for g in grids if valid(g)]
            if grids:
                top[(t, j)] = grids[0]
    return top


def main():
    t_start = time.time()  # --hard-deadline-seconds and --deadline-seconds count from client start
    ap = argparse.ArgumentParser()
    ap.add_argument("--challenges", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8042")
    ap.add_argument("--model", required=True)
    ap.add_argument("--effort", default="xhigh")
    ap.add_argument("--augment", choices=AUGMENTS, default="none",
                    help="transform all shown grids; invert saved candidates (rotations counterclockwise)")
    ap.add_argument("--color-perm", type=int, metavar="SEED",
                    help="seeded permutation of colors 1..9, with 0 fixed; invert saved candidates")
    ap.add_argument("--repair-on-eos", action="store_true",
                    help="one answer continuation after finish=stop with no parsed grid; closes saved thinking")
    ap.add_argument("--repair-max-tokens", type=int, default=4096)
    ap.add_argument("--repair-tokenizer", help="local tokenizer directory for completions API fallback")
    ap.add_argument("--max-tokens", type=int, default=65536)
    ap.add_argument("--attempts", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--template", default=None)
    ap.add_argument("--temperature", type=float, default=None,
                    help="override the model's generation-config temperature (Tufa's Duck harness uses 0.6)")
    # sampling sweep (farm 10-28): sent on every request path with the temperature; unset = the model's generation config.
    # Penalties and top_k > 64 read logits outside the top-k gather plugin (ARC2_FNX_LOGITS_TOPK): only valid with it off.
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--min-p", type=float, default=None)
    ap.add_argument("--presence-penalty", type=float, default=None)
    ap.add_argument("--repetition-penalty", type=float, default=None)
    ap.add_argument("--deadline-seconds", type=int, default=0, help="stop launching new requests after this")
    ap.add_argument("--targets", default=None, help="JSON list of [task_id, test_index]; default = every test input")
    ap.add_argument("--hard-deadline-seconds", type=int, default=0,
                    help="wall clock (seconds from client start) by which every request has ended: each request gets "
                         "a token cap it can decode in the time left (--stream-tokens-per-second, else "
                         "--tail-tokens-per-second, minus a 30 s margin), streams are cut at the deadline, and work "
                         "that cannot get --tail-min-tokens is not launched; with --stream-tokens-per-second, launches "
                         "that could not reach --min-useful-tokens are skipped")
    ap.add_argument("--stream-tokens-per-second", type=float, default=0.0, help="measured per-stream decode rate (L4x4 c8: ~30)")
    ap.add_argument("--seed-base", type=int, default=20260910, help="request seed = seed-base + attempt index")
    ap.add_argument("--thinking-budget", type=int, default=0,
                    help="vLLM thinking_token_budget (server needs --reasoning-config): force the end of thinking after N tokens")
    ap.add_argument("--top-logprobs", type=int, default=0,
                    help="request K top logprobs per token and store DeepConf confidence summaries (arXiv 2508.15260)")
    ap.add_argument("--save-traces", action="store_true",
                    help="write prompt, reasoning and answer per attempt to OUT/traces/*.json.gz (draft-head training data)")
    ap.add_argument("--resume", action="store_true",
                    help="checkpoint identity-frame, one-attempt chains and pending second guesses across server restarts")
    ap.add_argument("--joint-tests", action="store_true",
                    help="one request per task for all its selected test inputs (rule derived once); single-test tasks unchanged")
    ap.add_argument("--chain-tests", action="store_true",
                    help="multi-input tasks: solve test 1 normally, then ask for each further test input in the same "
                         "conversation (earlier reasoning kept via the chat template), one request per output")
    ap.add_argument("--extra-instruction", default="",
                    help="text inserted before 'Your response:' in every prompt (e.g. a conciseness instruction, OPSDC's teacher prompt)")
    ap.add_argument("--context-tokens", type=int, default=262144, help="server max-model-len (chained requests must fit)")
    ap.add_argument("--chain-max-tokens", type=int, default=131072,
                    help="cap for chained follow-up requests, whose ~90k-token history counts against the server context")
    ap.add_argument("--second-guess", action="store_true",
                    help="after each answered output (finish=stop), ask in the same conversation for a different "
                         "interpretation and put that grid in attempt_2 (eval120 replay: 10 new solves of 97 wrong, "
                         "~130k follow-up tokens per new solve); requires --attempts 1")
    ap.add_argument("--second-guess-max-tokens", type=int, default=16384)
    ap.add_argument("--nvarc-submission", default=None,
                    help="NVARC submission.json: skip follow-ups whose grid the direct_first merge would discard")
    ap.add_argument("--self-check", action="store_true",
                    help="with --second-guess: the follow-up turn verifies the rule on the largest training example and "
                         "repairs the test grid (SELF_CHECK) instead of asking for an alternative interpretation")
    ap.add_argument("--program", action="store_true",
                    help="verified program in turn 1 (ported from scripts/direct_arm.py 10-28): the reply's last ```python "
                         "transform(grid) runs sandboxed on every training input; if it reproduces all training outputs its "
                         "test output becomes attempt_1 and the model's own grid attempt_2 (pair with --extra-instruction)")
    ap.add_argument("--program-timeout", type=float, default=10.0)
    ap.add_argument("--two-answers", action="store_true",
                    help="ask for two hypotheses and two labelled grids (Answer 1 / Answer 2) in the first response; "
                         "Answer 2 fills attempt_2; requires --attempts 1")
    ap.add_argument("--rule-transfer", action="store_true",
                    help="multi-input tasks: the first request also asks for a short written rule; each further test input "
                         "gets a fresh request with that rule as a hint (no reasoning history)")
    ap.add_argument("--hint-file", help="JSON task->rule explanations, injected via RULE_HINT in every independent request")
    ap.add_argument("--grid-format", choices=["json", "digits"], default="json",
                    help="grid rendering in prompts and expected answers; digits = one row of digits per line")
    ap.add_argument("--no-think", action="store_true",
                    help="chat_template_kwargs.enable_thinking=false: short direct answers for integration checks")
    ap.add_argument("--min-useful-tokens", type=int, default=49152, help="xhigh produced no correct answer under 32k tokens on holdout30")
    ap.add_argument("--tail-pass", action="store_true",
                    help="when the main queue drains, spend the remaining clock (to --hard-deadline-seconds) on fresh single-output attempts: first outputs with no answer (capped/errored), then empty second slots")
    ap.add_argument("--tail-max-tries", type=int, default=2, help="tail attempts per output")
    ap.add_argument("--tail-tokens-per-second", type=float, default=20.0,
                    help="per-lane decode rate used to cap tail requests so they finish before the hard deadline")
    ap.add_argument("--tail-min-tokens", type=int, default=8192, help="skip tail launches that cannot get this many tokens")
    ap.add_argument("--tail-resume", action="store_true",
                    help="the first tail try of a capped output without an answer continues its own reasoning "
                         "(/tokenize + /v1/completions, vLLM) instead of starting over; later tries start fresh")
    ap.add_argument("--tail-branch", type=int, default=0,
                    help="first tail try of an answered output branches from its own reasoning minus the last N "
                         "tokens (Jack 10-23: drop the last 8k of thinking and the answer); later tries start fresh")
    ap.add_argument("--nogrid-resume", action="store_true",
                    help="farm port (off by default): with --tail-pass --tail-resume, an output whose reply closed its "
                         "thinking without a grid resumes its own reasoning plus \"Wait,\" on its first tail try, like a "
                         "capped output, instead of a fresh rerun")
    ap.add_argument("--budget-rescue", action="store_true",
                    help="with --adaptive-cap: a streamed request whose thinking reached its thinking_token_budget "
                         "without a grid answers again at once from its own reasoning + the stop sentence "
                         "(FORCE_ANSWER) as one raw completion, within the answer room the budget held back")
    ap.add_argument("--tail-resume-total", type=int, default=100000,
                    help="generated tokens per resumed output, first pass included")
    ap.add_argument("--tail-priority", choices=["basic", "tiered", "short", "finish"], default="basic",
                    help="tiered: re-run no-answer outputs, then answers after >=60k tokens, then <15k-token answers, then first/follow-up disagreements, then empty second slots; reruns of answered outputs vote with the first answer and follow-up; short: answered outputs by ascending first-pass tokens (most solves per rerun token), no-answer outputs last, same voting; finish (Son, 23-Oct): no-answer outputs first (a capped one continues its own reasoning with --tail-resume), and only then reruns of answered outputs, fewest reruns first and then shortest first-pass answer first (every answered output gets a second try before any gets a third), same voting")
    ap.add_argument("--adaptive-cap", type=int, default=0,
                    help="first-pass requests stream with room to the context limit, and the server forces the answer "
                         "--adaptive-answer-tokens before it (thinking_token_budget; needs vLLM --reasoning-config). "
                         "A request is cut at this many generated tokens only while fresh main jobs still wait or all "
                         "--long-lanes are busy; a cut request keeps its reasoning for the tail (--tail-resume). Tail "
                         "reruns stream too, with their answer forced before their clock cap")
    ap.add_argument("--adaptive-answer-tokens", type=int, default=4096)
    ap.add_argument("--hedge-stop", default="",
                    help="K:THR[,K:THR...]: first-pass requests stream; when one passes K generated tokens and the last "
                         "quarter of its reasoning so far has more than THR hedges (maybe / perhaps / alternatively per "
                         "10k chars), it is stopped there and answers after FORCE_ANSWER (--hedge-force-tokens; 0 = "
                         "no answer). 10-24 harness traces: hedge rate predicts an unsolved output (AUC ~0.7)")
    ap.add_argument("--hedge-force-tokens", type=int, default=2048)
    ap.add_argument("--logit-bias-ids", help="JSON with a \"tokens\" map of token id -> text (switching markers); every "
                                              "request adds logit_bias = {id: --logit-bias} (research loop 10-25: a small "
                                              "penalty on maybe/perhaps/hmm shortens reasoning at equal accuracy; a ban loses)")
    ap.add_argument("--logit-bias", type=float, default=-2.0)
    ap.add_argument("--long-lanes", type=int, default=0,
                    help="at most this many requests past --adaptive-cap tokens at once (first-pass requests thinking "
                         "on in place plus tail resumes), so long contexts fit the KV pool; 0 = no limit")
    ap.add_argument("--tail-force-tokens", type=int, default=4096,
                    help="--tail-resume: a resumed output that reaches its limit still thinking gets FORCE_ANSWER and "
                         "up to this many answer tokens, so it ends with an answer (time and tokens for it are held "
                         "back from the resume; with no room left to think, the resume is a forced answer alone); "
                         "raised to the 30x30-grid allowance (%d) when lower; 0 = off" % ANSWER_FLOOR)
    ap.add_argument("--dp-affinity", type=int, default=0,
                    help="N > 1: every request of a task carries X-data-parallel-rank (a rank per task, balanced "
                         "round-robin in task order, kept in OUT/dp_affinity.json across restarts), so its chains, "
                         "follow-ups, continuations and forced answers reach the engine holding its prefix; 0 = off")
    args = ap.parse_args()
    # every answer allowance fits a 30x30 grid (ANSWER_FLOOR); the effective values are in run_manifest.json
    args.force_tokens = max(args.tail_force_tokens, ANSWER_FLOOR) if args.tail_force_tokens else 0
    args.answer_tokens = max(args.adaptive_answer_tokens, ANSWER_FLOOR)
    args.hedge_force = max(args.hedge_force_tokens, ANSWER_FLOOR) if args.hedge_force_tokens else 0
    if args.adaptive_cap and (args.joint_tests or args.two_answers or args.attempts != 1):
        ap.error("--adaptive-cap supports single-output requests with --attempts 1")
    if args.budget_rescue and not args.adaptive_cap:
        ap.error("--budget-rescue needs --adaptive-cap (the streamed requests that carry a thinking_token_budget)")
    if args.resume and (args.attempts != 1 or args.augment != "none" or args.color_perm is not None
                        or args.joint_tests or args.rule_transfer or args.hint_file or args.two_answers
                        or args.repair_on_eos):
        ap.error("--resume supports identity-frame, single-attempt direct/chain tests and second guesses")
    if (args.second_guess or args.two_answers) and args.attempts != 1:
        ap.error("--second-guess/--two-answers fill attempt_2 and need --attempts 1")
    if args.second_guess and args.two_answers:
        ap.error("--second-guess and --two-answers both fill attempt_2")
    if args.program and (args.second_guess or args.two_answers or args.joint_tests):
        ap.error("--program fills attempt_2 itself; drop --second-guess/--two-answers/--joint-tests")
    if args.repair_on_eos and (args.joint_tests or args.two_answers):
        ap.error("--repair-on-eos requires single-output requests (no --joint-tests/--two-answers)")
    if not 0 < args.repair_max_tokens <= 4096:
        ap.error("--repair-max-tokens must be 1..4096")
    if args.hint_file and any((args.joint_tests, args.chain_tests, args.rule_transfer, args.second_guess, args.two_answers)):
        ap.error("--hint-file requires independent single-output requests")
    global GRID_FORMAT, EXTRA_INSTRUCTION, SAMPLING
    SAMPLING = {k: v for k, v in (("temperature", args.temperature), ("top_p", args.top_p), ("top_k", args.top_k),
                                  ("min_p", args.min_p), ("presence_penalty", args.presence_penalty),
                                  ("repetition_penalty", args.repetition_penalty)) if v is not None}
    GRID_FORMAT = args.grid_format
    EXTRA_INSTRUCTION = (args.extra_instruction + "\n\n" + TWO_ANSWERS).strip() if args.two_answers else args.extra_instruction
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    template = Path(args.template).read_text() if args.template and Path(args.template).is_file() else FALLBACK_TEMPLATE
    (out / "TEMPLATE_USED.txt").write_text(template)
    ch = json.load(open(args.challenges))
    task_sizes = {t: len(json.dumps(task)) for t, task in ch.items()}
    frame = GridFrame(args.augment, args.color_perm)
    ch = {t: frame.task(task) for t, task in ch.items()}
    if args.targets:  # entries are [task_id, test_index] or [task_id, test_index, priority] (lower runs first)
        entries = [(str(e[0]), int(e[1]), int(e[2]) if len(e) > 2 else 0) for e in json.load(open(args.targets))]
        pairs = [(t, j, p) for t, j, p in entries if t in ch and 0 <= j < len(ch[t]["test"])]
    else:
        pairs = [(t, j, 0) for t in ch for j in range(len(ch[t]["test"]))]
    hints = json.load(open(args.hint_file)) if args.hint_file else {}
    if args.hint_file:
        if not isinstance(hints, dict) or set(hints) != {t for t, _, _ in pairs}:
            ap.error("Hint membership must exactly match selected tasks")
        for rule in hints.values():
            hinted_prompt("Your response:", rule)
    priority = {(t, j): p for t, j, p in pairs}
    if args.joint_tests or args.chain_tests or args.rule_transfer:  # group a task's selected test inputs into one job; priority = the group's best
        groups = {}
        for t, j, p in pairs:
            groups.setdefault(t, []).append(j)
        for t, js in groups.items():
            if len(js) > 1:
                priority[(t, tuple(sorted(js)))] = min(priority[(t, j)] for j in js)
        units = [(t, tuple(sorted(js)) if len(js) > 1 else js[0]) for t, js in groups.items()]
    else:
        units = [(t, j) for t, j, _ in pairs]
    jobs = [(t, j, a) for t, j in units for a in range(args.attempts)]
    # All first attempts before second attempts; within an attempt, priority (empty slots first), then the
    # smallest tasks first: on holdout30 direct solves are spread across NVARC confidence bands, and small
    # tasks are the likeliest solves, so a time-limited phase gets the most out of smallest-first.
    jobs.sort(key=lambda x: (x[2], priority[(x[0], x[1])], task_sizes[x[0]]))
    sub = {t: [{"attempt_1": None, "attempt_2": None} for _ in ch[t]["test"]] for t in {p[0] for p in pairs}}
    resume_path = out / "resume-state.json"
    completed = {}
    binding = hashlib.sha256(json.dumps({
        "challenges": ch, "targets": pairs, "template": template, "model": args.model,
        "effort": args.effort, "temperature": args.temperature, "seed": args.seed_base,
        "max_tokens": args.max_tokens, "chain_tests": args.chain_tests,
        "context_tokens": args.context_tokens, "chain_max_tokens": args.chain_max_tokens,
        "second_guess": args.second_guess, "second_guess_max_tokens": args.second_guess_max_tokens,
        "no_think": args.no_think, "grid_format": args.grid_format,
        "extra_instruction": args.extra_instruction,
    }, sort_keys=True).encode()).hexdigest()
    if args.resume and resume_path.is_file():
        saved = json.loads(resume_path.read_text())
        if saved.get("schema") not in ("arc2-direct-resume-v1", RESUME_SCHEMA) or saved.get("binding") != binding:
            ap.error("resume checkpoint does not match this challenge/prompt/client configuration")
        sub, completed = saved["submission"], saved["completed"]
        if saved["schema"] == "arc2-direct-resume-v1":  # v1 banked [[0]] as its missing-answer placeholder
            sub = {t: [{k: (None if g == [[0]] else g) for k, g in row.items()} for row in rows] for t, rows in sub.items()}
        journal = out / "records.jsonl"
        if journal.is_file():
            lines = journal.read_text().splitlines(keepends=True)
            for i, line in enumerate(lines):
                try:
                    json.loads(line)
                except ValueError:
                    if i != len(lines) - 1:
                        ap.error("resume journal contains a corrupt non-final record")
                    journal.write_text("".join(lines[:i]))
            if lines and not lines[-1].endswith("\n"):
                # A complete last JSON record still needs an append separator.
                current = journal.read_text()
                if current and not current.endswith("\n"):
                    journal.write_text(current + "\n")
    (out / "run_manifest.json").write_text(json.dumps({"schema": "arc2-direct-frame-v1", "args": vars(args),
                                                       **frame.metadata(), "targets": [[t, j] for t, j, _ in pairs]}, indent=2) + "\n")
    NVARC_TOP = {}
    if args.nvarc_submission:
        if Path(args.nvarc_submission).is_file():
            NVARC_TOP = nvarc_top_grids(args.nvarc_submission)
        print(json.dumps({"followup_gate": args.nvarc_submission, "nvarc_top_outputs": len(NVARC_TOP)}), flush=True)
    lock = threading.Lock()
    t0 = t_start
    # the clock (--hard-deadline-seconds) bounds every request: a conservative per-lane decode rate turns the time left
    # into a token cap, and the stream/socket of every request ends at the deadline
    lane_rate = args.stream_tokens_per_second if args.stream_tokens_per_second > 0 else args.tail_tokens_per_second

    def remaining():
        """Seconds left before --hard-deadline-seconds (inf without one)."""
        return args.hard_deadline_seconds - (time.time() - t0) if args.hard_deadline_seconds else float("inf")

    def clock_tokens(rate=None, reserve=0.0):
        """Tokens one lane can still decode at 95% of `rate` (default the lane rate) after DEADLINE_MARGIN and
        `reserve` seconds; None without a deadline."""
        if not args.hard_deadline_seconds:
            return None
        return max(0, int((remaining() - DEADLINE_MARGIN - reserve) * 0.95 * (rate or lane_rate)))

    def within_clock(n, rate=None, reserve=0.0):
        c = clock_tokens(rate, reserve)
        return n if c is None else min(n, c)

    # --dp-affinity: one data-parallel rank per task, sent on every request made for it (lanes set ctx.task)
    affinity = (assign_affinity(out / "dp_affinity.json", list(dict.fromkeys(t for t, _, _ in jobs)), args.dp_affinity)
                if args.dp_affinity > 1 else {})
    ctx = threading.local()

    def headers():
        h = {"Content-Type": "application/json"}
        rank = affinity.get(getattr(ctx, "task", None))
        if rank is not None:
            h["X-data-parallel-rank"] = str(rank)
        return h

    def shutdown_stream(resp):
        try:
            resp.fp.raw._sock.shutdown(socket.SHUT_RDWR)  # wakes a blocked read; the server aborts the request
        except Exception:  # noqa: BLE001  already closed, or not a socket-backed response
            pass

    def open_bounded(path, body, timeout=86400):
        """(response, timer): urlopen with this task's headers, a socket timeout that cannot outlive the deadline, and
        a timer that shuts the socket when the deadline arrives (a stream that keeps delivering bytes never hits a
        socket timeout). Refuses to send once the deadline has passed."""
        left = remaining()
        if left <= 0:
            raise DeadlineRefused("hard deadline reached")
        req = urllib.request.Request(args.base_url + path, data=json.dumps(body).encode(), headers=headers())
        resp = urllib.request.urlopen(req, timeout=min(timeout, left))
        timer = None
        if left != float("inf"):
            timer = threading.Timer(max(0.0, remaining()), shutdown_stream, (resp,))
            timer.daemon = True
            timer.start()
        return resp, timer

    def publish():
        # The checkpoint is authoritative on restart, including an answer whose
        # journal append or public bank publication was interrupted.
        if args.resume:
            atomic_json(resume_path, {"schema": RESUME_SCHEMA, "binding": binding,
                                     "submission": sub, "completed": completed})
        atomic_json(out / "submission.json", submission_view(sub))

    def remember(t, j, grid, messages, hist_tokens):
        if args.resume and grid is not None:
            completed[f"{t}:{j}"] = {"grid": grid, "messages": messages,
                                      "hist_tokens": hist_tokens, "second_done": not bool(messages)}

    if args.resume:
        publish()
    if args.repair_on_eos:
        try:
            from .answer_repair import RepairClient, repair_fields
        except ImportError:
            from answer_repair import RepairClient, repair_fields
        repair_client = RepairClient(args.base_url, args.model, effort=args.effort, temperature=args.temperature,
                                     tokenizer_path=args.repair_tokenizer)
        repair_client.post = lambda endpoint, body, timeout: post_path(endpoint, body, timeout)  # clock + affinity

    def repair_eos(rec, msgs, reasoning, content, grid, seed):
        """Opt-in only: effective usage/parsed reflect both requests; initial fields retain provenance."""
        if not args.repair_on_eos or grid is not None or rec.get("finish") != "stop":
            return grid, content, reasoning
        if args.deadline_seconds and time.time() - t0 >= args.deadline_seconds:
            rec.update(repair_requested=False, repair_skipped="launch_deadline")
            return grid, content, reasoning
        timeout = 300
        repair_tokens = within_clock(args.repair_max_tokens)
        if args.hard_deadline_seconds:
            timeout = min(timeout, remaining())
            if timeout <= 0 or repair_tokens < 256:
                rec.update(repair_requested=False, repair_skipped="hard_deadline")
                return grid, content, reasoning
        result = repair_client.repair(msgs, reasoning, parse_grid, max_tokens=repair_tokens,
                                      timeout=timeout, seed=seed)
        rec.update(initial_parsed=rec["parsed"], initial_usage=rec.get("usage"), initial_finish=rec.get("finish"))
        rec.update(repair_fields(result))
        rec.update(repair_raw_grid=result["grid"], repair_grid=frame.inverse(result["grid"]))
        rec["parsed"] = result["parsed"]
        # Include follow-up cost even when it fails to produce a grid.
        if result.get("usage"):
            rec["usage"] = {k: ((rec["initial_usage"] or {}).get(k, 0) or 0) + (result["usage"].get(k, 0) or 0)
                            for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
        if args.save_traces:
            (out / "traces_repaired").mkdir(exist_ok=True)
            with gzip.open(out / "traces_repaired" / f"{rec['task']}_{rec['test_index']}_a{rec['attempt']}.json.gz", "wt") as fh:
                json.dump({"task": rec["task"], "test_index": rec["test_index"], "attempt": rec["attempt"],
                           **result, **frame.metadata(), "raw_grid": result["grid"],
                           "inverted_grid": frame.inverse(result["grid"])}, fh)
        if result["parsed"]:
            rec["finish"] = result["finish"]
            return result["grid"], result["content"], reasoning + ("\n" + result["reasoning"] if result["reasoning"] else "")
        return grid, content, reasoning

    capped = {}  # (t, j) -> the capped first request and its reasoning, for --tail-resume
    branchable = {}  # (t, j) -> an answered first request and its reasoning, for --tail-branch

    def keep_capped(t, j, rec, msgs, reasoning, grid, content=""):
        """content: the answer text of a request cut after its answer began; the resume completes that answer
        (resume_capped) instead of thinking again."""
        saved = {"messages": msgs, "reasoning": reasoning, "seed": rec.get("seed"),
                 "tokens": (rec.get("usage") or {}).get("completion_tokens") or 0}
        if content and content.strip() and rec.get("finish") == "length":
            saved["content"] = content
        if (args.nogrid_resume and args.tail_pass and args.tail_resume and grid is None and rec.get("finish") == "stop"
                and reasoning):
            saved["nogrid"] = True  # farm port: resume this no-grid reply's reasoning with "Wait," on its first tail try
            with lock:
                capped[(t, j)] = saved
        elif args.tail_pass and args.tail_resume and grid is None and rec.get("finish") == "length" and reasoning:
            with lock:
                capped[(t, j)] = saved
        elif args.tail_pass and args.tail_branch and grid is not None and rec.get("finish") == "stop" and reasoning:
            with lock:
                branchable[(t, j)] = saved

    def post_path(path, body, timeout=86400):
        """One JSON request (tokenize, detokenize, raw completions, repair). Bounded by the deadline: the socket
        timeout and a timer end it there, and a body with max_tokens is held to what the time left can decode."""
        if "max_tokens" in body:
            clock = clock_tokens()
            if clock is not None:
                if clock < 1:
                    raise DeadlineRefused(f"no time left for {path}")
                body = dict(body, max_tokens=min(body["max_tokens"], clock))
        resp, timer = open_bounded(path, body, timeout)
        try:
            with resp as r:
                return json.load(r)
        except (OSError, ValueError) as e:
            if remaining() <= 0:
                raise DeadlineRefused(f"{path} cut at the hard deadline") from e
            raise
        finally:
            if timer is not None:
                timer.cancel()

    def completion_text(c):
        return c["choices"][0].get("text") or ""

    def add_usage(usage, more):
        return {k: (usage.get(k) or 0) + (more.get(k) or 0) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}

    def resume_capped(rec, saved, max_tokens, drop=0):
        """Continue a request from its own reasoning: chat prompt + reasoning as a raw completion prompt. drop > 0
        branches instead: the last `drop` reasoning tokens are removed and the model re-derives the ending. With
        --tail-force-tokens, room AND time for a forced answer are held back (from the context, the generated-token
        total and the clock), and a request that still thinks at its limit gets FORCE_ANSWER appended (one more
        request over the same text) and answers. With no room left to think (< --tail-min-tokens) but room and time
        for an answer, the resume is that forced answer alone. A request cut after its answer began (saved
        "content") completes that answer within the answer allowance instead of thinking again."""
        kw = {"model": args.model}
        prompt = post_path("/tokenize", {**kw, "messages": saved["messages"], "add_generation_prompt": True,
                                         "chat_template_kwargs": {"reasoning_effort": args.effort}}, 120)["tokens"]
        text = saved["reasoning"]
        if saved.get("nogrid"):  # farm port: continue a no-grid reply's own reasoning after "Wait,"
            text = text.rstrip() + NOGRID_WAIT
            rec["nogrid_resume"] = True
        base = text  # the reasoning as the model continues it (a retry after a failed forced answer extends it)
        if "<think>" not in post_path("/detokenize", {**kw, "tokens": prompt[-8:]}, 60).get("prompt", ""):
            text = "<think>\n" + text  # the template did not open the think block, so the model wrote it itself
        partial = saved.get("content") if not drop else None
        if partial:
            text = text.rstrip("\n") + "\n</think>\n\n" + partial
        reasoning = post_path("/tokenize", {**kw, "prompt": text, "add_special_tokens": False}, 120)["tokens"]
        force = args.force_tokens
        rate = args.tail_tokens_per_second
        room = args.context_tokens - len(prompt) - len(reasoning) - 64  # context left after the prompt so far
        sampling = {"skip_special_tokens": False, "seed": rec["seed"],
                    **SAMPLING}
        if partial:  # finish the answer that was cut, within the bounded answer allowance
            allowance = force or args.answer_tokens
            extra = within_clock(min(allowance, room, max_tokens), rate, FORCE_PREFILL_SECONDS)
            rec.update(resumed=True, answer_completion=True, first_pass_tokens=saved["tokens"], max_tokens=extra)
            if extra < 256:
                rec.update(finish="no_room", parsed=False)
                return None
            c = post_path("/v1/completions", with_bias({**kw, "prompt": prompt + reasoning, "max_tokens": extra,
                                                        **sampling}))
            content = partial + completion_text(c)
            grid = parse_grid(content.split("<|im_end|>", 1)[0])
            rec.update(finish=c["choices"][0].get("finish_reason"), usage=c.get("usage") or {}, parsed=grid is not None,
                       answered_after_think=True)
            saved["continued"] = "</think>\n\n" + content
            return grid
        # time for the forced answer (its tokens plus re-reading the whole prompt) is held back from the resume
        force_reserve = (FORCE_PREFILL_SECONDS + force / rate) if force else 0.0
        if drop:
            if len(reasoning) - drop < 4096:  # too little left to branch from
                rec.update(branched=True, finish="too_short", parsed=False)
                return None
            reasoning = reasoning[:len(reasoning) - drop]
            room = args.context_tokens - len(prompt) - len(reasoning) - 64
            extra = within_clock(min(max_tokens, room - force), rate, force_reserve)
            rec.update(branched=True, dropped_tokens=drop, first_pass_tokens=saved["tokens"], max_tokens=extra)
        else:
            extra = within_clock(min(max_tokens, args.tail_resume_total - saved["tokens"] - force, room - force),
                                 rate, force_reserve)
            rec.update(resumed=True, first_pass_tokens=saved["tokens"], max_tokens=extra)
        body = with_bias({**kw, "prompt": prompt + reasoning, "max_tokens": extra, **sampling})
        if extra < args.tail_min_tokens:
            # no room to think on: a forced answer alone when it still fits (context and clock)
            more = (post_path("/tokenize", {**kw, "prompt": FORCE_ANSWER, "add_special_tokens": False}, 120)["tokens"]
                    if force and not drop else [])
            answer = within_clock(min(force, room - len(more)), rate, FORCE_PREFILL_SECONDS) if more else 0
            if answer < 1024:
                rec.update(finish="no_room", parsed=False)
                return None
            f = post_path("/v1/completions", dict(body, prompt=prompt + reasoning + more, max_tokens=answer))
            out_text = FORCE_ANSWER + completion_text(f)
            rec.update(forced=True, force_only=True, force_finish=f["choices"][0].get("finish_reason"),
                       max_tokens=answer)
            usage, c = f.get("usage") or {}, f
        else:
            c = post_path("/v1/completions", body)
            out_text = completion_text(c)
            usage = c.get("usage") or {}
            if force and "</think>" not in out_text and c["choices"][0].get("finish_reason") == "length":
                try:
                    more = post_path("/tokenize", {**kw, "prompt": out_text + FORCE_ANSWER, "add_special_tokens": False},
                                     120)["tokens"]
                    answer = within_clock(min(force, room - len(more)), rate, FORCE_PREFILL_SECONDS)
                    if answer < 256:
                        raise DeadlineRefused("no time left for the forced answer")
                    f = post_path("/v1/completions", dict(body, prompt=prompt + reasoning + more, max_tokens=answer))
                except Exception:
                    # the reasoning is spent: a retry forces the answer from it instead of thinking it again
                    saved["retry"] = {"reasoning": base + out_text, "nogrid": False,
                                      "tokens": saved["tokens"] + (usage.get("completion_tokens") or 0)}
                    raise
                out_text += FORCE_ANSWER + completion_text(f)
                usage = add_usage(usage, f.get("usage") or {})
                rec.update(forced=True, force_finish=f["choices"][0].get("finish_reason"))
                c = f
        content = out_text.split("</think>", 1)[1] if "</think>" in out_text else ""
        grid = parse_grid(content.split("<|im_end|>", 1)[0])
        rec.update(finish=c["choices"][0].get("finish_reason"), usage=usage, parsed=grid is not None,
                   answered_after_think="</think>" in out_text)
        saved["continued"] = out_text  # the resumed attempt's conversation, for its try 2
        return grid

    def budget_rescue(rec, msgs, reasoning, grid, content):
        """--budget-rescue: a streamed request whose thinking reached its thinking_token_budget and returned no grid
        answers again from its own reasoning closed with FORCE_ANSWER (prompt + reasoning + stop sentence as one raw
        completion, within the answer room the budget held back). Without the server's --reasoning-config the budget
        closes thinking with a bare </think> mid-sentence, and the reply then ends at once (Flash-Next) or keeps
        reasoning in the answer (27B): farm c2 lost 16 of T06's 28 no-answer outputs that way. Returns (grid, content)."""
        a = rec.get("adaptive") or {}
        if (not args.budget_rescue or grid is not None or not reasoning or a.get("cut_at_deadline")
                or (a.get("completion_tokens") or 0) < (a.get("thinking_budget") or float("inf"))):
            return grid, content
        kw = {"model": args.model}
        info = {"initial_finish": rec.get("finish")}
        rec["budget_rescue"] = info
        try:
            prompt = post_path("/tokenize", {**kw, "messages": msgs, "add_generation_prompt": True,
                                             "chat_template_kwargs": {"reasoning_effort": args.effort}}, 120)["tokens"]
            text = reasoning.rstrip() + FORCE_ANSWER
            if "<think>" not in post_path("/detokenize", {**kw, "tokens": prompt[-8:]}, 60).get("prompt", ""):
                text = "<think>\n" + text
            more = post_path("/tokenize", {**kw, "prompt": text, "add_special_tokens": False}, 120)["tokens"]
            room = args.context_tokens - len(prompt) - len(more) - 64
            answer = within_clock(min(args.answer_tokens, room), args.tail_tokens_per_second, FORCE_PREFILL_SECONDS)
            if answer < 1024:
                info["skipped"] = "no_room"
                return grid, content
            c = post_path("/v1/completions", with_bias({**kw, "prompt": prompt + more, "max_tokens": answer,
                                                        "skip_special_tokens": False, "seed": rec["seed"], **SAMPLING}))
        except Exception as e:  # noqa: BLE001 - the first reply stands; its reasoning still goes to the tail
            info["error"] = repr(e)[:200]
            return grid, content
        out_text = completion_text(c).split("<|im_end|>", 1)[0]
        grid = parse_grid(out_text)
        info.update(finish=c["choices"][0].get("finish_reason"), parsed=grid is not None, max_tokens=answer,
                    usage=c.get("usage") or {})
        rec["usage"] = add_usage(rec.get("usage") or {}, c.get("usage") or {})
        rec["parsed"] = grid is not None
        if args.save_traces:  # the first-pass trace was written before the rescue; keep the rescued answer beside it
            (out / "traces_rescued").mkdir(exist_ok=True)
            tag = f"_t{rec['tail_attempt']}" if rec.get("tail") and rec.get("tail_attempt") else ""
            with gzip.open(out / "traces_rescued" / f"{rec['task']}_{rec['test_index']}_a{rec['attempt']}{tag}.json.gz",
                           "wt") as fh:
                json.dump({"task": rec["task"], "test_index": rec["test_index"], "attempt": rec["attempt"],
                           "tail": bool(rec.get("tail")), **info, "content": out_text, "grid": grid}, fh)
        if grid is not None:
            rec["finish"] = info["finish"]
            return grid, out_text.strip()
        return None, content

    HEDGE = re.compile(r"\b(maybe|perhaps|alternatively)\b")
    hedge_points = sorted((int(k), float(v)) for k, v in (x.split(":") for x in args.hedge_stop.split(",") if x))

    def hedge_rate(text):
        w = text[-max(1, len(text) // 4):].lower()
        return len(HEDGE.findall(w)) / max(1, len(w)) * 1e4

    def read_stream(resp, timer, on_chunk=None):
        """One SSE chat stream read to its end. on_chunk(state), after every chunk, may return a finish reason that
        stops the stream there (closing it aborts the request on the server). The stream also stops at the hard
        deadline (finish "deadline") even while bytes keep coming; the timer from open_bounded wakes a stalled one.
        state: content/reasoning pieces, finish, usage, n (completion tokens), answer_at (n when the answer began)."""
        st = {"content": [], "reasoning": [], "finish": None, "usage": {}, "n": 0, "answer_at": None, "stopped": None}
        try:
            with resp as r:
                for raw in r:
                    if remaining() <= 0:
                        st["stopped"] = st["finish"] = "deadline"
                        break
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    before = st["n"]
                    if chunk.get("usage"):
                        st["usage"] = chunk["usage"]
                        st["n"] = st["usage"].get("completion_tokens") or st["n"]
                    for c in chunk.get("choices") or []:
                        d = c.get("delta") or {}
                        if d.get("content"):
                            if st["answer_at"] is None:
                                st["answer_at"] = before
                            st["content"].append(d["content"])
                        rd = d.get("reasoning") or d.get("reasoning_content")
                        if rd:
                            st["reasoning"].append(rd)
                        if c.get("finish_reason"):
                            st["finish"] = c["finish_reason"]
                    why = on_chunk(st) if on_chunk else None
                    if why:
                        st["stopped"] = st["finish"] = why
                        break
        except (OSError, ValueError, http.client.HTTPException):
            if remaining() > 0:
                raise
            st["stopped"] = st["finish"] = "deadline"  # the deadline timer shut the socket
        finally:
            if timer is not None:
                timer.cancel()
        return st

    def hedge_post(body):
        """--hedge-stop: post()'s request streamed; at each K:THR checkpoint the reasoning so far is checked and a
        request whose recent reasoning hedges more than THR is closed (the server aborts it) and, with
        --hedge-force-tokens, answers from its own reasoning after FORCE_ANSWER. Returns post()'s response shape plus
        a "hedge" block."""
        max_tokens = within_clock(body["max_tokens"])
        if max_tokens < 256:
            raise DeadlineRefused("no time left for a request")
        b = dict(body, max_tokens=max_tokens, stream=True,
                 stream_options={"include_usage": True, "continuous_usage_stats": True})
        todo, hit = list(hedge_points), {}

        def check(st):
            while todo and st["finish"] is None and not st["content"] and st["n"] >= todo[0][0]:
                k, thr = todo.pop(0)
                rate = hedge_rate("".join(st["reasoning"]))
                if rate > thr:
                    hit.update(at_tokens=st["n"], checkpoint=k, rate=round(rate, 2), thr=thr)
                    return "hedge_stop"
            return None

        st = read_stream(*open_bounded("/v1/chat/completions", b), check)
        stop = hit or None
        text, usage, n = "".join(st["reasoning"]), st["usage"], st["n"]
        if not usage:
            usage = {"prompt_tokens": 0, "completion_tokens": n, "total_tokens": n}
        out = {"choices": [{"message": {"content": "".join(st["content"]), "reasoning": text},
                            "finish_reason": st["finish"]}], "usage": usage, "hedge": stop}
        if stop and args.hedge_force:
            kw = {"model": args.model}
            prompt = post_path("/tokenize", {**kw, "messages": body["messages"], "add_generation_prompt": True,
                                             "chat_template_kwargs": body["chat_template_kwargs"]}, 120)["tokens"]
            if "<think>" not in post_path("/detokenize", {**kw, "tokens": prompt[-8:]}, 60).get("prompt", ""):
                text = "<think>\n" + text
            rest = post_path("/tokenize", {**kw, "prompt": text + FORCE_ANSWER, "add_special_tokens": False},
                             120)["tokens"]
            f = post_path("/v1/completions", {**kw, "prompt": prompt + rest, "max_tokens": args.hedge_force,
                                              "skip_special_tokens": False, "seed": body.get("seed"),
                                              **{k: body[k] for k in SAMPLING if k in body}})
            ans = (f["choices"][0].get("text") or "").split("<|im_end|>", 1)[0]
            fu = f.get("usage") or {}
            out["usage"] = dict(usage, completion_tokens=(usage.get("completion_tokens") or 0) + (fu.get("completion_tokens") or 0))
            out["choices"][0]["message"]["content"] = ans
            out["choices"][0]["finish_reason"] = "hedge_" + str(f["choices"][0].get("finish_reason"))
        return out

    long_lanes = {"n": 0}  # requests past --adaptive-cap tokens right now (in-place first passes + tail resumes)
    long_lock = threading.Lock()

    def long_full():
        return bool(args.long_lanes) and long_lanes["n"] >= args.long_lanes

    def long_enter():
        with long_lock:
            if long_full():
                return False
            long_lanes["n"] += 1
            return True

    def long_exit():
        with long_lock:
            long_lanes["n"] -= 1

    def adaptive_post(body, soft, cap=None, min_prompt=0):
        """--adaptive-cap: one streamed chat request with room to the context limit (cap: at most this many tokens; the
        time left before the hard deadline always caps it too) and the answer forced --adaptive-answer-tokens before
        it. soft (first pass): the stream is cut at --adaptive-cap generated tokens (finish "length", as the plain cap)
        while fresh main jobs still wait or every --long-lanes slot is taken; otherwise the request takes a long-lane
        slot and keeps thinking in place. A request whose answer has begun when it reaches --adaptive-cap is not cut
        mid-grid: it may finish that answer within --adaptive-answer-tokens of where it began (past that, the rule
        above applies). The stream ends at the hard deadline whatever arrives. Closing the stream aborts the request on the server. Returns post()'s response
        shape plus an "adaptive" block. min_prompt: a floor for the prompt's token count (a chain step's history from
        its usage: s56pkg-1023, /tokenize counted chain-step messages far below what the chat request carried, and the
        server refused the room)."""
        kw = {"model": args.model, "chat_template_kwargs": body["chat_template_kwargs"]}
        tok = post_path("/tokenize", {**kw, "messages": body["messages"], "add_generation_prompt": True}, 300)
        n_prompt = max(int(tok["count"]), int(min_prompt or 0))
        limit = min(args.context_tokens, int(tok.get("max_model_len") or args.context_tokens))

        def request(n_in):
            room = limit - n_in - 64
            if cap is not None:
                room = min(room, cap)
            clock = clock_tokens()
            if clock is not None and clock < room:
                if clock < 512:
                    raise DeadlineRefused("no time left for a request")
                room = clock
            room = max(1, room)
            b = dict(body, max_tokens=room, stream=True,
                     stream_options={"include_usage": True, "continuous_usage_stats": True},
                     thinking_token_budget=max(256, room - args.answer_tokens))
            return (b, room) + open_bounded("/v1/chat/completions", b)

        n_in, resp, last = n_prompt, None, ""
        for _ in range(4):
            try:
                b, room, resp, timer = request(n_in)
                break
            except urllib.error.HTTPError as e:
                # the room overshot the context (400). vLLM 0.30 states the prompt's count only as a lower bound
                # ("at least N input tokens": it tokenizes up to the room it was asked to leave), so an exact count
                # is used as given and a bound halves the room that is left
                if e.code != 400:
                    raise
                last = e.read().decode("utf-8", "replace")[:400]
                m = re.search(r"contains (at least )?(\d+) input tokens", last)
                if m and not m.group(1):
                    n_in = max(int(m.group(2)) + 64, n_in + 1)
                else:
                    n_in = n_in + max(1024, (limit - n_in) // 2)
                if n_in >= limit - 256:
                    break
        if resp is None:
            raise RuntimeError(f"chat request refused (400): {last}")
        lane = {"held": False}

        def soft_cap(st):
            if not soft or st["finish"] is not None or lane["held"] or st["n"] < args.adaptive_cap:
                return None
            if st["answer_at"] is not None and st["n"] < st["answer_at"] + args.answer_tokens:
                return None  # the answer has begun: a bounded allowance to finish it before the cut below applies
            if queue or not long_enter():
                return "length"
            lane["held"] = True
            return None

        try:
            st = read_stream(resp, timer, soft_cap)
        finally:
            if lane["held"]:
                long_exit()
        n, usage = st["n"], st["usage"]
        if not usage:
            usage = {"prompt_tokens": n_prompt, "completion_tokens": n, "total_tokens": n_prompt + n}
        return {"choices": [{"message": {"content": "".join(st["content"]), "reasoning": "".join(st["reasoning"])},
                             "finish_reason": st["finish"]}], "usage": usage,
                "adaptive": {"room": room, "thinking_budget": b["thinking_token_budget"],
                             "cut_at_soft_cap": st["stopped"] == "length", "cut_at_deadline": st["stopped"] == "deadline",
                             "answer_at": st["answer_at"], "past_soft_cap": n > args.adaptive_cap,
                             "completion_tokens": n}}

    LOGIT_BIAS = ({k: args.logit_bias for k in json.load(open(args.logit_bias_ids))["tokens"]} if args.logit_bias_ids else None)

    def with_bias(body):
        return dict(body, logit_bias=LOGIT_BIAS) if LOGIT_BIAS else body

    def post(body):
        """One chat request. A 400 for a prompt that leaves less than max_tokens of context (vLLM: "... contains N
        input tokens ...") is retried with max_tokens clamped to the room left (10-25: the 5 longest eval prompts got
        no answer at an 81,920 cap in a 98,304 context, in every run). The response then carries clamped_max_tokens.
        The time left before the hard deadline caps max_tokens too (clock_max_tokens; with --adaptive-cap the answer
        is then forced --adaptive-answer-tokens before that cap, so a shortened request still answers)."""
        n_in, last = 0, ""
        body = with_bias(body)
        for _ in range(4):
            clock = clock_tokens()
            sent = body
            if clock is not None and clock < body["max_tokens"]:
                if clock < 256:
                    raise DeadlineRefused("no time left for a request")
                sent = dict(body, max_tokens=clock)
                if args.adaptive_cap and not args.no_think:
                    sent["thinking_token_budget"] = min(body.get("thinking_token_budget") or clock,
                                                        max(256, clock - args.answer_tokens))
            try:
                resp, timer = open_bounded("/v1/chat/completions", sent)
                try:
                    with resp as r:
                        resp = json.load(r)
                except (OSError, ValueError) as e:
                    if remaining() <= 0:
                        raise DeadlineRefused("chat request cut at the hard deadline") from e
                    raise
                finally:
                    if timer is not None:
                        timer.cancel()
                if n_in:
                    resp["clamped_max_tokens"] = sent["max_tokens"]
                if sent is not body:
                    resp["clamped_max_tokens"] = resp["clock_max_tokens"] = sent["max_tokens"]
                return resp
            except urllib.error.HTTPError as e:
                if e.code != 400:
                    raise
                last = e.read().decode("utf-8", "replace")[:400]
                m = re.search(r"contains (at least )?(\d+) input tokens", last)
                if not m:
                    raise urllib.error.HTTPError(e.url, e.code, last[:300], e.headers, None) from None
                # 0.30 reports a lower bound ("at least N") when it tokenized only up to the room it was asked to leave
                n_in = max(int(m.group(2)) + 64, n_in + 1) if not m.group(1) else n_in + max(1024, (args.context_tokens - n_in) // 2)
                room = args.context_tokens - n_in - 64
                if room < max(256, args.min_useful_tokens // 2):
                    raise urllib.error.HTTPError(e.url, e.code, f"no room for the prompt: {last[:200]}", e.headers, None) from None
                body = dict(body, max_tokens=min(body["max_tokens"], room))
        raise RuntimeError(f"chat request refused (400) after clamping: {last}")

    def try2_messages(history, hist_tokens, followup, cap):
        """(messages, max_tokens) for an attempt's try 2 (Son, 24-Oct: every attempt with an answer gets one). The
        attempt's own conversation when it leaves room; otherwise the same conversation without the attempt's
        reasoning (prompt + its answer), since a first try that thought on in place to the context limit leaves no
        room for its follow-up. max_tokens < 2048 means no room either way."""
        room = args.context_tokens - hist_tokens - len(followup) // 2 - 2048
        if room >= min(cap, 8192):
            return history, min(cap, room), False
        slim = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in history]
        est = sum(len(m.get("content") or "") for m in slim) // 2  # chars / 2 overestimates JSON grid tokens
        return slim, min(cap, args.context_tokens - est - len(followup) // 2 - 2048), True

    def second_guess(t, j, a, history, first, hist_tokens):
        """Same-conversation follow-up asking for a different interpretation; its grid fills attempt_{a + 2}."""
        top = NVARC_TOP.get((t, j))
        if top is not None and top != frame.inverse(first):
            rec = {"task": t, "test_index": j, "attempt": a + 2, "second_guess": True,
                   "followup_skipped": "nvarc_top_differs", **frame.metadata()}
            with lock:
                if args.resume:
                    completed[f"{t}:{j}"]["second_done"] = True
                    publish()
                with open(out / "records.jsonl", "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(json.dumps(rec), flush=True)
            return
        if args.deadline_seconds and time.time() - t0 > args.deadline_seconds:
            return
        max_tokens = within_clock(args.second_guess_max_tokens)
        followup = self_check_prompt(ch[t]) if args.self_check else SECOND_GUESS
        if args.tail_priority == "finish":
            history, max_tokens, slim = try2_messages(history, hist_tokens, followup, max_tokens)
        else:
            max_tokens, slim = min(max_tokens, args.context_tokens - hist_tokens - len(followup) // 2 - 2048), False
        if max_tokens < 2048:
            if args.resume:
                with lock:
                    completed[f"{t}:{j}"]["second_done"] = True
                    publish()
            return
        msgs = history + [{"role": "user", "content": followup}]
        body = {"model": args.model, "messages": msgs, "max_tokens": max_tokens,
                "chat_template_kwargs": ({"enable_thinking": False} if args.no_think else {"reasoning_effort": args.effort}),
                "seed": args.seed_base + a + 500, **SAMPLING}
        rec = {"task": t, "test_index": j, "attempt": a + 2, "second_guess": True, "max_tokens": max_tokens,
               **frame.metadata(), "seed": body["seed"], **({"self_check": True} if args.self_check else {}),
               **({"slim_history": True} if slim else {})}
        started = time.time(); grid = None
        try:
            resp = post(body); c = resp["choices"][0]
            content = c["message"].get("content") or ""
            reasoning = c["message"].get("reasoning") or c["message"].get("reasoning_content") or ""
            grid = parse_grid(content)
            rec.update(finish=c.get("finish_reason"), usage=resp.get("usage"), parsed=grid is not None,
                       same_as_first=(grid == first), reasoning_chars=len(reasoning))
            if args.save_traces:
                (out / "traces").mkdir(exist_ok=True)
                with gzip.open(out / "traces" / f"{t}_{j}_a{a + 1}_sg.json.gz", "wt") as fh:
                    json.dump({"task": t, "test_index": j, "attempt": a + 2, "second_guess": True, "messages": msgs,
                               "reasoning": reasoning, "content": content, "finish": c.get("finish_reason")}, fh)
            grid, content, reasoning = repair_eos(rec, msgs, reasoning, content, grid, body["seed"])
            rec["same_as_first"] = grid == first
        except Exception as e:  # noqa: BLE001
            rec.update(error=repr(e)[:300])
        rec["seconds"] = round(time.time() - started, 1)
        final_grid = frame.record(rec, grid)
        with lock:
            key = f"attempt_{a + 2}"
            if grid is not None and grid != first and blank(sub[t][j].get(key)):
                sub[t][j][key] = final_grid
            if args.resume and "error" not in rec:
                completed[f"{t}:{j}"]["second_done"] = True
            publish()
            with open(out / "records.jsonl", "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)

    def late_launch(affordable):
        """A first pass that cannot finish before the deadline: fewer than --tail-min-tokens of decode time left (with
        --stream-tokens-per-second, fewer than --min-useful-tokens)."""
        if not args.hard_deadline_seconds:
            return False
        return affordable < (args.min_useful_tokens if args.stream_tokens_per_second > 0 else args.tail_min_tokens)

    def skip_record(t, j, a, affordable):
        with lock:
            with open(out / "records.jsonl", "a") as fh:
                fh.write(json.dumps({"task": t, "test_index": list(j) if isinstance(j, tuple) else j, "attempt": a + 1,
                                     "skipped": "insufficient_time", "affordable_tokens": affordable,
                                     **frame.metadata(), "seed": args.seed_base + a}) + "\n")

    def run_chain(t, idxs, a):
        """One output per request; requests after the first carry the earlier turns (reasoning + answer) as history."""
        messages, rule, hist_tokens = [], None, 0
        for k, j in enumerate(idxs):
            if args.deadline_seconds and time.time() - t0 > args.deadline_seconds:
                return
            saved = completed.get(f"{t}:{j}") if args.resume else None
            if saved is not None:
                messages, hist_tokens = saved["messages"], saved["hist_tokens"]
                if args.second_guess and messages and not saved["second_done"]:
                    second_guess(t, j, a, messages, saved["grid"], hist_tokens)
                continue
            max_tokens = within_clock(args.max_tokens)
            if late_launch(max_tokens):
                skip_record(t, j, a, max_tokens)
                return
            if args.rule_transfer:
                base = build_prompt(template, ch[t], j)
                if k == 0:
                    user = with_before_response(base, RULE_REQUEST)
                else:
                    user = with_before_response(base, RULE_HINT.format(rule=rule)) if rule else base
                msgs = [{"role": "user", "content": user}]
            else:
                if messages:
                    user = ("Now apply the same transformation to this new test input.\n\n--Test Input--\n"
                            f"{fmt(ch[t]['test'][j]['input'])}\n--End of Test Input--\n\n"
                            + ("Again give 'Answer 1:' and 'Answer 2:' grids (two different hypotheses).\n\n" if args.two_answers else "")
                            + "Your response:")
                else:
                    user = build_prompt(template, ch[t], j)
                msgs = messages + [{"role": "user", "content": user}]
            if len(msgs) > 1:  # history (prompt + earlier reasoning/answers) + max_tokens must fit the server context
                room = args.context_tokens - hist_tokens - len(user) // 2 - 2048  # chars/2 overestimates JSON grid tokens
                if min(args.chain_max_tokens, room) < args.min_useful_tokens // 2:  # no room: ask this input fresh
                    msgs = [{"role": "user", "content": build_prompt(template, ch[t], j)}]
                else:
                    max_tokens = min(max_tokens, args.chain_max_tokens, room)

            body = {"model": args.model, "messages": msgs, "max_tokens": max_tokens,
                    "chat_template_kwargs": ({"enable_thinking": False} if args.no_think else {"reasoning_effort": args.effort}),
                    "seed": args.seed_base + a, **SAMPLING}
            if args.top_logprobs:
                body["logprobs"] = True
                body["top_logprobs"] = args.top_logprobs
            rec = {"task": t, "test_index": j, "attempt": a + 1, "max_tokens": max_tokens, "chain_step": k,
                   **frame.metadata(), "seed": body["seed"]}
            started = time.time(); grid = None; grid2 = None
            try:
                if args.adaptive_cap:
                    # with history, the prompt is at least the earlier turn's prompt + completion + this input
                    resp = adaptive_post(body, True, cap=args.chain_max_tokens if len(msgs) > 1 else None,
                                         min_prompt=hist_tokens + len(user) // 2 if len(msgs) > 1 else 0)
                    rec["adaptive"] = resp["adaptive"]
                elif hedge_points:
                    resp = hedge_post(body)
                    rec["hedge"] = resp["hedge"]
                else:
                    resp = post(body)
                if resp.get("clamped_max_tokens"):
                    rec["max_tokens"] = resp["clamped_max_tokens"]
                c = resp["choices"][0]
                content = c["message"].get("content") or ""
                reasoning = c["message"].get("reasoning") or c["message"].get("reasoning_content") or ""
                answer_part = content.split("Rule:")[0] if args.rule_transfer and k == 0 else content
                grid = parse_grid(answer_part) or parse_grid(content)
                grid2 = None
                if args.two_answers:
                    grid, grid2 = parse_two(content)
                if args.program and c.get("finish_reason") == "stop":
                    grid, grid2 = apply_program(args, ch[t], ch[t]["test"][j]["input"], content, grid, rec)
                if args.rule_transfer and k == 0:
                    rule = extract_rule(content)
                    rec["rule_chars"] = len(rule or "")
                rec.update(finish=c.get("finish_reason"), usage=resp.get("usage"), parsed=grid is not None,
                           reasoning_chars=len(reasoning))
                if args.top_logprobs:
                    rec["conf"] = deepconf_summary(c.get("logprobs"))
                if args.save_traces:
                    (out / "traces").mkdir(exist_ok=True)
                    with gzip.open(out / "traces" / f"{t}_{j}_a{a + 1}.json.gz", "wt") as fh:
                        json.dump({"task": t, "test_index": j, "attempt": a + 1, "chain_step": k, "messages": msgs,
                                   "reasoning": reasoning, "content": content, "finish": c.get("finish_reason")}, fh)
                grid, content, reasoning = repair_eos(rec, msgs, reasoning, content, grid, body["seed"])
                grid, content = budget_rescue(rec, msgs, reasoning, grid, content)
                keep_capped(t, j, rec, msgs, reasoning, grid, content)
                u = rec.get("repair_usage") or resp.get("usage") or {}
                hist_tokens = (u.get("prompt_tokens") or 0) + (u.get("completion_tokens") or 0)
                # keep the turn as history only when it ended normally with an answer
                messages = (msgs + [{"role": "assistant", "content": content, "reasoning_content": reasoning}]
                            if grid is not None and rec.get("finish") == "stop" else [])
            except Exception as e:  # noqa: BLE001
                rec.update(error=repr(e)[:300]); messages = []
            rec["seconds"] = round(time.time() - started, 1)
            final_grid = frame.record(rec, grid, grid2)
            with lock:
                if grid is not None:
                    sub[t][j][f"attempt_{a + 1}"] = final_grid
                if (args.two_answers or args.program) and grid2 is not None and grid2 != grid:
                    sub[t][j][f"attempt_{a + 2}"] = frame.inverse(grid2)
                remember(t, j, grid, messages, hist_tokens)
                publish()
                with open(out / "records.jsonl", "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(json.dumps(rec), flush=True)
            if args.second_guess and messages:  # history is kept only for a stopped turn with a grid
                second_guess(t, j, a, messages, grid, hist_tokens)

    def run(job):
        t, j, a = job
        if (args.chain_tests or args.rule_transfer) and isinstance(j, tuple):
            return run_chain(t, j, a)
        saved = completed.get(f"{t}:{j}") if args.resume else None
        if saved is not None:
            if args.second_guess and saved["messages"] and not saved["second_done"]:
                second_guess(t, j, a, saved["messages"], saved["grid"], saved["hist_tokens"])
            return
        if args.deadline_seconds and time.time() - t0 > args.deadline_seconds:
            return
        max_tokens = within_clock(args.max_tokens)
        if late_launch(max_tokens):
            skip_record(t, j, a, max_tokens)
            return
        body = {"model": args.model, "messages": [{"role": "user", "content": (build_joint_prompt(template, ch[t], j) if isinstance(j, tuple)
                                                                else build_prompt(template, ch[t], j))}],
                "max_tokens": max_tokens,
                "chat_template_kwargs": ({"enable_thinking": False} if args.no_think else {"reasoning_effort": args.effort}),
                "seed": args.seed_base + a, **SAMPLING}
        if args.hint_file:
            body["messages"][0]["content"] = hinted_prompt(body["messages"][0]["content"], hints[t])
        if args.thinking_budget:
            body["thinking_token_budget"] = args.thinking_budget
        if args.top_logprobs:
            body["logprobs"] = True
            body["top_logprobs"] = args.top_logprobs
        req = urllib.request.Request(args.base_url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        started = time.time(); grid2 = None
        rec = {"task": t, "test_index": list(j) if isinstance(j, tuple) else j, "attempt": a + 1, "max_tokens": max_tokens,
               **frame.metadata(), "seed": body["seed"]}
        if args.hint_file:
            rec.update(seed=body["seed"], hint_sha256=hashlib.sha256(hints[t].encode()).hexdigest())
            with lock:
                with open(out / "requests.jsonl", "a") as fh:
                    fh.write(json.dumps({**rec, "launched_seconds": round(started - t0, 3)}) + "\n")
        try:
            if args.adaptive_cap and not isinstance(j, tuple):
                resp = adaptive_post(body, True)
                rec["adaptive"] = resp["adaptive"]
            elif hedge_points and not isinstance(j, tuple):
                resp = hedge_post(body)
                rec["hedge"] = resp["hedge"]
            else:
                resp = post(body)
            if resp.get("clamped_max_tokens"):
                rec["max_tokens"] = resp["clamped_max_tokens"]
            c = resp["choices"][0]
            content = c["message"].get("content") or ""
            if isinstance(j, tuple):
                grids = parse_joint(content, len(j))
                grid = dict(zip(j, grids))
                parsed = [g is not None for g in grids]
            else:
                grid = parse_grid(content)
                if args.two_answers:
                    grid, grid2 = parse_two(content)
                    rec["two_answers"] = grid2 is not None
                if args.program and c.get("finish_reason") == "stop":
                    grid, grid2 = apply_program(args, ch[t], ch[t]["test"][j]["input"], content, grid, rec)
                parsed = grid is not None
            reasoning_text = c["message"].get("reasoning") or c["message"].get("reasoning_content") or ""
            rec.update(finish=c.get("finish_reason"), usage=resp.get("usage"), parsed=parsed,
                       reasoning_chars=len(reasoning_text))
            if args.top_logprobs:
                rec["conf"] = deepconf_summary(c.get("logprobs"))
            if args.save_traces:
                (out / "traces").mkdir(exist_ok=True)
                tag = "-".join(map(str, j)) if isinstance(j, tuple) else j
                with gzip.open(out / "traces" / f"{t}_{tag}_a{a + 1}.json.gz", "wt") as fh:
                    json.dump({"task": t, "test_index": j, "attempt": a + 1, "messages": body["messages"],
                               "reasoning": c["message"].get("reasoning") or c["message"].get("reasoning_content"),
                               "content": c["message"].get("content"), "finish": c.get("finish_reason"),
                               **({"seed": body["seed"], "hint_sha256": rec["hint_sha256"],
                                   "usage": resp.get("usage"), "max_tokens": max_tokens} if args.hint_file else {})}, fh)
            if not isinstance(j, tuple):
                grid, content, reasoning_text = repair_eos(rec, body["messages"], reasoning_text, content, grid, body["seed"])
                grid, content = budget_rescue(rec, body["messages"], reasoning_text, grid, content)
                keep_capped(t, j, rec, body["messages"], reasoning_text, grid, content)
        except Exception as e:  # noqa: BLE001
            grid = None
            rec.update(error=repr(e)[:300])
        rec["seconds"] = round(time.time() - started, 1)
        final_grid = frame.record(rec, grid, grid2)
        with lock:
            if isinstance(grid, dict):
                for jj, g in final_grid.items():
                    if g is not None:
                        sub[t][jj][f"attempt_{a + 1}"] = g
            elif grid is not None:
                sub[t][j][f"attempt_{a + 1}"] = final_grid
                if (args.two_answers or args.program) and grid2 is not None and grid2 != grid:
                    sub[t][j][f"attempt_{a + 2}"] = frame.inverse(grid2)
            history = (body["messages"] + [{"role": "assistant", "content": content,
                                           "reasoning_content": reasoning_text}]
                       if grid is not None and rec.get("finish") == "stop" else [])
            usage = rec.get("usage") or {}
            remember(t, j, grid, history, (usage.get("prompt_tokens") or 0) + (usage.get("completion_tokens") or 0))
            publish()
            with open(out / "records.jsonl", "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
        if args.second_guess and not isinstance(j, tuple) and grid is not None and rec.get("finish") == "stop":
            u = rec.get("usage") or {}
            history = body["messages"] + [{"role": "assistant", "content": content, "reasoning_content": reasoning_text}]
            second_guess(t, j, a, history, grid, (u.get("prompt_tokens") or 0) + (u.get("completion_tokens") or 0))

    # Work queue: every lane takes the next main job; with --tail-pass a lane that finds the main queue empty takes a
    # tail attempt instead, so leftover clock (and the long tail of the main phase) is never idle.
    queue, qlock, main_done, inflight, tries = list(jobs), threading.Lock(), set(), set(), {}
    order = sorted({(t, j) for t, j, _ in pairs}, key=lambda x: (priority[x], task_sizes[x[0]]))
    top_fn = globals().get("nvarc_top_grids")
    gate_top = top_fn(args.nvarc_submission) if (top_fn and getattr(args, "nvarc_submission", None)) else {}

    def unit_outputs(j):
        return list(j) if isinstance(j, tuple) else [j]

    def tail_budget():
        return within_clock(args.max_tokens, args.tail_tokens_per_second)

    fails = {}  # (t, j) -> tail tries that ran no reasoning (transport/server errors, no room, deadline refusals)

    def can_try(k):
        """Tail tries left: completed tries count against --tail-max-tries; failures that ran no reasoning do not, but
        are bounded (max(3, --tail-max-tries) per output) so a permanent error is not retried forever."""
        return tries.get(k, 0) < args.tail_max_tries and fails.get(k, 0) < max(3, args.tail_max_tries)

    cands = collections.defaultdict(list)  # (t, j) -> [(grid json, source)] for tiered voting

    def first_info():
        """First-attempt token counts, first grids and follow-up grids from the journal (tiered tail order)."""
        info = {}
        path = out / "records.jsonl"
        if not path.is_file():
            return info
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("tail") or isinstance(r.get("test_index"), list):
                continue
            k = (r.get("task"), r.get("test_index"))
            d = info.setdefault(k, {})
            if r.get("second_guess"):
                d["followup"] = r.get("grid")
            elif r.get("attempt") == 1:
                u = r.get("usage") or {}
                d["tokens"] = u.get("completion_tokens") or 0
                d["think"] = (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or d["tokens"]
                d["grid"] = r.get("grid")
        return info

    # --tail-priority finish (Son, 23-Oct). An attempt is one independent run of an output; a try is one turn of an
    # attempt (try 1 its answer, try 2 the same conversation's "suppose your answer is wrong" follow-up). Attempt 1 is
    # the first pass (a resumed cut-off first pass is still attempt 1); attempts 2, 3, ... are fresh tail reruns.
    resumed_a1 = {}  # (t, j) -> attempt 1's answer when its resume (not the first request) gave it
    resumed_a1_try2 = {}  # (t, j) -> that resumed attempt 1's try 2
    tail_hist = collections.defaultdict(list)  # (t, j) -> [[try 1, try 2], ...] for attempts 2, 3, ...

    def finish_slots(k, info):
        """Slot 1 = attempt 1's try 1, slot 2 = attempt 2's try 1; when those two agree (or one is missing), the next
        distinct answer in the order attempt 1's try 2, attempt 2's try 2, then later attempts' tries."""
        d = info.get(k, {})
        a1 = d.get("grid") if not blank(d.get("grid")) else resumed_a1.get(k)
        hist = tail_hist.get(k, [])
        seq = [a1] + ([hist[0][0]] if hist else []) + [d.get("followup") if not blank(d.get("followup"))
                                                         else resumed_a1_try2.get(k)] + ([hist[0][1]] if hist else [])
        for h in hist[1:]:
            seq += h
        s1 = next((g for g in seq if not blank(g)), None)
        s2 = next((g for g in seq if not blank(g) and g != s1), None)
        return s1, s2

    def tail_followup(t, j, a_n, messages, first, hist_tokens):
        """Try 2 of a tail attempt: the same follow-up the first pass asks, in that attempt's conversation
        (hist_tokens: the attempt's prompt + completion tokens, as second_guess sizes it)."""
        followup = self_check_prompt(ch[t]) if args.self_check else SECOND_GUESS
        messages, max_tokens, slim = try2_messages(messages, hist_tokens, followup,
                                                   min(args.second_guess_max_tokens, tail_budget()))
        if max_tokens < 2048:
            return None
        msgs = messages + [{"role": "user", "content": followup}]
        body = {"model": args.model, "messages": msgs, "max_tokens": max_tokens,
                "chat_template_kwargs": ({"enable_thinking": False} if args.no_think else {"reasoning_effort": args.effort}),
                "seed": args.seed_base + 1000 * a_n + 500, **SAMPLING}
        rec = {"task": t, "test_index": j, "attempt": 2, "tail": True, "tail_attempt": a_n, "tail_followup": True,
               "second_guess": True, "max_tokens": max_tokens, **frame.metadata(), "seed": body["seed"],
               **({"slim_history": True} if slim else {})}
        started, grid = time.time(), None
        try:
            resp = post(body); c = resp["choices"][0]
            grid = parse_grid(c["message"].get("content") or "")
            rec.update(finish=c.get("finish_reason"), usage=resp.get("usage"), parsed=grid is not None,
                       same_as_first=(grid == first))
        except Exception as e:  # noqa: BLE001
            rec.update(error=repr(e)[:300])
        rec["seconds"] = round(time.time() - started, 1)
        final_grid = frame.record(rec, grid)
        return rec, (final_grid if grid is not None else None)

    def finish_record(t, j, rec, resumed, answer, history):
        """--tail-priority finish: book a tail request (a resume continues attempt 1; a fresh rerun is the next
        attempt), set both slots by finish_slots, and ask this attempt's try 2 (the follow-up) in the same lane
        whenever its try 1 answered (Son, 24-Oct: always a second try), unless NVARC's top answer differs from slot 1
        (the merge then never shows our slot 2)."""
        k = (t, j)

        def book(r):
            s1, s2 = finish_slots(k, first_info())
            slot = sub[t][j]
            new = [s1 if s1 is not None else slot["attempt_1"], s2 if s2 is not None else slot["attempt_2"]]
            if new != [slot["attempt_1"], slot["attempt_2"]]:
                r["filled"] = "slots"
            slot["attempt_1"], slot["attempt_2"] = new
            publish()
            with open(out / "records.jsonl", "a") as fh:
                fh.write(json.dumps(r) + "\n")
            print(json.dumps(r), flush=True)
            return s1, s2

        with lock:
            if rec.get("infra_failure"):  # no attempt ran: nothing to book in the attempt history
                rec["tail_attempt"] = None
                history = None
            elif resumed:
                if answer is not None:
                    resumed_a1[k] = answer
                rec["tail_attempt"] = 1
            else:
                tail_hist[k].append([answer, None])
                rec["tail_attempt"] = len(tail_hist[k]) + 1
            s1, s2 = book(rec)
            top = gate_top.get(k)
            need = history is not None and args.second_guess and (top is None or top == s1)
        if need:
            a_n = rec["tail_attempt"]
            u = rec.get("usage") or {}
            res = tail_followup(t, j, a_n, history, answer, (u.get("prompt_tokens") or 0) + (u.get("completion_tokens") or 0))
            if res is not None:
                frec, g2 = res
                with lock:
                    if a_n == 1:
                        resumed_a1_try2[k] = g2
                    else:
                        tail_hist[k][a_n - 2][1] = g2
                    book(frec)

    def tiered_candidate():
        info = first_info()
        def ok(t, j):
            return (t, j) in main_done and (t, j) not in inflight and can_try((t, j))
        tiers = (
            lambda t, j, s, d: blank(s["attempt_1"]),
            lambda t, j, s, d: not blank(s["attempt_1"]) and d.get("tokens", 0) >= 60000,
            lambda t, j, s, d: not blank(s["attempt_1"]) and 0 < d.get("tokens", 0) < 15000,
            lambda t, j, s, d: not blank(s["attempt_1"]) and d.get("followup") is not None
                               and d.get("followup") != d.get("grid"),
            lambda t, j, s, d: not blank(s["attempt_1"]) and blank(s["attempt_2"]),
        )
        with lock:
            for n, test in enumerate(tiers):
                for t, j in order:
                    if ok(t, j) and test(t, j, sub[t][j], info.get((t, j), {})):
                        return t, j, (1 if n == 0 else 2)
        return None

    def short_candidate():
        info = first_info()
        with lock:
            ok = [(t, j) for t, j in order if (t, j) in main_done and (t, j) not in inflight
                  and can_try((t, j))]
            answered = [k for k in ok if not blank(sub[k[0]][k[1]]["attempt_1"])]
            if answered:  # fewest reruns first, then shortest first answer
                t, j = min(answered, key=lambda k: (tries.get(k, 0), info.get(k, {}).get("tokens", 0)))
                return t, j, 2
            if ok:
                t, j = ok[0]
                return t, j, 1
        return None

    def finish_candidate():
        """Son, 23-Oct: keep playing each output until it has an answer, then second attempts shortest first.
        1) An output with no answer: a cut-off first pass continues its own reasoning (--tail-resume; it needs a free
        --long-lanes slot), an errored or twice-capped one starts over.
        2) Once no unanswered output can launch, free lanes take second attempts of answered outputs in min-heap order
        of (attempts so far, first-pass thinking tokens, task size): fewest thinking tokens first, every answered output
        before any gets a third attempt. A third (and later) attempt only goes to an output whose slot 2 still has no
        answer distinct from slot 1 (finish_slots). Skipped: outputs whose NVARC top answer differs from our slot 1,
        since the merge then fills slot 2 with NVARC's top and nothing we rerun can reach the submission. The lists
        are a few hundred outputs, so a scan per launch."""
        info = first_info()
        with lock:
            ok = [(t, j) for t, j in order if (t, j) in main_done and (t, j) not in inflight
                  and can_try((t, j))]
            for t, j in ok:
                if blank(sub[t][j]["attempt_1"]) and not ((t, j) in capped and long_full()):
                    return t, j, 1

            def useful(k):
                slot = sub[k[0]][k[1]]
                top = gate_top.get(k)
                if blank(slot["attempt_1"]) or (top is not None and top != slot["attempt_1"]):
                    return False
                return not tail_hist.get(k) or blank(slot["attempt_2"])

            answered = [k for k in ok if useful(k)]
            if answered:
                t, j = min(answered, key=lambda k: (len(tail_hist.get(k, ())), info.get(k, {}).get("think", 0),
                                                    task_sizes[k[0]]))
                return t, j, 2
        return None

    def tail_candidate():
        if tail_budget() < args.tail_min_tokens:
            return None
        if args.tail_priority == "tiered":
            return tiered_candidate()
        if args.tail_priority == "short":
            return short_candidate()
        if args.tail_priority == "finish":
            return finish_candidate()
        with lock:
            for want in ("attempt_1", "attempt_2"):
                for t, j in order:
                    if (t, j) not in main_done or (t, j) in inflight or not can_try((t, j)):
                        continue
                    slot = sub[t][j]
                    if want == "attempt_1" and blank(slot["attempt_1"]):
                        return t, j, 1
                    if want == "attempt_2" and not blank(slot["attempt_1"]) and blank(slot["attempt_2"]):
                        top = gate_top.get((t, j))
                        if top is not None and top != slot["attempt_1"]:  # the merge fills slot 2 with NVARC's top
                            continue
                        return t, j, 2
        return None

    def tail_run(t, j, which):
        n = tries.get((t, j), 1) - 1  # next_item already counted this try
        max_tokens = tail_budget()
        body = {"model": args.model, "messages": [{"role": "user", "content": build_prompt(template, ch[t], j)}],
                "max_tokens": max_tokens,
                "chat_template_kwargs": ({"enable_thinking": False} if args.no_think else {"reasoning_effort": args.effort}),
                "seed": args.seed_base + 1000 * (n + 1) + 100 * which,
                **SAMPLING}
        rec = {"task": t, "test_index": j, "attempt": which, "tail": True, "tail_try": n + 1, "max_tokens": max_tokens,
               **frame.metadata(), "seed": body["seed"], "launched_seconds": round(time.time() - t0, 1)}
        started, grid = time.time(), None
        with lock:
            saved = capped.pop((t, j), None) if which == 1 and blank(sub[t][j]["attempt_1"]) else None
            branch = branchable.pop((t, j), None) if saved is None and not blank(sub[t][j]["attempt_1"]) else None
        long_held = False
        if saved is not None and args.long_lanes:
            long_held = long_enter()
            if not long_held:  # another lane took the last long slot first: hand the try back
                with lock:
                    capped[(t, j)] = saved
                    tries[(t, j)] = n  # next_item counted this try; n is the count before it
                return
        try:
            if saved is not None:
                grid = resume_capped(rec, saved, max_tokens)
            elif branch is not None:
                grid = resume_capped(rec, branch, max_tokens, drop=args.tail_branch)
            else:
                if args.adaptive_cap:
                    resp = adaptive_post(body, False, cap=max_tokens)
                    rec["adaptive"] = resp["adaptive"]
                else:
                    resp = post(body)
                c = resp["choices"][0]
                content = c["message"].get("content") or ""
                reasoning = c["message"].get("reasoning") or c["message"].get("reasoning_content") or ""
                grid = parse_grid(content)
                rec.update(finish=c.get("finish_reason"), usage=resp.get("usage"), parsed=grid is not None,
                           reasoning_chars=len(reasoning))
                grid, content, reasoning = repair_eos(rec, body["messages"], reasoning, content, grid, body["seed"])
                grid, content = budget_rescue(rec, body["messages"], reasoning, grid, content)
        except Exception as e:  # noqa: BLE001
            rec.update(error=repr(e)[:300])
            if isinstance(e, DeadlineRefused):
                rec["deadline"] = True
        finally:
            if long_held:
                long_exit()
        rec["seconds"] = round(time.time() - started, 1)
        if "error" in rec or rec.get("finish") in ("no_room", "too_short"):
            # an infrastructure failure (transport/server error, deadline refusal) or a resume/branch with no room ran
            # no reasoning attempt: it hands its try back (bounded by fails) and keeps a capped output's reasoning
            rec["infra_failure"] = True
            with lock:
                tries[(t, j)] = n
                fails[(t, j)] = fails.get((t, j), 0) + 1
                if "error" in rec and saved is not None:
                    retry = saved.pop("retry", {})
                    capped[(t, j)] = {**saved, **retry}
                if "error" in rec and branch is not None:
                    branchable[(t, j)] = branch
        final_grid = frame.record(rec, grid, None)
        if args.tail_priority == "finish":
            history = None
            if grid is not None and rec.get("finish") == "stop":
                if saved is None and branch is None:
                    history = body["messages"] + [{"role": "assistant", "content": content, "reasoning_content": reasoning}]
                elif branch is not None:  # a --tail-branch attempt: its prompt and answer (its reasoning was cut)
                    after = branch.get("continued", "").partition("</think>")[2]
                    history = branch["messages"] + [{"role": "assistant", "content": after.split("<|im_end|>", 1)[0]}]
                else:  # attempt 1 finished by its resume: its prompt, all of its reasoning and the answer
                    think, _, after = saved.get("continued", "").partition("</think>")
                    history = saved["messages"] + [{"role": "assistant", "content": after.split("<|im_end|>", 1)[0],
                                                    "reasoning_content": saved["reasoning"] + think}]
            finish_record(t, j, rec, saved is not None, final_grid if grid is not None else None, history)
            return
        with lock:
            slot = sub[t][j]
            if grid is not None and args.tail_priority in ("tiered", "short") and not blank(slot["attempt_1"]):
                # vote among the first answer, the follow-up (slot 2 if filled) and every tail rerun; slot 1 ties keep
                # the first answer, slot 2 ties prefer independent reruns over the follow-up
                c = cands[(t, j)]
                if not c:
                    c.append((json.dumps(slot["attempt_1"]), "first"))
                    if not blank(slot["attempt_2"]):
                        c.append((json.dumps(slot["attempt_2"]), "followup"))
                c.append((json.dumps(final_grid), "rerun"))
                counts = collections.Counter(g for g, _ in c)
                rank = {"first": 0, "rerun": 1, "followup": 2}
                best = {}
                for g, src in c:
                    best[g] = min(best.get(g, 9), rank[src])
                order1 = sorted(counts, key=lambda g: (-counts[g], best[g]))
                new1 = json.loads(order1[0])
                rest = [g for g in order1[1:]]
                new2 = json.loads(rest[0]) if rest else slot["attempt_2"]
                top = gate_top.get((t, j))
                if top is not None and top != new1:  # slot 2 stays NVARC's in the merge
                    new2 = slot["attempt_2"]
                if new1 != slot["attempt_1"] or new2 != slot["attempt_2"]:
                    rec["filled"] = "vote"
                slot["attempt_1"], slot["attempt_2"] = new1, new2
                rec["votes"] = dict(counts.most_common(3)) if len(counts) <= 3 else len(counts)
            elif grid is not None:
                if which == 1 and blank(slot["attempt_1"]):
                    slot["attempt_1"] = final_grid; rec["filled"] = "attempt_1"
                elif not blank(slot["attempt_1"]) and final_grid != slot["attempt_1"] \
                        and blank(slot["attempt_2"]):
                    slot["attempt_2"] = final_grid; rec["filled"] = "attempt_2"
            publish()
            with open(out / "records.jsonl", "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)

    def next_item():
        with qlock:
            if errors:  # a lane failed: take no new work (ThreadPoolExecutor.map semantics)
                return None
            if queue:
                return "main", queue.pop(0)
            if not args.tail_pass:
                return None
            cand = tail_candidate()
            if cand is None:
                return None
            t, j, which = cand
            with lock:
                inflight.add((t, j)); tries[(t, j)] = tries.get((t, j), 0) + 1
            return "tail", cand

    def worker():
        try:
            lane()
        except BaseException as e:  # noqa: BLE001  re-raised in the main thread after all lanes stop
            errors.append(e)

    def lane():
        while True:
            item = next_item()
            if item is None:
                # with --tail-pass, wait while other lanes still run: their outputs can become tail work
                if args.tail_pass and any(job_thread_busy.values()) and tail_budget() >= args.tail_min_tokens:
                    time.sleep(15)
                    continue
                return
            kind, x = item
            idx = threading.get_ident()
            job_thread_busy[idx] = True
            ctx.task = x[0]  # every request this lane makes until the next item is for this task (--dp-affinity)
            try:
                if kind == "main":
                    run(x)
                    with lock:
                        for jj in unit_outputs(x[1]):
                            main_done.add((x[0], jj))
                else:
                    try:
                        tail_run(*x)
                    except Exception as e:  # noqa: BLE001  the first pass is banked: a tail fault skips one item
                        print(json.dumps({"tail_error": repr(e)[:300], "task": x[0], "test_index": x[1]}), flush=True)
                    finally:
                        with lock:
                            inflight.discard((x[0], x[1]))
            finally:
                job_thread_busy[idx] = False
                ctx.task = None

    job_thread_busy, errors = {}, []
    threads = [threading.Thread(target=worker, daemon=True) for _ in range(args.concurrency)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    if errors:
        raise errors[0]
    print("done in", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
