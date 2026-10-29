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
import heapq
import json
import random
import re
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
        if cur:
            out.append([[int(c) for c in r] for r in cur])
        cur = [t] if t.isdigit() else []
    return out


def all_grids(text):
    if GRID_FORMAT == "digits":
        blocks = digit_blocks(text)
        if blocks:
            return blocks
    out = []
    for m in re.finditer(r"\[\s*\[[\d,\s\[\]]*\]\s*\]", text or ""):
        try:
            g = json.loads(m.group(0))
        except ValueError:
            continue
        if g and all(isinstance(r, list) and r and all(isinstance(x, int) for x in r) for r in g) and len({len(r) for r in g}) == 1:
            out.append(g)
    return out


def parse_first_grid(text):
    grids = all_grids(text)
    return grids[0] if grids else None


def parse_grid(text):
    """Last well-formed 2D integer grid in the text (JSON list of lists, or digit rows with --grid-format digits)."""
    if GRID_FORMAT == "digits":
        blocks = digit_blocks(text)
        if blocks:
            return blocks[-1]
    best = None
    for m in re.finditer(r"\[\s*\[[\d,\s\[\]]*\]\s*\]", text or ""):
        try:
            g = json.loads(m.group(0))
        except ValueError:
            continue
        if g and all(isinstance(r, list) and r and all(isinstance(x, int) for x in r) for r in g) and len({len(r) for r in g}) == 1:
            best = g
    return best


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


def main():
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
    ap.add_argument("--deadline-seconds", type=int, default=0, help="stop launching new requests after this")
    ap.add_argument("--targets", default=None, help="JSON list of [task_id, test_index]; default = every test input")
    ap.add_argument("--hard-deadline-seconds", type=int, default=0,
                    help="wall clock at which the caller kills this process; with --stream-tokens-per-second, late "
                         "launches get a cap they can finish and launches that could not reach --min-useful-tokens are skipped")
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
    ap.add_argument("--self-check", action="store_true",
                    help="with --second-guess: the follow-up turn verifies the rule on the largest training example and "
                         "repairs the test grid (SELF_CHECK) instead of asking for an alternative interpretation")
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
    ap.add_argument("--tail-priority", choices=["basic", "tiered", "short"], default="basic",
                    help="tiered: re-run no-answer outputs, then answers after >=60k tokens, then <15k-token answers, then first/follow-up disagreements, then empty second slots; reruns of answered outputs vote with the first answer and follow-up. "
                         "short (Son, 23-Oct): every output that finished its first pass goes into a min-heap keyed (retries so far, first-answer tokens, task size) and each free lane pops the cheapest rerun: all second tries before any third, shortest first answers first, outputs with no answer last (GH200 run pairs: rerun solves per M tokens 5.4 / 3.4 / 2.1 / 2.0 / 1.8 for first answers under 15k / 15-40k / 40-64k / over 64k tokens / no answer); reruns vote like tiered (a matching rerun confirms, a different one takes slot 2)")
    ap.add_argument("--adaptive-cap", type=int, default=0,
                    help="(Son, 22-Oct) stream each main and tail request with room to the context limit and the answer "
                         "forced before it (thinking_token_budget; needs the server's --reasoning-config); a main request "
                         "is cut at this many generated tokens only while fresh main jobs still wait, else it keeps "
                         "thinking in place (no re-read)")
    ap.add_argument("--adaptive-answer-tokens", type=int, default=4096,
                    help="with --adaptive-cap: tokens left for the forced answer after the thinking budget")
    args = ap.parse_args()
    if args.resume and (args.attempts != 1 or args.augment != "none" or args.color_perm is not None
                        or args.joint_tests or args.rule_transfer or args.hint_file or args.two_answers
                        or args.repair_on_eos):
        ap.error("--resume supports identity-frame, single-attempt direct/chain tests and second guesses")
    if (args.second_guess or args.two_answers) and args.attempts != 1:
        ap.error("--second-guess/--two-answers fill attempt_2 and need --attempts 1")
    if args.second_guess and args.two_answers:
        ap.error("--second-guess and --two-answers both fill attempt_2")
    if args.repair_on_eos and (args.joint_tests or args.two_answers):
        ap.error("--repair-on-eos requires single-output requests (no --joint-tests/--two-answers)")
    if not 0 < args.repair_max_tokens <= 4096:
        ap.error("--repair-max-tokens must be 1..4096")
    if args.hint_file and any((args.joint_tests, args.chain_tests, args.rule_transfer, args.second_guess, args.two_answers)):
        ap.error("--hint-file requires independent single-output requests")
    global GRID_FORMAT, EXTRA_INSTRUCTION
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
    sub = {t: [{"attempt_1": [[0]], "attempt_2": [[0]]} for _ in ch[t]["test"]] for t in {p[0] for p in pairs}}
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
        if saved.get("schema") != "arc2-direct-resume-v1" or saved.get("binding") != binding:
            ap.error("resume checkpoint does not match this challenge/prompt/client configuration")
        sub, completed = saved["submission"], saved["completed"]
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
    lock = threading.Lock()
    t0 = time.time()

    def publish():
        # The checkpoint is authoritative on restart, including an answer whose
        # journal append or public bank publication was interrupted.
        if args.resume:
            atomic_json(resume_path, {"schema": "arc2-direct-resume-v1", "binding": binding,
                                     "submission": sub, "completed": completed})
        atomic_json(out / "submission.json", sub)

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

    def repair_eos(rec, msgs, reasoning, content, grid, seed):
        """Opt-in only: effective usage/parsed reflect both requests; initial fields retain provenance."""
        if not args.repair_on_eos or grid is not None or rec.get("finish") != "stop":
            return grid, content, reasoning
        if args.deadline_seconds and time.time() - t0 >= args.deadline_seconds:
            rec.update(repair_requested=False, repair_skipped="launch_deadline")
            return grid, content, reasoning
        timeout = 300
        if args.hard_deadline_seconds:
            timeout = min(timeout, args.hard_deadline_seconds - (time.time() - t0))
            if timeout <= 0:
                rec.update(repair_requested=False, repair_skipped="hard_deadline")
                return grid, content, reasoning
        result = repair_client.repair(msgs, reasoning, parse_grid, max_tokens=args.repair_max_tokens,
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

    def post(body):
        req = urllib.request.Request(args.base_url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=86400) as r:
            return json.load(r)

    def tokenize_info(messages):
        """(prompt tokens, server max_model_len) for a chat request, from the server's own template."""
        b = {"model": args.model, "messages": messages, "add_generation_prompt": True,
             "chat_template_kwargs": ({"enable_thinking": False} if args.no_think else {"reasoning_effort": args.effort})}
        req = urllib.request.Request(args.base_url + "/tokenize", data=json.dumps(b).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            d = json.load(r)
        return int(d["count"]), int(d.get("max_model_len") or args.context_tokens)

    def adaptive_post(body, soft, cap=None):
        """--adaptive-cap: one streamed request with room to the context limit and the answer forced before it. soft
        (main phase): cut at --adaptive-cap generated tokens while fresh main jobs still wait (finish "length", as
        the plain cap); once the main queue is empty the request keeps thinking in place. cap: at most this many
        tokens (tail reruns). Closing the stream aborts the request on the server. Returns post()'s response shape."""
        n_prompt, max_len = tokenize_info(body["messages"])
        limit = min(args.context_tokens, max_len)

        def request(n_in):
            room = limit - n_in - 64
            if cap is not None:
                room = min(room, cap)
            room = max(1, room)
            b = dict(body, max_tokens=room, stream=True,
                     stream_options={"include_usage": True, "continuous_usage_stats": True},
                     thinking_token_budget=max(256, room - args.adaptive_answer_tokens))
            req = urllib.request.Request(args.base_url + "/v1/chat/completions", data=json.dumps(b).encode(),
                                         headers={"Content-Type": "application/json"})
            return b, room, urllib.request.urlopen(req, timeout=86400)

        try:
            b, room, resp = request(n_prompt)
        except urllib.error.HTTPError as e:
            # 23-Oct eval60: /tokenize undercounts a chain step's history (its earlier turn's reasoning), so the room
            # overshot the context and the server refused it (400); its message states the real input count
            if e.code != 400:
                raise
            text = e.read().decode("utf-8", "replace")
            m = (re.search(r"(\d+) input tokens", text) or re.search(r"\((\d+) in the messages", text)
                 or re.search(r"prompt[^0-9]{0,40}(\d+)", text))
            n_real = int(m.group(1)) if m else n_prompt + (limit - n_prompt) // 2
            b, room, resp = request(max(n_real, n_prompt + 1))
        content, reasoning, finish, usage, n, cut = [], [], None, {}, 0, False
        with resp as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("usage"):
                    usage = chunk["usage"]
                    n = usage.get("completion_tokens") or n
                for c in chunk.get("choices") or []:
                    d = c.get("delta") or {}
                    if d.get("content"):
                        content.append(d["content"])
                    rd = d.get("reasoning") or d.get("reasoning_content")
                    if rd:
                        reasoning.append(rd)
                    if c.get("finish_reason"):
                        finish = c["finish_reason"]
                if soft and finish is None and n >= args.adaptive_cap and queue:
                    cut, finish = True, "length"
                    break
        if not usage:
            usage = {"prompt_tokens": n_prompt, "completion_tokens": n, "total_tokens": n_prompt + n}
        return {"choices": [{"message": {"content": "".join(content), "reasoning": "".join(reasoning)},
                             "finish_reason": finish}], "usage": usage,
                "adaptive": {"room": room, "thinking_budget": b["thinking_token_budget"], "cut_at_soft_cap": cut,
                             "past_soft_cap": n > args.adaptive_cap, "completion_tokens": n}}

    def second_guess(t, j, a, history, first, hist_tokens):
        """Same-conversation follow-up asking for a different interpretation; its grid fills attempt_{a + 2}."""
        if args.deadline_seconds and time.time() - t0 > args.deadline_seconds:
            return
        max_tokens = args.second_guess_max_tokens
        if args.hard_deadline_seconds and args.stream_tokens_per_second > 0:
            remaining = args.hard_deadline_seconds - (time.time() - t0)
            max_tokens = min(max_tokens, int(remaining * 0.95 * args.stream_tokens_per_second))
        followup = self_check_prompt(ch[t]) if args.self_check else SECOND_GUESS
        max_tokens = min(max_tokens, args.context_tokens - hist_tokens - len(followup) // 2 - 2048)
        if max_tokens < 2048:
            if args.resume:
                with lock:
                    completed[f"{t}:{j}"]["second_done"] = True
                    publish()
            return
        msgs = history + [{"role": "user", "content": followup}]
        body = {"model": args.model, "messages": msgs, "max_tokens": max_tokens,
                "chat_template_kwargs": ({"enable_thinking": False} if args.no_think else {"reasoning_effort": args.effort}),
                "seed": args.seed_base + a + 500, **({"temperature": args.temperature} if args.temperature is not None else {})}
        rec = {"task": t, "test_index": j, "attempt": a + 2, "second_guess": True, "max_tokens": max_tokens,
               **frame.metadata(), "seed": body["seed"], **({"self_check": True} if args.self_check else {})}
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
            if grid is not None and grid != first and sub[t][j].get(key) in (None, [[0]]):  # [[0]] = placeholder
                sub[t][j][key] = final_grid
            if args.resume and "error" not in rec:
                completed[f"{t}:{j}"]["second_done"] = True
            publish()
            with open(out / "records.jsonl", "a") as fh:
                fh.write(json.dumps({**rec, "t_done": round(time.time() - t0, 1)}) + "\n")  # client clock: time to cover every puzzle
            print(json.dumps(rec), flush=True)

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
            max_tokens = args.max_tokens
            if args.hard_deadline_seconds and args.stream_tokens_per_second > 0:
                remaining = args.hard_deadline_seconds - (time.time() - t0)
                max_tokens = min(args.max_tokens, int(remaining * 0.95 * args.stream_tokens_per_second))
                if max_tokens < args.min_useful_tokens:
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
                    "seed": args.seed_base + a, **({"temperature": args.temperature} if args.temperature is not None else {})}
            if args.top_logprobs:
                body["logprobs"] = True
                body["top_logprobs"] = args.top_logprobs
            rec = {"task": t, "test_index": j, "attempt": a + 1, "max_tokens": max_tokens, "chain_step": k,
                   **frame.metadata(), "seed": body["seed"]}
            started = time.time(); grid = None; grid2 = None
            try:
                if args.adaptive_cap:
                    resp = adaptive_post(body, soft=True)
                    rec["adaptive"] = resp.get("adaptive")
                else:
                    resp = post(body)
                c = resp["choices"][0]
                content = c["message"].get("content") or ""
                reasoning = c["message"].get("reasoning") or c["message"].get("reasoning_content") or ""
                answer_part = content.split("Rule:")[0] if args.rule_transfer and k == 0 else content
                grid = parse_grid(answer_part) or parse_grid(content)
                grid2 = None
                if args.two_answers:
                    grid, grid2 = parse_two(content)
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
                if args.two_answers and grid2 is not None and grid2 != grid:
                    sub[t][j][f"attempt_{a + 2}"] = frame.inverse(grid2)
                remember(t, j, grid, messages, hist_tokens)
                publish()
                with open(out / "records.jsonl", "a") as fh:
                    fh.write(json.dumps({**rec, "t_done": round(time.time() - t0, 1)}) + "\n")  # client clock: time to cover every puzzle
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
        max_tokens = args.max_tokens
        if args.hard_deadline_seconds and args.stream_tokens_per_second > 0:
            remaining = args.hard_deadline_seconds - (time.time() - t0)
            max_tokens = min(args.max_tokens, int(remaining * 0.95 * args.stream_tokens_per_second))
            if max_tokens < args.min_useful_tokens:
                with lock:
                    with open(out / "records.jsonl", "a") as fh:
                        fh.write(json.dumps({"task": t, "test_index": list(j) if isinstance(j, tuple) else j, "attempt": a + 1, "skipped": "insufficient_time",
                                             "affordable_tokens": max_tokens, **frame.metadata(),
                                             "seed": args.seed_base + a}) + "\n")
                return
        body = {"model": args.model, "messages": [{"role": "user", "content": (build_joint_prompt(template, ch[t], j) if isinstance(j, tuple)
                                                                else build_prompt(template, ch[t], j))}],
                "max_tokens": max_tokens,
                "chat_template_kwargs": ({"enable_thinking": False} if args.no_think else {"reasoning_effort": args.effort}),
                "seed": args.seed_base + a, **({"temperature": args.temperature} if args.temperature is not None else {})}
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
                resp = adaptive_post(body, soft=True)
                rec["adaptive"] = resp.get("adaptive")
            else:
                with urllib.request.urlopen(req, timeout=86400) as r:
                    resp = json.load(r)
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
                if args.two_answers and grid2 is not None and grid2 != grid:
                    sub[t][j][f"attempt_{a + 2}"] = frame.inverse(grid2)
            history = (body["messages"] + [{"role": "assistant", "content": content,
                                           "reasoning_content": reasoning_text}]
                       if grid is not None and rec.get("finish") == "stop" else [])
            usage = rec.get("usage") or {}
            remember(t, j, grid, history, (usage.get("prompt_tokens") or 0) + (usage.get("completion_tokens") or 0))
            publish()
            with open(out / "records.jsonl", "a") as fh:
                fh.write(json.dumps({**rec, "t_done": round(time.time() - t0, 1)}) + "\n")  # client clock: time to cover every puzzle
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
        if not args.hard_deadline_seconds:
            return args.max_tokens
        remaining = args.hard_deadline_seconds - (time.time() - t0) - 30
        return min(args.max_tokens, int(remaining * 0.95 * args.tail_tokens_per_second))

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
                d["tokens"] = (r.get("usage") or {}).get("completion_tokens") or 0
                d["grid"] = r.get("grid")
        return info

    def tiered_candidate():
        info = first_info()
        def ok(t, j):
            return (t, j) in main_done and (t, j) not in inflight and tries.get((t, j), 0) < args.tail_max_tries
        tiers = (
            lambda t, j, s, d: s["attempt_1"] in (None, [[0]]),
            lambda t, j, s, d: s["attempt_1"] not in (None, [[0]]) and d.get("tokens", 0) >= 60000,
            lambda t, j, s, d: s["attempt_1"] not in (None, [[0]]) and 0 < d.get("tokens", 0) < 15000,
            lambda t, j, s, d: s["attempt_1"] not in (None, [[0]]) and d.get("followup") is not None
                               and d.get("followup") != d.get("grid"),
            lambda t, j, s, d: s["attempt_1"] not in (None, [[0]]) and s["attempt_2"] in (None, [[0]]),
        )
        with lock:
            for n, test in enumerate(tiers):
                for t, j in order:
                    if ok(t, j) and test(t, j, sub[t][j], info.get((t, j), {})):
                        return t, j, (1 if n == 0 else 2)
        return None

    retry_heap, heaped = [], set()

    def short_candidate():
        """--tail-priority short: the cheapest rerun from the min-heap; an output re-enters with one more retry as
        soon as it is chosen, and leaves the heap once it has had --tail-max-tries reruns."""
        info = first_info()
        with lock:
            for t, j in order:
                if (t, j) in main_done and (t, j) not in heaped:
                    answered = sub[t][j]["attempt_1"] not in (None, [[0]])
                    toks = info.get((t, j), {}).get("tokens", 0) if answered else 2 * args.max_tokens
                    heapq.heappush(retry_heap, (0, toks, task_sizes[t], t, j))
                    heaped.add((t, j))
            busy = []
            pick = None
            while retry_heap:
                item = heapq.heappop(retry_heap)
                n, toks, size, t, j = item
                if tries.get((t, j), 0) >= args.tail_max_tries:
                    continue
                if (t, j) in inflight:
                    busy.append(item)
                    continue
                heapq.heappush(retry_heap, (n + 1, toks, size, t, j))
                pick = (t, j, 1 if sub[t][j]["attempt_1"] in (None, [[0]]) else 2)
                break
            for item in busy:
                heapq.heappush(retry_heap, item)
            return pick

    def tail_candidate():
        if tail_budget() < args.tail_min_tokens:
            return None
        if args.tail_priority == "tiered":
            return tiered_candidate()
        if args.tail_priority == "short":
            return short_candidate()
        with lock:
            for want in ("attempt_1", "attempt_2"):
                for t, j in order:
                    if (t, j) not in main_done or (t, j) in inflight or tries.get((t, j), 0) >= args.tail_max_tries:
                        continue
                    slot = sub[t][j]
                    if want == "attempt_1" and slot["attempt_1"] in (None, [[0]]):
                        return t, j, 1
                    if want == "attempt_2" and slot["attempt_1"] not in (None, [[0]]) and slot["attempt_2"] in (None, [[0]]):
                        top = gate_top.get((t, j))
                        if top is not None and top != slot["attempt_1"]:  # the merge fills slot 2 with NVARC's top
                            continue
                        return t, j, 2
        return None

    def tail_run(t, j, which):
        n = tries.get((t, j), 0)
        max_tokens = tail_budget()
        body = {"model": args.model, "messages": [{"role": "user", "content": build_prompt(template, ch[t], j)}],
                "max_tokens": max_tokens,
                "chat_template_kwargs": ({"enable_thinking": False} if args.no_think else {"reasoning_effort": args.effort}),
                "seed": args.seed_base + 1000 * (n + 1) + 100 * which,
                **({"temperature": args.temperature} if args.temperature is not None else {})}
        rec = {"task": t, "test_index": j, "attempt": which, "tail": True, "tail_try": n + 1, "max_tokens": max_tokens,
               **frame.metadata(), "seed": body["seed"], "launched_seconds": round(time.time() - t0, 1)}
        started, grid = time.time(), None
        try:
            if args.adaptive_cap:  # the main queue is empty here: room to the limit (and the clock), answer forced
                left = args.hard_deadline_seconds - (time.time() - t0) - 30 if args.hard_deadline_seconds else None
                resp = adaptive_post(body, soft=False,
                                     cap=int(left * 0.95 * args.tail_tokens_per_second) if left else None)
                rec["max_tokens"] = resp["adaptive"]["room"]
                rec["adaptive"] = resp.get("adaptive")
            else:
                resp = post(body)
            c = resp["choices"][0]
            content = c["message"].get("content") or ""
            reasoning = c["message"].get("reasoning") or c["message"].get("reasoning_content") or ""
            grid = parse_grid(content)
            rec.update(finish=c.get("finish_reason"), usage=resp.get("usage"), parsed=grid is not None,
                       reasoning_chars=len(reasoning))
            grid, content, reasoning = repair_eos(rec, body["messages"], reasoning, content, grid, body["seed"])
        except Exception as e:  # noqa: BLE001
            rec.update(error=repr(e)[:300])
        rec["seconds"] = round(time.time() - started, 1)
        final_grid = frame.record(rec, grid, None)
        with lock:
            slot = sub[t][j]
            if grid is not None and args.tail_priority in ("tiered", "short") and slot["attempt_1"] not in (None, [[0]]):
                # vote among the first answer, the follow-up (slot 2 if filled) and every tail rerun; slot 1 ties keep
                # the first answer, slot 2 ties prefer independent reruns over the follow-up
                c = cands[(t, j)]
                if not c:
                    c.append((json.dumps(slot["attempt_1"]), "first"))
                    if slot["attempt_2"] not in (None, [[0]]):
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
                if which == 1 and slot["attempt_1"] in (None, [[0]]):
                    slot["attempt_1"] = final_grid; rec["filled"] = "attempt_1"
                elif slot["attempt_1"] not in (None, [[0]]) and final_grid != slot["attempt_1"] \
                        and slot["attempt_2"] in (None, [[0]]):
                    slot["attempt_2"] = final_grid; rec["filled"] = "attempt_2"
            publish()
            with open(out / "records.jsonl", "a") as fh:
                fh.write(json.dumps({**rec, "t_done": round(time.time() - t0, 1)}) + "\n")  # client clock: time to cover every puzzle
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
            try:
                if kind == "main":
                    run(x)
                    with lock:
                        for jj in unit_outputs(x[1]):
                            main_done.add((x[0], jj))
                else:
                    try:
                        tail_run(*x)
                    finally:
                        with lock:
                            inflight.discard((x[0], x[1]))
            finally:
                job_thread_busy[idx] = False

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
