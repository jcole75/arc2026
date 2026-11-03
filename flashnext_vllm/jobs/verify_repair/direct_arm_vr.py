#!/usr/bin/env python3
"""Direct-prompt ARC arm against an OpenAI-compatible server (ARC Prize baseline), with verified program
synthesis, same-conversation repair and a consensus stop (--program*, verify_repair/make_client.py).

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
import sys
import collections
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



PROGRAM_REQUEST = ("Also write a Python 3 function transform(grid) (grid is a list of lists of ints; standard library only) "
                   "in one ```python code block that implements the rule exactly. It will be run on every training input "
                   "and must reproduce every training output. Then give the output grid for the test input as the last "
                   "thing in your response.")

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
    ok_grid = (isinstance(g, list) and g and all(isinstance(r, list) and r and len(r) == len(g[0]) for r in g)
               and len(g) <= 30 and len(g[0]) <= 30)
    info = {"found": True, "train_pass": sum(1 for x in train if x), "train_n": len(train),
            **({"error": (p.stderr or res.get("test_error") or "")[-200:]} if not ok_grid else {})}
    info["_got"] = res.get("got") or []  # popped before the record is written
    return info, (g if ok_grid else None)


def program_feedback(task, info, limit=2):
    """User turn for one repair round: the first failing training pairs with expected and produced output."""
    parts = []
    for i, (pair, got) in enumerate(zip(task["train"], info.get("_got") or [])):
        if got is None:
            continue
        shown = got if isinstance(got, str) else fmt(got)
        parts.append(f"Training example {i}: expected\n{fmt(pair['output'])}\nyour function produced\n{shown}")
        if len(parts) >= limit:
            break
    head = (f"Your transform passed {info.get('train_pass', 0)} of {info.get('train_n', 0)} training examples."
            if info.get("found") else "I could not find a ```python block defining transform(grid) in your reply.")
    return head + ("\n\n" + "\n\n".join(parts) if parts else "") + (
        "\n\nFix the rule and the code. Reply with the corrected transform(grid) in one ```python block, then the "
        "output grid for the test input as the last thing in your response.")



# --tail-resume with --tail-force-tokens: closes a resumed output's thinking at its limit (the end phrase of the server's
# --reasoning-config, so a forced answer reads the same whether the server or the client forced it)
FORCE_ANSWER = "\n\nI must stop thinking now and give my final answer.\n</think>\n\n"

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


def nvarc_top_grids(path):
    """(task, test_index) -> NVARC's top grid, as the direct_first merge picks it (first valid non-[[0]] attempt)."""
    def valid(g):
        return (isinstance(g, list) and g and g != [[0]] and all(isinstance(r, list) and r for r in g)
                and all(isinstance(v, int) for r in g for v in r))
    top = {}
    for t, rows in json.load(open(path)).items():
        for j, row in enumerate(rows if isinstance(rows, list) else []):
            grids = [row.get(k) for k in ("attempt_1", "attempt_2")] if isinstance(row, dict) else []
            grids = [g for g in grids if valid(g)]
            if grids:
                top[(t, j)] = grids[0]
    return top


class AdmissionGate:
    """KV-aware admission (Lattice 29-Oct, port of scripts/patch_direct_admission.py for the FN entry; Son: "try it"):
    every generation request passes one gate. Below --admission-floor in flight it is always admitted; above it only
    while the server's mean vllm:kv_cache_usage_perc (averaged over DP engines) is under --admission-kv-high, nothing
    is waiting, and no preemption happened in the last --admission-cooldown seconds; at most one admission above the
    floor per poll. Unreadable /metrics for ~30 s fails open (static behavior). 27B depth check 10-27: 64 lanes,
    0.85 / floor 32 held KV at 0.85-0.93 with 0 preemptions over 3 h."""

    def __init__(self, base_url, kv_high, floor, cooldown, poll=2.0):
        self.url, self.kv_high, self.floor, self.cooldown, self.poll = base_url + "/metrics", kv_high, floor, cooldown, poll
        self.cond = threading.Condition()
        self.active, self.kv, self.waiting, self.preempt = 0, 0.0, 0.0, None
        self.last_preempt = self.last_admit = 0.0
        self.ok, self.fails, self.log = None, 0, []
        threading.Thread(target=self._watch, daemon=True).start()

    @staticmethod
    def parse(text):
        """(mean KV usage over engines, requests waiting, preemptions total) from a Prometheus text page."""
        kv, waiting, preempt = [], 0.0, None
        for line in text.splitlines():
            if line.startswith("vllm:kv_cache_usage_perc{"):
                kv.append(float(line.rsplit(" ", 1)[1]))
            elif line.startswith("vllm:num_requests_waiting{"):
                waiting += float(line.rsplit(" ", 1)[1])
            elif line.startswith("vllm:num_preemptions_total{"):
                preempt = (preempt or 0.0) + float(line.rsplit(" ", 1)[1])
        return (sum(kv) / len(kv) if kv else 0.0), waiting, preempt

    def _watch(self):
        while True:
            try:
                with urllib.request.urlopen(self.url, timeout=5) as r:
                    kv, waiting, p = self.parse(r.read().decode())
                with self.cond:
                    self.kv, self.waiting = kv, waiting
                    if p is not None and self.preempt is not None and p > self.preempt:
                        self.last_preempt = time.time()
                    self.preempt = p if p is not None else self.preempt
                    self.ok, self.fails = True, 0
                    self.log.append((round(time.time()), self.active, round(kv, 3), int(waiting), self.preempt))
                    self.cond.notify_all()
            except Exception:  # noqa: BLE001 - fail open
                with self.cond:
                    self.fails += 1
                    if self.fails >= 15:
                        self.ok = False
                    self.cond.notify_all()
            time.sleep(self.poll)

    def may_admit(self, now):
        if self.active < self.floor or self.ok is False:
            return True
        if self.ok is None:
            return False
        return (self.kv < self.kv_high and self.waiting == 0 and now - self.last_preempt > self.cooldown
                and now - self.last_admit > self.poll)

    def acquire(self):
        with self.cond:
            while not self.may_admit(time.time()):
                self.cond.wait(self.poll)
            self.active += 1
            self.last_admit = time.time()

    def release(self):
        with self.cond:
            self.active -= 1
            self.cond.notify_all()


class _NoGate:
    def acquire(self):
        pass

    def release(self):
        pass


class _Held:
    """A response whose admission slot is released when its with-block ends."""

    def __init__(self, resp, gate):
        self.resp, self.gate = resp, gate

    def __enter__(self):
        return self.resp.__enter__()

    def __exit__(self, *exc):
        try:
            return self.resp.__exit__(*exc)
        finally:
            self.gate.release()


def gated_urlopen(gate, req, timeout):
    gate.acquire()
    try:
        return _Held(urllib.request.urlopen(req, timeout=timeout), gate)
    except BaseException:
        gate.release()
        raise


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
    ap.add_argument("--program", action=argparse.BooleanOptionalAction, default=True,
                    help="ask for transform(grid); a program that reproduces every training pair gives the answer")
    ap.add_argument("--program-timeout", type=float, default=10.0)
    ap.add_argument("--program-repair-rounds", type=int, default=2,
                    help="same-conversation repair turns (failing pairs shown) replacing the follow-up of an attempt "
                         "whose program fails some training pairs")
    ap.add_argument("--program-repair-tokens", type=int, default=24576)
    ap.add_argument("--program-stop", action=argparse.BooleanOptionalAction, default=True,
                    help="no further tail attempts for verified outputs; a verified grid takes slot 1")
    ap.add_argument("--nvarc-submission", default=None,
                    help="NVARC submission.json: skip follow-ups whose grid the direct_first merge would discard")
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
    ap.add_argument("--tail-resume", action="store_true",
                    help="the first tail try of a capped output without an answer continues its own reasoning "
                         "(/tokenize + /v1/completions, vLLM) instead of starting over; later tries start fresh")
    ap.add_argument("--tail-branch", type=int, default=0,
                    help="first tail try of an answered output branches from its own reasoning minus the last N "
                         "tokens (Jack 10-23: drop the last 8k of thinking and the answer); later tries start fresh")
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
    ap.add_argument("--tail-force-tokens", type=int, default=2048,
                    help="--tail-resume: a resumed output that reaches its limit still thinking gets FORCE_ANSWER and "
                         "up to this many answer tokens, so it ends with an answer; 0 = off")
    ap.add_argument("--vote-slots", action="store_true",
                    help="--tail-priority finish: fill both slots by vote over every attempt of an output (Lattice, "
                         "29-Oct ensemble): each attempt's try 1 counts 1.0, each try 2 (follow-up) 0.5; slot 1 = the "
                         "most-voted grid, slot 2 the runner-up, ties to the earlier attempt. Off = finish_slots' order")
    ap.add_argument("--extra-on-disagree", action="store_true",
                    help="--tail-priority finish: a third (and later) attempt goes to an output whose attempts' try-1 "
                         "answers have no grid given twice (passes disagree), not to one whose slot 2 is empty "
                         "(offline model on four 0.6 passes: about the full 3-pass score at ~75%% of its tokens)")
    ap.add_argument("--top-p", type=float, default=None,
                    help="override the model's generation-config top_p (0.95) on every request; top_k stays 20 "
                         "(Lattice 29-Oct: 0.6 + top_p 1.0 scored 70 vs 59/172 for 0.6 alone in one sweep)")
    ap.add_argument("--admission-kv-high", type=float, default=0.0,
                    help="KV-aware admission: mean KV usage high-water mark (0 = off; 27B entry 10-27: 0.85)")
    ap.add_argument("--admission-floor", type=int, default=32, help="KV-aware admission: always admit below this many in flight")
    ap.add_argument("--admission-cooldown", type=float, default=90.0,
                    help="KV-aware admission: seconds without a preemption before admitting above the floor")
    ap.add_argument("--full-passes", type=int, default=2,
                    help="--tail-priority finish: attempts every answered output gets before extra attempts are reserved for "
                         "disagreements (--extra-on-disagree) or empty slot 2 (Son 29-Oct: 3 full passes, 4th conditional, "
                         "for keep192's ~4.6-pass budget); 2 = the finish tail as before")
    ap.add_argument("--agree-then-passes", action="store_true",
                    help="--tail-priority finish (Jack 31-Oct): after --full-passes attempts for every answered output, a fresh "
                         "attempt first goes to each output whose attempts' try-1 answers agree, then more fresh full passes "
                         "round-robin over every answered output (fewest attempts first) until the clock or --tail-max-tries; "
                         "use with --vote-slots (submit the two most-voted grids)")
    ap.add_argument("--followup-on-agree", action="store_true",
                    help="--tail-priority finish: ask an attempt's follow-up (try 2) only once two attempts' try-1 "
                         "answers agree, to fill slot 2; the first pass asks none (Lattice 29-Oct FN-only recipe)")
    args = ap.parse_args()
    SAMPLING = {k: v for k, v in (("temperature", args.temperature), ("top_p", args.top_p)) if v is not None}
    GATE = (AdmissionGate(args.base_url, args.admission_kv_high, args.admission_floor, args.admission_cooldown)
            if args.admission_kv_high > 0 else _NoGate())
    if (args.vote_slots or args.extra_on_disagree or args.followup_on_agree or args.agree_then_passes) and args.tail_priority != "finish":
        ap.error("--vote-slots/--extra-on-disagree/--followup-on-agree extend --tail-priority finish")
    if args.adaptive_cap and (args.joint_tests or args.two_answers or args.attempts != 1):
        ap.error("--adaptive-cap supports single-output requests with --attempts 1")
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
    if args.program:
        EXTRA_INSTRUCTION = (EXTRA_INSTRUCTION + "\n\n" + PROGRAM_REQUEST).strip()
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
    NVARC_TOP = {}
    if args.nvarc_submission:
        if Path(args.nvarc_submission).is_file():
            NVARC_TOP = nvarc_top_grids(args.nvarc_submission)
        print(json.dumps({"followup_gate": args.nvarc_submission, "nvarc_top_outputs": len(NVARC_TOP)}), flush=True)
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

    capped = {}  # (t, j) -> the capped first request and its reasoning, for --tail-resume
    branchable = {}  # (t, j) -> an answered first request and its reasoning, for --tail-branch

    def keep_capped(t, j, rec, msgs, reasoning, grid):
        saved = {"messages": msgs, "reasoning": reasoning, "seed": rec.get("seed"),
                 "tokens": (rec.get("usage") or {}).get("completion_tokens") or 0}
        if args.tail_pass and args.tail_resume and grid is None and rec.get("finish") == "length" and reasoning:
            with lock:
                capped[(t, j)] = saved
        elif args.tail_pass and args.tail_branch and grid is not None and rec.get("finish") == "stop" and reasoning:
            with lock:
                branchable[(t, j)] = saved

    def post_path(path, body, timeout=86400):
        req = urllib.request.Request(args.base_url + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        gate = _NoGate() if path == "/tokenize" else GATE
        with gated_urlopen(gate, req, timeout) as r:
            return json.load(r)

    def resume_capped(rec, saved, max_tokens, drop=0):
        """Continue a request from its own reasoning: chat prompt + reasoning as a raw completion prompt. drop > 0
        branches instead: the last `drop` reasoning tokens are removed and the model re-derives the ending. With
        --tail-force-tokens, room for a forced answer is held back, and a request that still thinks at its limit gets
        FORCE_ANSWER appended (one more request over the same text) and answers."""
        kw = {"model": args.model}
        prompt = post_path("/tokenize", {**kw, "messages": saved["messages"], "add_generation_prompt": True,
                                         "chat_template_kwargs": {"reasoning_effort": args.effort}}, 120)["tokens"]
        text = saved["reasoning"]
        if "<think>" not in post_path("/detokenize", {**kw, "tokens": prompt[-8:]}, 60).get("prompt", ""):
            text = "<think>\n" + text  # the template did not open the think block, so the model wrote it itself
        reasoning = post_path("/tokenize", {**kw, "prompt": text, "add_special_tokens": False}, 120)["tokens"]
        force = args.tail_force_tokens
        if drop:
            if len(reasoning) - drop < 4096:  # too little left to branch from
                rec.update(branched=True, finish="too_short", parsed=False)
                return None
            reasoning = reasoning[:len(reasoning) - drop]
            extra = min(max_tokens, args.context_tokens - len(prompt) - len(reasoning) - 64 - force)
            rec.update(branched=True, dropped_tokens=drop, first_pass_tokens=saved["tokens"], max_tokens=extra)
        else:
            extra = min(max_tokens, args.tail_resume_total - saved["tokens"],
                        args.context_tokens - len(prompt) - len(reasoning) - 64 - force)
            rec.update(resumed=True, first_pass_tokens=saved["tokens"], max_tokens=extra)
        if extra < args.tail_min_tokens:
            rec.update(finish="no_room", parsed=False)
            return None
        body = with_bias({**kw, "prompt": prompt + reasoning, "max_tokens": extra, "skip_special_tokens": False,
                          "seed": rec["seed"], **SAMPLING})
        c = post_path("/v1/completions", body)
        out_text = c["choices"][0].get("text") or ""
        usage = c.get("usage") or {}
        if force and "</think>" not in out_text and c["choices"][0].get("finish_reason") == "length":
            more = post_path("/tokenize", {**kw, "prompt": out_text + FORCE_ANSWER, "add_special_tokens": False},
                             120)["tokens"]
            f = post_path("/v1/completions", dict(body, prompt=prompt + reasoning + more, max_tokens=force))
            out_text += FORCE_ANSWER + (f["choices"][0].get("text") or "")
            fu = f.get("usage") or {}
            usage = {k: (usage.get(k) or 0) + (fu.get(k) or 0) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
            rec.update(forced=True, force_finish=f["choices"][0].get("finish_reason"))
            c = f
        content = out_text.split("</think>", 1)[1] if "</think>" in out_text else ""
        grid = parse_grid(content.split("<|im_end|>", 1)[0])
        rec.update(finish=c["choices"][0].get("finish_reason"), usage=usage, parsed=grid is not None,
                   answered_after_think="</think>" in out_text)
        saved["continued"] = out_text  # the resumed attempt's conversation, for its try 2
        return grid

    HEDGE = re.compile(r"\b(maybe|perhaps|alternatively)\b")
    hedge_points = sorted((int(k), float(v)) for k, v in (x.split(":") for x in args.hedge_stop.split(",") if x))

    def hedge_rate(text):
        w = text[-max(1, len(text) // 4):].lower()
        return len(HEDGE.findall(w)) / max(1, len(w)) * 1e4

    def hedge_post(body):
        """--hedge-stop: post()'s request streamed; at each K:THR checkpoint the reasoning so far is checked and a
        request whose recent reasoning hedges more than THR is closed (the server aborts it) and, with
        --hedge-force-tokens, answers from its own reasoning after FORCE_ANSWER. Returns post()'s response shape plus
        a "hedge" block."""
        b = dict(body, stream=True, stream_options={"include_usage": True, "continuous_usage_stats": True})
        req = urllib.request.Request(args.base_url + "/v1/chat/completions", data=json.dumps(b).encode(),
                                     headers={"Content-Type": "application/json"})
        content, reasoning, finish, usage, n, stop, todo = [], [], None, {}, 0, None, list(hedge_points)
        with gated_urlopen(GATE, req, 86400) as r:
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
                while todo and finish is None and not content and n >= todo[0][0]:
                    k, thr = todo.pop(0)
                    rate = hedge_rate("".join(reasoning))
                    if rate > thr:
                        stop = {"at_tokens": n, "checkpoint": k, "rate": round(rate, 2), "thr": thr}
                        break
                if stop:
                    break
        text = "".join(reasoning)
        if not usage:
            usage = {"prompt_tokens": 0, "completion_tokens": n, "total_tokens": n}
        out = {"choices": [{"message": {"content": "".join(content), "reasoning": text},
                            "finish_reason": "hedge_stop" if stop else finish}], "usage": usage, "hedge": stop}
        if stop and args.hedge_force_tokens:
            kw = {"model": args.model}
            prompt = post_path("/tokenize", {**kw, "messages": body["messages"], "add_generation_prompt": True,
                                             "chat_template_kwargs": body["chat_template_kwargs"]}, 120)["tokens"]
            if "<think>" not in post_path("/detokenize", {**kw, "tokens": prompt[-8:]}, 60).get("prompt", ""):
                text = "<think>\n" + text
            rest = post_path("/tokenize", {**kw, "prompt": text + FORCE_ANSWER, "add_special_tokens": False},
                             120)["tokens"]
            f = post_path("/v1/completions", {**kw, "prompt": prompt + rest, "max_tokens": args.hedge_force_tokens,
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
        """--adaptive-cap: one streamed chat request with room to the context limit (cap: at most this many tokens) and
        the answer forced --adaptive-answer-tokens before it. soft (first pass): the stream is cut at --adaptive-cap
        generated tokens (finish "length", as the plain cap) while fresh main jobs still wait or every --long-lanes
        slot is taken; otherwise the request takes a long-lane slot and keeps thinking in place. Closing the stream
        aborts the request on the server. Returns post()'s response shape plus an "adaptive" block. min_prompt: a
        floor for the prompt's token count (a chain step's history from its usage: s56pkg-1023, /tokenize counted
        chain-step messages far below what the chat request carried, and the server refused the room)."""
        kw = {"model": args.model, "chat_template_kwargs": body["chat_template_kwargs"]}
        tok = post_path("/tokenize", {**kw, "messages": body["messages"], "add_generation_prompt": True}, 300)
        n_prompt = max(int(tok["count"]), int(min_prompt or 0))
        limit = min(args.context_tokens, int(tok.get("max_model_len") or args.context_tokens))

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
            return b, room, gated_urlopen(GATE, req, 86400)

        n_in, resp, last = n_prompt, None, ""
        for _ in range(4):
            try:
                b, room, resp = request(n_in)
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
        content, reasoning, finish, usage, n, cut, long_held = [], [], None, {}, 0, False, False
        try:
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
                    if soft and finish is None and not long_held and n >= args.adaptive_cap:
                        if queue or not long_enter():
                            cut, finish = True, "length"
                            break
                        long_held = True
        finally:
            if long_held:
                long_exit()
        if not usage:
            usage = {"prompt_tokens": n_prompt, "completion_tokens": n, "total_tokens": n_prompt + n}
        return {"choices": [{"message": {"content": "".join(content), "reasoning": "".join(reasoning)},
                             "finish_reason": finish}], "usage": usage,
                "adaptive": {"room": room, "thinking_budget": b["thinking_token_budget"], "cut_at_soft_cap": cut,
                             "past_soft_cap": n > args.adaptive_cap, "completion_tokens": n}}

    LOGIT_BIAS = ({k: args.logit_bias for k in json.load(open(args.logit_bias_ids))["tokens"]} if args.logit_bias_ids else None)

    def with_bias(body):
        return dict(body, logit_bias=LOGIT_BIAS) if LOGIT_BIAS else body

    def post(body):
        """One chat request. A 400 for a prompt that leaves less than max_tokens of context (vLLM: "... contains N
        input tokens ...") is retried with max_tokens clamped to the room left (10-25: the 5 longest eval prompts got
        no answer at an 81,920 cap in a 98,304 context, in every run). The response then carries clamped_max_tokens."""
        n_in, last = 0, ""
        body = with_bias(body)
        for _ in range(4):
            req = urllib.request.Request(args.base_url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            try:
                with gated_urlopen(GATE, req, 86400) as r:
                    resp = json.load(r)
                if n_in:
                    resp["clamped_max_tokens"] = body["max_tokens"]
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

    verified = {}  # (t, j) -> grid of a program that reproduced every training pair (model frame = original here)
    program_ok = args.program and frame.augment == "none" and frame.color_seed is None

    def check_program(t, j, content, grid, rec):
        """(answer grid, program info): the reply's transform(grid) run on the task's training pairs; a program that
        reproduces all of them gives the answer (its test output) and marks the output verified."""
        if not program_ok or isinstance(j, tuple):
            return grid, None
        info, pg = run_program(content, ch[t], ch[t]["test"][j]["input"], args.program_timeout)
        rec["program"] = {k: v for k, v in info.items() if k != "_got"}
        if info.get("found") and info.get("train_n") and info.get("train_pass") == info.get("train_n") and pg:
            rec["verified"] = True
            if grid is not None and grid != pg:
                rec["program"]["model_grid_differs"] = True
            with lock:
                verified.setdefault((t, j), pg)
            return pg, info
        if grid is None and pg is not None:
            return pg, info
        return grid, info

    def program_repair(t, j, history, info, hist_tokens, seed, base):
        """Up to --program-repair-rounds same-conversation turns showing the failing training pairs; stops at the first
        verified program. Returns (records, last parsed grid)."""
        recs, grid = [], None
        for r in range(args.program_repair_rounds):
            followup = program_feedback(ch[t], info)
            msgs, max_tokens, slim = try2_messages(history, hist_tokens, followup,
                                                   min(args.program_repair_tokens, tail_budget()))
            if max_tokens < 2048:
                break
            msgs = msgs + [{"role": "user", "content": followup}]
            body = {"model": args.model, "messages": msgs, "max_tokens": max_tokens,
                    "chat_template_kwargs": ({"enable_thinking": False} if args.no_think else {"reasoning_effort": args.effort}),
                    "seed": seed + r, **SAMPLING}
            rec = {**base, "program_repair": r + 1, "max_tokens": max_tokens, "seed": body["seed"],
                   **({"slim_history": True} if slim else {})}
            started, g = time.time(), None
            try:
                resp = post(body); c = resp["choices"][0]
                content = c["message"].get("content") or ""
                reasoning = c["message"].get("reasoning") or c["message"].get("reasoning_content") or ""
                g = parse_grid(content)
                rec.update(finish=c.get("finish_reason"), usage=resp.get("usage"), parsed=g is not None,
                           reasoning_chars=len(reasoning))
                g, info2 = check_program(t, j, content, g, rec)
                u = resp.get("usage") or {}
                hist_tokens = (u.get("prompt_tokens") or 0) + (u.get("completion_tokens") or 0)
                history = msgs + [{"role": "assistant", "content": content, "reasoning_content": reasoning}]
                info = info2 or {"found": False}
            except Exception as e:  # noqa: BLE001
                rec.update(error=repr(e)[:300])
            rec["seconds"] = round(time.time() - started, 1)
            frame.record(rec, g)
            recs.append(rec)
            if g is not None:
                grid = g
            if rec.get("verified") or "error" in rec or rec.get("finish") != "stop":
                break
        return recs, grid

    def followup(t, j, a, history, first, hist_tokens, rec, pinfo):
        """An attempt's try 2: none when its program is verified, repair turns when its program fails some training
        pairs, else the usual second guess."""
        if rec.get("verified") and args.program_stop:
            if args.resume:
                with lock:
                    completed[f"{t}:{j}"]["second_done"] = True
                    publish()
            return
        if program_ok and args.program_repair_rounds and pinfo and pinfo.get("found"):
            recs, g = program_repair(t, j, history, pinfo, hist_tokens, args.seed_base + a + 700,
                                     {"task": t, "test_index": j, "attempt": a + 2, "second_guess": True,
                                      **frame.metadata()})
            with lock:
                key = f"attempt_{a + 2}"
                fg = frame.inverse(g) if g is not None else None
                if fg is not None and g != first and sub[t][j].get(key) in (None, [[0]]):
                    sub[t][j][key] = fg
                if args.resume:
                    completed[f"{t}:{j}"]["second_done"] = True
                publish()
                with open(out / "records.jsonl", "a") as fh:
                    for r in recs:
                        fh.write(json.dumps(r) + "\n")
                for r in recs:
                    print(json.dumps(r), flush=True)
            return
        second_guess(t, j, a, history, first, hist_tokens)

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
        skip = "wait_for_agreement" if args.followup_on_agree else (
            "nvarc_top_differs" if top is not None and top != frame.inverse(first) else None)
        if skip:
            rec = {"task": t, "test_index": j, "attempt": a + 2, "second_guess": True,
                   "followup_skipped": skip, **frame.metadata()}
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
        max_tokens = args.second_guess_max_tokens
        if args.hard_deadline_seconds and args.stream_tokens_per_second > 0:
            remaining = args.hard_deadline_seconds - (time.time() - t0)
            max_tokens = min(max_tokens, int(remaining * 0.95 * args.stream_tokens_per_second))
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
            if grid is not None and grid != first and sub[t][j].get(key) in (None, [[0]]):  # [[0]] = placeholder
                sub[t][j][key] = final_grid
            if args.resume and "error" not in rec:
                completed[f"{t}:{j}"]["second_done"] = True
            publish()
            with open(out / "records.jsonl", "a") as fh:
                fh.write(json.dumps(rec) + "\n")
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
                            + (PROGRAM_REQUEST + "\n\n" if program_ok else "")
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
                    resp = adaptive_post(body, True, min_prompt=hist_tokens + len(user) // 2 if len(msgs) > 1 else 0)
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
                grid, pinfo = check_program(t, j, content, grid, rec)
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
                keep_capped(t, j, rec, msgs, reasoning, grid)
                u = rec.get("repair_usage") or resp.get("usage") or {}
                hist_tokens = (u.get("prompt_tokens") or 0) + (u.get("completion_tokens") or 0)
                # keep the turn as history only when it ended normally with an answer
                messages = (msgs + [{"role": "assistant", "content": content, "reasoning_content": reasoning}]
                            if grid is not None and rec.get("finish") == "stop" else [])
            except Exception as e:  # noqa: BLE001
                rec.update(error=repr(e)[:300]); messages = []; pinfo = None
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
                    fh.write(json.dumps(rec) + "\n")
                print(json.dumps(rec), flush=True)
            if args.second_guess and messages:  # history is kept only for a stopped turn with a grid
                followup(t, j, a, messages, grid, hist_tokens, rec, pinfo)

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
        started = time.time(); grid2 = None; pinfo = None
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
                grid, pinfo = check_program(t, j, content, grid, rec)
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
                keep_capped(t, j, rec, body["messages"], reasoning_text, grid)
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
                fh.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
        if args.second_guess and not isinstance(j, tuple) and grid is not None and rec.get("finish") == "stop":
            u = rec.get("usage") or {}
            history = body["messages"] + [{"role": "assistant", "content": content, "reasoning_content": reasoning_text}]
            followup(t, j, a, history, grid, (u.get("prompt_tokens") or 0) + (u.get("completion_tokens") or 0), rec, pinfo)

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
            if r.get("verified") and r.get("grid") is not None and not isinstance(r.get("test_index"), list):
                verified.setdefault((r.get("task"), r.get("test_index")), r["grid"])
            if r.get("tail") or isinstance(r.get("test_index"), list):
                continue
            k = (r.get("task"), r.get("test_index"))
            d = info.setdefault(k, {})
            if r.get("second_guess"):
                if r.get("grid") is not None or "followup" not in d:  # repair rounds: keep the last parsed grid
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

    def blank(g):
        return g in (None, [[0]])

    def attempt_answers(k, info):
        """(try-1 answers, try-2 answers) of every attempt of output k, in attempt order (attempt 1 first)."""
        d = info.get(k, {})
        hist = tail_hist.get(k, [])
        firsts = [d.get("grid") if not blank(d.get("grid")) else resumed_a1.get(k)] + [h[0] for h in hist]
        follows = [d.get("followup") if not blank(d.get("followup")) else resumed_a1_try2.get(k)] + [h[1] for h in hist]
        return firsts, follows

    def vote_ranked(firsts, follows):
        """Distinct non-blank grids by vote (try 1 = 1.0, try 2 = 0.5: two follow-ups tie one first answer, which then wins
        on order), ties to the earlier one (all try 1s first)."""
        order, weight = [], collections.Counter()
        for g, w in [(g, 1.0) for g in firsts] + [(g, 0.5) for g in follows]:
            if blank(g):
                continue
            key = json.dumps(g)
            weight[key] += w
            if key not in order:
                order.append(key)
        return [json.loads(x) for x in sorted(order, key=lambda x: (-weight[x], order.index(x)))]

    def agreed(k, info):
        """Two attempts gave the same try-1 answer."""
        firsts = [json.dumps(g) for g in attempt_answers(k, info)[0] if not blank(g)]
        return len(firsts) != len(set(firsts))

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
        if args.vote_slots:
            ranked = vote_ranked(*attempt_answers(k, info))
            if args.program_stop and k in verified:
                ranked = [verified[k]] + [g for g in ranked if g != verified[k]]
            return (ranked[0] if ranked else None), (ranked[1] if len(ranked) > 1 else None)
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

    def finish_record(t, j, rec, resumed, answer, history, pinfo=None):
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
            if resumed:
                if answer is not None:
                    resumed_a1[k] = answer
                rec["tail_attempt"] = 1
            else:
                tail_hist[k].append([answer, None])
                rec["tail_attempt"] = len(tail_hist[k]) + 1
            s1, s2 = book(rec)
            top = gate_top.get(k)
            need = history is not None and args.second_guess and (top is None or top == s1) \
                and (not args.followup_on_agree or agreed(k, first_info())) \
                and not (rec.get("verified") and args.program_stop)
        if need and program_ok and args.program_repair_rounds and pinfo and pinfo.get("found"):
            a_n = rec["tail_attempt"]
            u = rec.get("usage") or {}
            recs, g2 = program_repair(t, j, history, pinfo, (u.get("prompt_tokens") or 0) + (u.get("completion_tokens") or 0),
                                      args.seed_base + 1000 * a_n + 700,
                                      {"task": t, "test_index": j, "attempt": 2, "tail": True, "tail_attempt": a_n,
                                       "tail_followup": True, "second_guess": True, **frame.metadata()})
            if recs:
                fg2 = frame.inverse(g2) if g2 is not None else None
                with lock:
                    if a_n == 1:
                        resumed_a1_try2[k] = fg2
                    else:
                        tail_hist[k][a_n - 2][1] = fg2
                    with open(out / "records.jsonl", "a") as fh:
                        for r in recs[:-1]:
                            fh.write(json.dumps(r) + "\n")
                    book(recs[-1])
            return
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

    def short_candidate():
        info = first_info()
        with lock:
            ok = [(t, j) for t, j in order if (t, j) in main_done and (t, j) not in inflight
                  and tries.get((t, j), 0) < args.tail_max_tries]
            answered = [k for k in ok if sub[k[0]][k[1]]["attempt_1"] not in (None, [[0]])]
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
                  and tries.get((t, j), 0) < args.tail_max_tries]
            for t, j in ok:
                if blank(sub[t][j]["attempt_1"]) and not ((t, j) in capped and long_full()):
                    return t, j, 1

            def useful(k, disagree=args.extra_on_disagree):
                slot = sub[k[0]][k[1]]
                top = gate_top.get(k)
                if blank(slot["attempt_1"]) or (top is not None and top != slot["attempt_1"]):
                    return False
                if args.program_stop and k in verified:  # verified: the clock goes to unsolved outputs
                    return False
                if len(tail_hist.get(k, ())) < args.full_passes - 1:  # every answered output gets this many attempts
                    return True
                if args.agree_then_passes:  # Jack 31-Oct: every answered output stays eligible; phase order below
                    return True
                if disagree:
                    return not agreed(k, info)
                return blank(slot["attempt_2"])

            answered = [k for k in ok if useful(k)]
            if not answered and args.extra_on_disagree:  # every disagreement settled: fall back to filling slot 2
                answered = [k for k in ok if useful(k, disagree=False)]
            if answered:
                def phase(k):  # --agree-then-passes: 0 = the full passes, 1 = a third attempt where the first two agree, 2 = more passes
                    n = len(tail_hist.get(k, ()))
                    if not args.agree_then_passes or n < args.full_passes - 1:
                        return 0
                    return 1 if (n == args.full_passes - 1 and agreed(k, info)) else 2
                t, j = min(answered, key=lambda k: (phase(k), len(tail_hist.get(k, ())), info.get(k, {}).get("think", 0),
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
        n = tries.get((t, j), 1) - 1  # next_item already counted this try
        max_tokens = tail_budget()
        body = {"model": args.model, "messages": [{"role": "user", "content": build_prompt(template, ch[t], j)}],
                "max_tokens": max_tokens,
                "chat_template_kwargs": ({"enable_thinking": False} if args.no_think else {"reasoning_effort": args.effort}),
                "seed": args.seed_base + 1000 * (n + 1) + 100 * which,
                **SAMPLING}
        rec = {"task": t, "test_index": j, "attempt": which, "tail": True, "tail_try": n + 1, "max_tokens": max_tokens,
               **frame.metadata(), "seed": body["seed"], "launched_seconds": round(time.time() - t0, 1)}
        started, grid, pinfo = time.time(), None, None
        with lock:
            saved = capped.pop((t, j), None) if which == 1 and sub[t][j]["attempt_1"] in (None, [[0]]) else None
            branch = branchable.pop((t, j), None) if saved is None and sub[t][j]["attempt_1"] not in (None, [[0]]) else None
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
                grid, pinfo = check_program(t, j, content, grid, rec)
        except Exception as e:  # noqa: BLE001
            rec.update(error=repr(e)[:300])
        finally:
            if long_held:
                long_exit()
        rec["seconds"] = round(time.time() - started, 1)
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
            finish_record(t, j, rec, saved is not None, final_grid if grid is not None else None, history, pinfo)
            return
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

    job_thread_busy, errors = {}, []
    threads = [threading.Thread(target=worker, daemon=True) for _ in range(args.concurrency)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    if errors:
        raise errors[0]
    if isinstance(GATE, AdmissionGate):
        (out / "admission_log.json").write_text(json.dumps(GATE.log))
    print("done in", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
