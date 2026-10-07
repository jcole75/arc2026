#!/usr/bin/env python3
"""Generate notebooks/arc2_single_item_lab.ipynb: send the Kaggle direct prompt for one ARC item to a local
OpenAI-compatible vLLM server running the 27B, watch the reasoning stream, and inspect answer, wrong cells and tokens."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# ARC-AGI-2 single-item lab: Qwen3.8-27B direct prompt

Send **exactly the prompt the Kaggle notebook uses** for one test input to a locally served 27B, watch the reasoning
as it streams, then compare the answer with the truth (wrong cells flagged) and read the token stats.

**Server.** Any OpenAI-compatible vLLM endpoint serving the 27B with `--reasoning-parser qwen3`:

* Local RTX 3090, single request at a time (W4A16-AutoRound + int8 lm_head, MTP-2, port 18090): run in a terminal
  `bash /home/jcole75/arc2026/scripts/lab/serve_lab_3090.sh` and wait for "Application startup complete" in
  `/media/jcole75/8T/arc2026-runs/speed3090_20261004/lab_single/server.log` (~2 min). Context is 140k tokens: the
  most a 24 GB card holds next to these weights (Kaggle allows 262k), so very long xhigh runs on big tasks can hit
  the cap; `force_answer(rec)` recovers an answer from such runs.
* GH200 NVFP4 (the Kaggle weights) while a run is up there: `ssh -N -L 18081:127.0.0.1:18081 ubuntu@192.222.56.189`,
  then set `BASE_URL = "http://127.0.0.1:18081"`.

**How this differs from Kaggle.** The prompt, chat template, reasoning effort and sampling (temperature 1.0, top-k 20,
top-p 0.95, sent with every request) match the Kaggle notebook. The 3090 serves W4A16 weights with fp16 SSM state
(Kaggle: NVFP4, fp32 state) and caps context at 140k (Kaggle: 262k). Expect lower accuracy than NVFP4 (holdout30:
~9 vs ~14.5 of 50 for one attempt).

Workflow: run the setup cells once, then call `show_task(...)` and `run(...)` as often as you like. Every run is
saved to `LOG_DIR` and listed by `history()`.
""")

code(r"""
# ---- settings (edit freely) ----
BASE_URL = "http://127.0.0.1:18090"   # 3090 serve_best.sh; GH200 tunnel: "http://127.0.0.1:18081"
MODEL = None                          # None = first model the server lists
REASONING_EFFORT = "xhigh"            # Kaggle: xhigh (template also accepts "medium", "low")
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}   # the model's generation_config = Kaggle's sampling
MAX_TOKENS = 245760                   # Kaggle cap; clipped to the server's context minus the prompt
SEED = 20260910                       # Kaggle seed base (attempt 1); None for a fresh random draw
PROMPT = "kaggle"                     # a template file in PROMPTS_DIR (without .txt): "kaggle", "human_visual", or your own
PROMPTS_DIR = "/home/jcole75/arc2026/notebooks/lab_prompts"   # edit/add .txt templates here; regenerating never touches them
EXTRA_INSTRUCTION = ""                # text inserted before "Your response:" (empty = exact Kaggle prompt)
GRID_FORMAT = "json"                  # "json" (Kaggle: [[0, 1], [2, 3]]), "json_compact" ([[0,1],[2,3]]),
                                      # "digits" (rows like 01 / 23), "letters" (a-j for colors 0-9, rows like ab / cd)
DATA = "/home/jcole75/arc2026/data"
HOLDOUT30 = "/home/jcole75/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json"
LOG_DIR = "/media/jcole75/8T/arc2026-runs/lab_single_item"
LIVE_TAIL_CHARS = 2500                # how much of the reasoning tail to show while streaming
TOKENIZER_DIR = "/home/jcole75/models/Qwen3.8-27B-W4A16-AR-lmh8"   # chat template for force_answer/continue_run
CHARS_PER_TOKEN = 2.7                 # live token estimate while streaming (measured on xhigh ARC traces)
""")

code(r"""
import gzip, json, os, re, time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import requests
from IPython.display import HTML, Markdown, display
from matplotlib.colors import ListedColormap

Path(LOG_DIR).mkdir(parents=True, exist_ok=True)

# ---- tasks: ARC-AGI-2 evaluation (with holdout30 marked) and training, with solutions ----
CH, SOL, SRC = {}, {}, {}
for split in ("evaluation", "training"):
    ch = json.load(open(f"{DATA}/arc-agi-2_{split}_challenges.json"))
    sol = json.load(open(f"{DATA}/arc-agi-2_{split}_solutions.json"))
    CH.update(ch); SOL.update(sol); SRC.update({k: split for k in ch})
for k in json.load(open(HOLDOUT30)):
    SRC[k] = "holdout30"
print({s: sum(v == s for v in SRC.values()) for s in ("holdout30", "evaluation", "training")}, "tasks loaded")


def list_tasks(source="holdout30", n=40):
    # Tasks of one source, smallest first: id, size in characters, train pairs, test inputs, largest grid.
    rows = []
    for k, t in CH.items():
        if SRC[k] != source:
            continue
        big = max(len(g) * len(g[0]) for p in t["train"] for g in (p["input"], p["output"]))
        rows.append((len(json.dumps(t)), k, len(t["train"]), len(t["test"]), big))
    rows.sort()
    print(f"{'task':10s} {'chars':>7s} {'train':>5s} {'tests':>5s} {'max cells':>9s}")
    for size, k, ntr, nte, big in rows[:n]:
        print(f"{k:10s} {size:7d} {ntr:5d} {nte:5d} {big:9d}")
""")

md(r"""
## Prompts

Templates live as text files in `PROMPTS_DIR` (`kaggle.txt` is ARC Prize's `system_prompt.txt`, the one behind their
published 42.4% and our Kaggle notebook; `human_visual.txt` is Jack's variant). Edit or add files there, then call
`reload_prompts()`; pick one with the `PROMPT` setting or `run(..., prompt_name="...")`. Grids are rendered in
`GRID_FORMAT`. The chat template adds the reasoning-effort system line. The answer is the last well-formed grid in the
reply content.
""")

code(r'''
def reload_prompts():
    # Load every template in PROMPTS_DIR; a template needs {training_examples} and {test_input}.
    global PROMPTS, TEMPLATE
    PROMPTS = {f.stem: f.read_text() for f in sorted(Path(PROMPTS_DIR).glob("*.txt"))}
    TEMPLATE = PROMPTS[PROMPT]
    print("prompts:", ", ".join(PROMPTS), "| active:", PROMPT)


reload_prompts()


LETTERS = "abcdefghij"


def fmt_grid(grid, style=None):
    style = style or GRID_FORMAT
    if style == "json":
        return json.dumps(grid)
    if style == "json_compact":
        return json.dumps(grid, separators=(",", ":"))
    if style == "digits":
        return "\n".join("".join(str(x) for x in row) for row in grid)
    if style == "letters":
        return "\n".join("".join(LETTERS[x] for x in row) for row in grid)
    raise ValueError(f"unknown grid format {style!r}")


def build_prompt(task, test_index, template=None, extra_instruction=None, grid_format=None):
    template = template or TEMPLATE
    ex = "".join(f"--Example {i}-- \n\n INPUT: \n\n{fmt_grid(p['input'], grid_format)}\n\nOUTPUT: \n\n{fmt_grid(p['output'], grid_format)}\n\n"
                 for i, p in enumerate(task["train"]))
    prompt = template.format(training_examples=ex, test_input=fmt_grid(task["test"][test_index]["input"], grid_format))
    extra = EXTRA_INSTRUCTION if extra_instruction is None else extra_instruction
    if extra:
        prompt = prompt.replace("Your response:", extra.strip() + "\n\nYour response:")
    return prompt


GRID_RE = re.compile(r"\[\s*\[[\d,\s\[\]]*\]\s*\]")


def _json_grids(text):
    out = []
    for m in GRID_RE.finditer(text or ""):
        try:
            g = json.loads(m.group(0))
        except ValueError:
            continue
        if g and all(isinstance(r, list) and r and all(isinstance(x, int) for x in r) for r in g) and len({len(r) for r in g}) == 1:
            out.append((m.start(), g))
    return out


def _row_grids(text, alphabet):
    # Blocks of consecutive lines made only of `alphabet` characters, all the same length.
    out, cur, start, pos = [], [], 0, 0
    for line in (text or "").split("\n") + [""]:
        t = line.strip().strip("`").strip()
        ok = bool(t) and all(c in alphabet for c in t)
        if ok and (not cur or len(t) == len(cur[0])):
            if not cur:
                start = pos
            cur.append(t)
        else:
            if cur:
                out.append((start, [[alphabet.index(c) for c in r] for r in cur]))
            cur, start = ([t], pos) if ok else ([], 0)
        pos += len(line) + 1
    return out


def all_grids(text, style=None):
    # Every grid in the text as (char position, grid): rows in the chosen format plus any JSON grids.
    style = style or GRID_FORMAT
    found = _json_grids(text)
    if style == "digits":
        found += _row_grids(text, "0123456789")
    elif style == "letters":
        found += _row_grids(text, LETTERS)
    return sorted(found, key=lambda x: x[0])


def parse_grid(text, style=None):
    # The answer: the last grid in the reply, preferring the requested format.
    style = style or GRID_FORMAT
    if style in ("digits", "letters"):
        rows = _row_grids(text, "0123456789" if style == "digits" else LETTERS)
        if rows:
            return rows[-1][1]
    grids = _json_grids(text)
    return grids[-1][1] if grids else None
''')

md("## Drawing")

code(r"""
ARC_COLORS = ["#000000", "#0074D9", "#FF4136", "#2ECC40", "#FFDC00", "#AAAAAA", "#F012BE", "#FF851B", "#7FDBFF", "#870C25"]
CMAP = ListedColormap(ARC_COLORS)


def draw(ax, grid, title="", wrong=None):
    g = np.array(grid)
    ax.imshow(g, cmap=CMAP, vmin=0, vmax=9, interpolation="nearest")
    h, w = g.shape
    ax.set_xticks(np.arange(-0.5, w, 1), minor=True); ax.set_yticks(np.arange(-0.5, h, 1), minor=True)
    ax.grid(which="minor", color="#555555", linewidth=0.5); ax.tick_params(which="both", length=0)
    ax.set_xticks([]); ax.set_yticks([])
    if wrong is not None:
        for y, x in zip(*np.nonzero(wrong)):
            ax.add_patch(plt.Rectangle((x - 0.5, y - 0.5), 1, 1, fill=False, edgecolor="white", linewidth=2.4))
            ax.plot([x - 0.3, x + 0.3], [y - 0.3, y + 0.3], color="black", linewidth=1.4)
            ax.plot([x - 0.3, x + 0.3], [y + 0.3, y - 0.3], color="black", linewidth=1.4)
    ax.set_title(f"{title}  {h}x{w}", fontsize=9)


def show_task(task_id, test_index=None):
    # Training pairs (input above output) and the test input(s).
    t = CH[task_id]
    tests = range(len(t["test"])) if test_index is None else [test_index]
    n = len(t["train"]) + len(tests)
    fig, axes = plt.subplots(2, n, figsize=(2.6 * n, 5.2), squeeze=False)
    for i, p in enumerate(t["train"]):
        draw(axes[0, i], p["input"], f"train {i} in"); draw(axes[1, i], p["output"], f"train {i} out")
    for j, ti in enumerate(tests):
        c = len(t["train"]) + j
        draw(axes[0, c], t["test"][ti]["input"], f"TEST {ti} in"); axes[1, c].axis("off")
    fig.suptitle(f"{task_id} ({SRC[task_id]}): {len(t['train'])} train pairs, {len(t['test'])} test input(s)", fontsize=11)
    plt.tight_layout(); plt.show()


def show_answer(task_id, test_index, pred):
    # Truth vs prediction; wrong cells boxed in magenta with an X.
    truth = SOL[task_id][test_index]
    if pred is None:
        fig, axes = plt.subplots(1, 1, figsize=(3.2, 3.4)); draw(axes, truth, "truth"); plt.show()
        display(Markdown("**No grid parsed from the reply.**")); return {"parsed": False}
    t, p = np.array(truth), np.array(pred)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
    draw(axes[0], truth, "truth")
    if t.shape == p.shape:
        wrong = t != p
        draw(axes[1], pred, f"prediction ({int(wrong.sum())} wrong)", wrong=wrong)
        axes[2].imshow(wrong, cmap=ListedColormap(["#202020", "#FFFFFF"]), vmin=0, vmax=1, interpolation="nearest")
        axes[2].set_xticks([]); axes[2].set_yticks([]); axes[2].set_title("wrong cells (white)", fontsize=9)
        info = {"parsed": True, "correct": not wrong.any(), "shape_ok": True, "wrong_cells": int(wrong.sum()),
                "cell_accuracy": round(float(1 - wrong.mean()), 4)}
    else:
        draw(axes[1], pred, "prediction (SHAPE MISMATCH)"); axes[2].axis("off")
        info = {"parsed": True, "correct": False, "shape_ok": False, "truth_shape": list(t.shape), "pred_shape": list(p.shape)}
    plt.tight_layout(); plt.show()
    verdict = "CORRECT" if info.get("correct") else ("wrong shape" if not info["shape_ok"] else f"{info['wrong_cells']} wrong cells")
    display(Markdown(f"**{verdict}**"))
    return info
""")

md("## Server helpers")

code(r"""
def server_info():
    r = requests.get(f"{BASE_URL}/v1/models", timeout=10).json()["data"][0]
    return r["id"], r.get("max_model_len")


def count_prompt_tokens(model, messages, effort):
    try:
        r = requests.post(f"{BASE_URL}/tokenize", json={"model": model, "messages": messages, "add_generation_prompt": True,
                                                        "chat_template_kwargs": {"reasoning_effort": effort}}, timeout=30)
        return r.json().get("count")
    except Exception:
        return None


def spec_counters():
    # Server-wide MTP draft/accept counters from /metrics (exact for this request when it runs alone).
    try:
        txt = requests.get(f"{BASE_URL}/metrics", timeout=10).text
    except Exception:
        return None
    vals = {}
    for key in ("spec_decode_num_accepted_tokens_total", "spec_decode_num_draft_tokens_total", "spec_decode_num_drafts_total"):
        m = re.findall(rf"^vllm:{key}\{{[^}}]*\}} ([0-9.e+]+)$", txt, re.M)
        vals[key] = sum(float(x) for x in m) if m else None
    return vals


def text_tokens(model, text):
    try:
        return requests.post(f"{BASE_URL}/tokenize", json={"model": model, "prompt": text, "add_special_tokens": False},
                             timeout=30).json().get("count")
    except Exception:
        return None
""")

md(r"""
## Run one item

`run(task_id, test_index=0, **overrides)` streams the reasoning live (tail plus a token estimate against the cap; press
the stop button to cut it short and keep the partial result). The result starts with a one-line verdict, then the
token/time stats, truth vs prediction with wrong cells marked, and the reply text. Overrides: `effort`, `max_tokens`,
`seed`, `sampling`, `extra_instruction`, `prompt_name` (a template file), `template` (a template string), `prompt` (a
fully custom user message), `grid_format`
(`json` = Kaggle, `json_compact`, `digits`, `letters`).

If a run ends without an answer: `force_answer(rec)` closes the thinking and makes the model answer from the reasoning
it already did (seconds); `continue_run(rec, more_tokens)` lets it keep thinking. Both log a new record.
xhigh runs on big 30x30 tasks can take 100k+ tokens (~35 min on the 3090); start with small tasks.
""")

code(r"""
RUNS = []
_TOK = None


def _esc(s):
    return (s or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_prefix(user, effort):
    # The chat-template text the server builds for this user message (ends with "<think>\n").
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
    return _TOK.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True,
                                    reasoning_effort=effort)


def _stream(path, body, label, cap, reasoning_so_far=""):
    # Stream a chat (reasoning/content deltas) or completions (raw text) request with a live view.
    reasoning, content, raw, usage, finish = [], [], [], None, None
    t0 = time.time(); t_first = None; last = 0; interrupted = False
    handle = display(HTML("<i>waiting for the first token…</i>"), display_id=True)
    try:
        with requests.post(f"{BASE_URL}{path}", json=body, stream=True, timeout=(10, 7200)) as r:
            r.raise_for_status()
            for line in r.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data: "):
                    continue
                if line[6:] == "[DONE]":
                    break
                ev = json.loads(line[6:])
                usage = ev.get("usage") or usage
                for ch in ev.get("choices") or []:
                    d = ch.get("delta")
                    if d is not None:
                        rp, cp = d.get("reasoning") or d.get("reasoning_content") or "", d.get("content") or ""
                    else:
                        rp, cp = "", ""; raw.append(ch.get("text") or "")
                    if (rp or cp or raw) and t_first is None:
                        t_first = time.time()
                    reasoning.append(rp); content.append(cp)
                    finish = ch.get("finish_reason") or finish
                if time.time() - last > 0.7:
                    last = time.time()
                    R = reasoning_so_far + "".join(reasoning) + "".join(raw); C = "".join(content)
                    est = int(len("".join(reasoning) + "".join(raw) + C) / CHARS_PER_TOKEN)
                    bar = f"~{est:,} of {cap:,} tokens ({est / max(cap, 1):.0%})"
                    phase = "WRITING ANSWER" if C else "reasoning"
                    tail = C[-LIVE_TAIL_CHARS:] if C else R[-LIVE_TAIL_CHARS:]
                    handle.update(HTML(f"<b>{label} — {phase}</b> · {bar} · {time.time() - (t_first or t0):,.0f}s"
                                       f"<pre style='white-space:pre-wrap;font-size:11px;max-height:340px;overflow:auto'>{_esc(tail)}</pre>"))
    except KeyboardInterrupt:
        interrupted = True
    t1 = time.time()
    handle.update(HTML(f"<b>{label}</b> — stream ended ({'stopped by you' if interrupted else finish})"))
    return {"reasoning": "".join(reasoning), "content": "".join(content), "raw": "".join(raw), "usage": usage,
            "finish": "interrupted" if interrupted else finish, "t0": t0, "t_first": t_first, "t1": t1}


def _verdict(stats):
    # One plain-language line saying what happened.
    if stats.get("correct"):
        return "#2ECC40", f"CORRECT — exact match on the first try ({stats['completion_tokens']:,} tokens)."
    if stats.get("parsed") and stats.get("shape_ok"):
        return "#FF851B", (f"WRONG — right shape, {stats['wrong_cells']} of {stats['cells']} cells wrong "
                           f"({stats['cell_accuracy']:.1%} of cells right).")
    if stats.get("parsed"):
        return "#FF4136", f"WRONG — answer has shape {stats['pred_shape']}, truth is {stats['truth_shape']}."
    if stats["finish"] == "length":
        return "#FF4136", (f"NO ANSWER — it hit the {stats['max_tokens']:,}-token cap while still "
                           f"{'reasoning' if not stats.get('answer_tokens') else 'writing'}. "
                           "Try force_answer(rec) to make it answer from the reasoning it already did, "
                           "or continue_run(rec) to let it think longer.")
    if stats["finish"] == "interrupted":
        return "#AAAAAA", "STOPPED — you interrupted the run. force_answer(rec) still works on the partial reasoning."
    return "#FF4136", "NO ANSWER — the reply contained no grid. Read the reply content below."


def _finish(task_id, test_index, user, R, C, s, model, effort, cap, seed, sampling, note, kind, gf="json", reused=None):
    pred = parse_grid(C, gf)
    truth = SOL[task_id][test_index]
    usage = s["usage"] or {}
    comp = usage.get("completion_tokens")
    c_tok = text_tokens(model, C) if C else 0
    r_tok = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or (
        comp - c_tok if comp is not None and c_tok is not None else None)
    hits = [pos for pos, g in all_grids(R, gf) if g == truth]
    if reused is not None:
        r_tok = reused
    stats = {"task": task_id, "test_index": test_index, "source": SRC[task_id], "kind": kind, "finish": s["finish"],
             "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": comp, "reasoning_tokens": r_tok,
             "answer_tokens": c_tok, "max_tokens": cap, "ttft_s": round((s["t_first"] or s["t1"]) - s["t0"], 1),
             "wall_s": round(s["t1"] - s["t0"], 1),
             "decode_tok_per_s": round(comp / (s["t1"] - (s["t_first"] or s["t0"])), 1) if comp else None,
             "grids_in_reasoning": len(all_grids(R, gf)), "truth_seen_in_reasoning": bool(hits), "grid_format": gf,
             "truth_first_seen_at": f"{hits[0] / max(len(R), 1):.0%} of reasoning" if hits else None,
             "effort": effort, "seed": seed, "note": note}
    t = np.array(truth)
    if pred is None:
        stats.update(parsed=False, correct=False)
    else:
        p = np.array(pred)
        stats.update(parsed=True, shape_ok=t.shape == p.shape, cells=int(t.size), truth_shape=list(t.shape), pred_shape=list(p.shape))
        if t.shape == p.shape:
            w = int((t != p).sum()); stats.update(correct=w == 0, wrong_cells=w, cell_accuracy=round(1 - w / t.size, 4))
        else:
            stats.update(correct=False)
    color, text = _verdict(stats)
    display(HTML(f"<div style='border-left:8px solid {color};padding:8px 12px;font-size:15px;margin:6px 0'>"
                 f"<b>{task_id}[{test_index}]</b> · {text}</div>"))
    row = lambda k, v: f"<tr><td style='padding:1px 10px 1px 0'>{k}</td><td><b>{v}</b></td></tr>"
    tok = (f"prompt {stats['prompt_tokens']:,} · reasoning {r_tok or 0:,} · answer {c_tok or 0:,} · cap {cap:,}"
           if stats["prompt_tokens"] else "")
    display(HTML("<table style='font-size:12px'>" + row("tokens", tok) +
                 row("time", f"{stats['wall_s']:,.0f}s total, first token after {stats['ttft_s']}s, "
                             f"{stats['decode_tok_per_s']} tok/s") +
                 row("stopped because", {"stop": "it finished its answer", "length": "it hit the token cap",
                                         "interrupted": "you stopped it"}.get(s["finish"], s["finish"])) +
                 row("correct grid inside the reasoning?", ("yes, first at " + stats["truth_first_seen_at"]) if hits else "no") +
                 row("grids written in the reasoning", stats["grids_in_reasoning"]) +
                 row("grid format", gf) + "</table>"))
    if pred is not None:
        show_answer(task_id, test_index, pred)
    display(Markdown("**Reply content** (the answer section after the reasoning):"))
    display(HTML(f"<pre style='white-space:pre-wrap;font-size:11px;max-height:220px;overflow:auto'>{_esc(C) or '(empty — no answer was written)'}</pre>"))
    rec = {**stats, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "model": model, "base_url": BASE_URL, "sampling": sampling,
           "prompt": user, "reasoning": R, "content": C}
    path = Path(LOG_DIR) / f"{time.strftime('%Y%m%d_%H%M%S')}_{task_id}_{test_index}_{kind}.json.gz"
    with gzip.open(path, "wt") as fh:
        json.dump(rec, fh)
    rec["path"] = str(path); RUNS.append(rec)
    return rec


def run(task_id, test_index=0, effort=None, max_tokens=None, seed="default", sampling=None, extra_instruction=None,
        template=None, prompt=None, note="", grid_format=None, prompt_name=None):
    # Send the Kaggle prompt for one test input and show the result.
    model, ctx = server_info(); model = MODEL or model
    effort = effort or REASONING_EFFORT
    gf = grid_format or GRID_FORMAT
    pname = "custom" if (prompt or template) else (prompt_name or PROMPT)
    template = template or (PROMPTS[prompt_name] if prompt_name else None)
    user = prompt or build_prompt(CH[task_id], test_index, template, extra_instruction, gf)
    note = f"[{pname}] {note}".strip()
    messages = [{"role": "user", "content": user}]
    n_prompt = count_prompt_tokens(model, messages, effort)
    cap = max_tokens or MAX_TOKENS
    if ctx and n_prompt:
        cap = min(cap, ctx - n_prompt - 16)
    sampling = sampling or SAMPLING
    seed = SEED if seed == "default" else seed
    body = {"model": model, "messages": messages, "max_tokens": cap, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"reasoning_effort": effort}, **sampling}
    if seed is not None:
        body["seed"] = seed
    s = _stream("/v1/chat/completions", body, f"{task_id}[{test_index}]", cap)
    return _finish(task_id, test_index, user, s["reasoning"], s["content"], s, model, effort, cap, seed, sampling, note, "run", gf)


def _continue(rec, text_after, max_tokens, note, kind, sampling=None):
    model, ctx = server_info(); model = MODEL or model
    reasoning, trimmed = rec["reasoning"], 0
    while True:   # a run that filled the context leaves no room: trim the reasoning's end to fit the answer budget
        prefix = render_prefix(rec["prompt"], rec["effort"]) + reasoning + text_after
        n = text_tokens(model, prefix) or 0
        if not ctx or n + min(max_tokens, 4096) + 16 <= ctx:
            break
        cut = int((n + min(max_tokens, 4096) + 16 - ctx + 256) * CHARS_PER_TOKEN)
        reasoning, trimmed = reasoning[:-cut], trimmed + cut
    if trimmed:
        display(Markdown(f"*Context full: trimmed the last {trimmed:,} characters of reasoning to make room for the answer.*"))
    rec = {**rec, "reasoning": reasoning}
    cap = min(max_tokens, (ctx or 10**9) - n - 16)
    sampling = sampling or rec.get("sampling") or SAMPLING
    body = {"model": model, "prompt": prefix, "max_tokens": cap, "stream": True, "stream_options": {"include_usage": True},
            "add_special_tokens": False, **sampling}
    s = _stream("/v1/completions", body, f"{rec['task']}[{rec['test_index']}] {kind}", cap, rec["reasoning"])
    raw = s["raw"]
    if text_after:                       # forced: everything generated is answer text
        R, C = rec["reasoning"], raw
    elif "</think>" in raw:              # continued thinking that then finished
        more, C = raw.split("</think>", 1)
        R = rec["reasoning"] + more
    else:
        R, C = rec["reasoning"] + raw, ""
    if s["usage"]:
        s["usage"]["prompt_tokens"] = n
    reused = rec.get("reasoning_tokens") if text_after else None
    return _finish(rec["task"], rec["test_index"], rec["prompt"], R, C.strip("\n"), s, model, rec["effort"], cap,
                   rec.get("seed"), sampling, note, kind, rec.get("grid_format", "json"), reused)


def force_answer(rec=None, max_tokens=8192, note="forced answer"):
    # End the thinking of a cut-off or stopped run ("</think>") and make the model answer from what it reasoned so far.
    return _continue(rec or RUNS[-1], "\n</think>\n\n", max_tokens, note, "forced")


def continue_run(rec=None, more_tokens=60000, note="continued"):
    # Let a cut-off run keep thinking from where it stopped (context permitting), then answer.
    return _continue(rec or RUNS[-1], "", more_tokens, note, "continued")
""")

md("## Inspect and compare")

code(r"""
def reasoning(rec=None, start=0, length=6000, find=None):
    # Print part of a run's reasoning (default: the last run). find="text" jumps to the first match.
    rec = rec or RUNS[-1]
    R = rec["reasoning"]
    if find:
        i = R.find(find)
        print(f"'{find}' at char {i} of {len(R):,}" if i >= 0 else f"'{find}' not found"); start = max(0, i - 500) if i >= 0 else start
    print(R[start:start + length])


def history(log_dir=None, n=30):
    # Recent runs from disk (newest first): result and token stats.
    files = sorted(Path(log_dir or LOG_DIR).glob("*.json.gz"))[-n:][::-1]
    print(f"{'time':19s} {'task':10s} {'i':>1s} {'result':12s} {'prompt':>6s} {'compl':>7s} {'reason':>7s} {'tok/s':>6s} {'acc':>5s}  note")
    for f in files:
        r = json.load(gzip.open(f, "rt"))
        res = "CORRECT" if r.get("correct") else (f"{r.get('wrong_cells')} wrong" if r.get("shape_ok") else
                                                  ("no grid" if not r.get("parsed") else "bad shape"))
        res = res if r.get("finish") != "length" or r.get("parsed") else "cap hit"
        print(f"{r['time']:19s} {r['task']:10s} {r['test_index']:1d} {res:12s} {str(r.get('prompt_tokens')):>6s} "
              f"{str(r.get('completion_tokens')):>7s} {str(r.get('reasoning_tokens')):>7s} {str(r.get('decode_tok_per_s')):>6s} "
              f"{str(r.get('mtp_mean_acceptance_length', '')):>5s}  {r.get('kind', 'run')}: {r.get('note', '')}")


def load_run(path):
    return json.load(gzip.open(path, "rt"))
""")

md("## Try it")

code(r"""
print(server_info())        # (model id, max context): confirms the server is up
list_tasks("holdout30", n=15)
""")

code(r"""
TASK = "78332cb0"            # smallest holdout30 task; pick any id from list_tasks(...)
show_task(TASK)
""")

code(r"""
rec = run(TASK, test_index=0, note="kaggle prompt")
""")

code(r"""
# Variants for quick iteration, e.g.:
# rec = run(TASK, 0, extra_instruction="Solve concisely, avoid unnecessary steps.", note="concise")
# rec = run(TASK, 0, effort="medium", note="medium effort")
# rec = run(TASK, 0, grid_format="digits", note="digit rows")      # also "json_compact", "letters"
# rec = run(TASK, 0, prompt_name="human_visual")                    # any template file in PROMPTS_DIR
# rec = run(TASK, 0, seed=None, note="fresh sample")
# rec = force_answer(rec)     # a run hit the cap or you stopped it: answer from the reasoning so far
# rec = continue_run(rec)     # or let it keep thinking
# reasoning(find="Test")     # read around a phrase in the last run's reasoning
history()
""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "arc2026-venv", "display_name": "arc2026 (.venv)", "language": "python"}
import hashlib, sys
out = ROOT / "notebooks/arc2_single_item_lab.ipynb"
stamp = ROOT / "notebooks/.arc2_single_item_lab.generated.sha256"
if out.exists() and stamp.exists() and hashlib.sha256(out.read_bytes()).hexdigest() != stamp.read_text().strip() \
        and "--force" not in sys.argv:
    out = out.with_name("arc2_single_item_lab.generated.ipynb")
    print("notebook was edited since it was generated: NOT overwriting it; wrote", out)
nbf.write(nb, out)
if out.name == "arc2_single_item_lab.ipynb":
    stamp.write_text(hashlib.sha256(out.read_bytes()).hexdigest())
print(out)
