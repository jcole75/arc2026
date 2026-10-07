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

* Local RTX 3090 (W4A16-AutoRound + int8 lm_head, MTP-2, 131k context, port 18090): run in a terminal
  `bash /home/jcole75/arc2026/scripts/speed3090/serve_best.sh lossless` and wait for "Application startup complete"
  in `/media/jcole75/8T/arc2026-runs/speed3090_20261004/best_lossless/server.log`. It needs ~22 GB of the 3090.
* GH200 NVFP4 (the Kaggle weights) while a run is up there: `ssh -N -L 18081:127.0.0.1:18081 ubuntu@192.222.56.189`,
  then set `BASE_URL = "http://127.0.0.1:18081"`.

**How this differs from Kaggle.** The prompt, chat template, reasoning effort and sampling (temperature 1.0, top-k 20,
top-p 0.95, sent with every request) match the Kaggle notebook. The 3090 serves W4A16 weights with fp16 SSM state
(Kaggle: NVFP4, fp32 state) and caps context at 131k (Kaggle: 262k). Expect lower accuracy than NVFP4 (holdout30:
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
EXTRA_INSTRUCTION = ""                # text inserted before "Your response:" (empty = exact Kaggle prompt)
DATA = "/home/jcole75/arc2026/data"
HOLDOUT30 = "/home/jcole75/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json"
LOG_DIR = "/media/jcole75/8T/arc2026-runs/lab_single_item"
LIVE_TAIL_CHARS = 2500                # how much of the reasoning tail to show while streaming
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
## The Kaggle prompt

ARC Prize's `system_prompt.txt` (the template used for their published 42.4% and by our Kaggle notebook), rendered as
JSON grids. The chat template adds the reasoning-effort system line. The answer is the last well-formed grid in the
reply content.
""")

code(r'''
TEMPLATE = """You are participating in a puzzle solving competition. You are an expert at solving puzzles.

Below is a list of input and output pairs with a pattern. Your goal is to identify the pattern or transformation in the training examples that maps the input to the output, then apply that pattern to the test input to give a final output.

Respond in the format of the training output examples

--Training Examples--
{training_examples}
--End of Training Examples--

--Test Input--
{test_input}
--End of Test Input--

Your response:"""


def build_prompt(task, test_index, template=None, extra_instruction=None):
    template = template or TEMPLATE
    ex = "".join(f"--Example {i}-- \n\n INPUT: \n\n{json.dumps(p['input'])}\n\nOUTPUT: \n\n{json.dumps(p['output'])}\n\n"
                 for i, p in enumerate(task["train"]))
    prompt = template.format(training_examples=ex, test_input=json.dumps(task["test"][test_index]["input"]))
    extra = EXTRA_INSTRUCTION if extra_instruction is None else extra_instruction
    if extra:
        prompt = prompt.replace("Your response:", extra.strip() + "\n\nYour response:")
    return prompt


GRID_RE = re.compile(r"\[\s*\[[\d,\s\[\]]*\]\s*\]")


def all_grids(text):
    out = []
    for m in GRID_RE.finditer(text or ""):
        try:
            g = json.loads(m.group(0))
        except ValueError:
            continue
        if g and all(isinstance(r, list) and r and all(isinstance(x, int) for x in r) for r in g) and len({len(r) for r in g}) == 1:
            out.append((m.start(), g))
    return out


def parse_grid(text):
    grids = all_grids(text)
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

`run(task_id, test_index=0, **overrides)` streams the reasoning live (tail only; press the stop button to cut a run
short and keep the partial result), then shows the answer vs the truth, the stats, and where (if anywhere) the
correct grid appeared inside the reasoning. Overrides: `effort`, `max_tokens`, `seed`, `sampling`, `extra_instruction`,
`template`, `prompt` (a fully custom user message).
""")

code(r"""
RUNS = []


def run(task_id, test_index=0, effort=None, max_tokens=None, seed="default", sampling=None, extra_instruction=None,
        template=None, prompt=None, note=""):
    model, ctx = server_info()
    model = MODEL or model
    effort = effort or REASONING_EFFORT
    user = prompt or build_prompt(CH[task_id], test_index, template, extra_instruction)
    messages = [{"role": "user", "content": user}]
    n_prompt = count_prompt_tokens(model, messages, effort)
    cap = max_tokens or MAX_TOKENS
    if ctx and n_prompt:
        cap = min(cap, ctx - n_prompt - 16)
    body = {"model": model, "messages": messages, "max_tokens": cap, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"reasoning_effort": effort},
            **(sampling or SAMPLING)}
    s = SEED if seed == "default" else seed
    if s is not None:
        body["seed"] = s
    spec0 = spec_counters()
    reasoning, content, usage, finish = [], [], None, None
    t0 = time.time(); t_first = None; last_draw = 0; interrupted = False
    handle = display(HTML("<i>waiting for the first token…</i>"), display_id=True)
    try:
        with requests.post(f"{BASE_URL}/v1/chat/completions", json=body, stream=True, timeout=(10, 7200)) as r:
            r.raise_for_status()
            for line in r.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                ev = json.loads(data)
                if ev.get("usage"):
                    usage = ev["usage"]
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    rpiece = d.get("reasoning") or d.get("reasoning_content") or ""
                    cpiece = d.get("content") or ""
                    if (rpiece or cpiece) and t_first is None:
                        t_first = time.time()
                    reasoning.append(rpiece); content.append(cpiece)
                    finish = ch.get("finish_reason") or finish
                if time.time() - last_draw > 0.7:
                    last_draw = time.time(); R = "".join(reasoning); C = "".join(content)
                    el = time.time() - (t_first or t0)
                    tail = (C[-LIVE_TAIL_CHARS:] if C else R[-LIVE_TAIL_CHARS:])
                    phase = "ANSWER" if C else "reasoning"
                    handle.update(HTML(f"<b>{task_id}[{test_index}] {phase}</b> — {len(R):,} reasoning chars, "
                                       f"{len(C):,} answer chars, {el:,.0f}s<pre style='white-space:pre-wrap;font-size:11px;"
                                       f"max-height:340px;overflow:auto'>{_esc(tail)}</pre>"))
    except KeyboardInterrupt:
        interrupted = True
    t1 = time.time()
    R, C = "".join(reasoning), "".join(content)
    handle.update(HTML(f"<b>{task_id}[{test_index}] done</b> ({'interrupted' if interrupted else finish})"))
    pred = parse_grid(C)
    display(Markdown("### Reply content"))
    display(HTML(f"<pre style='white-space:pre-wrap;font-size:11px;max-height:260px;overflow:auto'>{_esc(C) or '(empty)'}</pre>"))
    info = show_answer(task_id, test_index, pred)

    # ---- stats ----
    spec1 = spec_counters()
    comp = (usage or {}).get("completion_tokens")
    c_tok = text_tokens(model, C) if C else 0
    r_tok = ((usage or {}).get("completion_tokens_details") or {}).get("reasoning_tokens") or (
        comp - c_tok if comp is not None and c_tok is not None else None)
    decode_s = t1 - (t_first or t0)
    acc_len = None
    if spec0 and spec1 and spec0.get("spec_decode_num_drafts_total") is not None:
        drafts = spec1["spec_decode_num_drafts_total"] - spec0["spec_decode_num_drafts_total"]
        acc = spec1["spec_decode_num_accepted_tokens_total"] - spec0["spec_decode_num_accepted_tokens_total"]
        acc_len = round(1 + acc / drafts, 3) if drafts else None
    truth = SOL[task_id][test_index]
    hits = [pos for pos, g in all_grids(R) if g == truth]
    stats = {"task": task_id, "test_index": test_index, "source": SRC[task_id], "finish": "interrupted" if interrupted else finish,
             "prompt_tokens": (usage or {}).get("prompt_tokens") or n_prompt, "completion_tokens": comp,
             "reasoning_tokens": r_tok, "answer_tokens": c_tok, "max_tokens": cap,
             "ttft_s": round((t_first or t1) - t0, 1), "wall_s": round(t1 - t0, 1),
             "decode_tok_per_s": round(comp / decode_s, 1) if comp and decode_s > 0 else None,
             "mtp_mean_acceptance_length": acc_len, "grids_in_reasoning": len(all_grids(R)),
             "truth_seen_in_reasoning": bool(hits),
             "truth_first_seen_at": f"{hits[0] / max(len(R), 1):.0%} of reasoning" if hits else None,
             "effort": effort, "seed": s, "sampling": sampling or SAMPLING, "note": note, **info}
    display(Markdown("### Stats\n" + "\n".join(f"- **{k}**: {v}" for k, v in stats.items()
                                                 if k not in ("sampling",))))
    rec = {**stats, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "model": model, "base_url": BASE_URL,
           "prompt": user, "reasoning": R, "content": C}
    path = Path(LOG_DIR) / f"{time.strftime('%Y%m%d_%H%M%S')}_{task_id}_{test_index}.json.gz"
    with gzip.open(path, "wt") as fh:
        json.dump(rec, fh)
    rec["path"] = str(path); RUNS.append(rec)
    return rec


def _esc(s):
    return (s or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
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
        print(f"{r['time']:19s} {r['task']:10s} {r['test_index']:1d} {res:12s} {str(r.get('prompt_tokens')):>6s} "
              f"{str(r.get('completion_tokens')):>7s} {str(r.get('reasoning_tokens')):>7s} {str(r.get('decode_tok_per_s')):>6s} "
              f"{str(r.get('mtp_mean_acceptance_length')):>5s}  {r.get('note', '')}")


def load_run(path):
    return json.load(gzip.open(path, "rt"))
""")

md("## Try it")

code(r"""
print(server_info())        # (model id, max context): confirms the server is up
list_tasks("holdout30", n=15)
""")

code(r"""
TASK = "16b78196"            # pick any id from list_tasks(...)
show_task(TASK)
""")

code(r"""
rec = run(TASK, test_index=0, note="kaggle prompt")
""")

code(r"""
# Variants for quick iteration, e.g.:
# rec = run(TASK, 0, extra_instruction="Solve concisely, avoid unnecessary steps.", note="concise")
# rec = run(TASK, 0, effort="medium", note="medium effort")
# rec = run(TASK, 0, seed=None, note="fresh sample")
# reasoning(find="Test")     # read around a phrase in the last run's reasoning
history()
""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3 (arc2026 .venv)", "language": "python"}
out = ROOT / "notebooks/arc2_single_item_lab.ipynb"
nbf.write(nb, out)
print(out)
