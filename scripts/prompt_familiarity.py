#!/usr/bin/env python3
"""Prompt familiarity probe (Jack 10-25: were the Qwen models tuned on the ARC Prize harness traces, prompt included?).

One prefill per (task, template) on a vLLM server (chat completions, prompt_logprobs=0, max_tokens=1): the mean
log-prob per token of the template's instruction text (everything before "--Training Examples--"), of its marker
lines + "Your response:", and of the grids, for the exact ARC Prize prompt and paraphrases of similar length. A
template the model was trained on shows a clearly higher instruction log-prob (memorised text approaches 0 nats/token
after its first words) than equally plain paraphrases; the grid log-prob says whether the original framing also makes
the puzzle text more predictable.

  python prompt_familiarity.py --base-url http://127.0.0.1:8000 --model fnx --tasks 12 --out fam.json
"""
import argparse
import json
import statistics
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import direct_arm as da  # noqa: E402

MARKERS = ("\n\n--Training Examples--\n{training_examples}\n--End of Training Examples--\n\n--Test Input--\n{test_input}"
           "\n--End of Test Input--\n\nYour response:")
TEMPLATES = {
    "arcprize": open(Path(__file__).resolve().parent / "arcprize_system_prompt.txt").read().rstrip("\n"),
    # paraphrases: same content, structure and markers, similar length, equally plain wording
    "para1": ("You are taking part in a contest of puzzles. You are skilled at solving them.\n\n"
              "The following is a set of input and output pairs that share a pattern. Your task is to find the pattern "
              "or transformation in the training examples that turns each input into its output, then use that "
              "pattern on the test input to produce a final output.\n\nAnswer in the same format as the training "
              "output examples" + MARKERS),
    "para2": ("This is a puzzle-solving competition and you are an expert puzzle solver.\n\n"
              "Here are several pairs of inputs and outputs that follow a common pattern. Work out which pattern or "
              "transformation in the training examples maps every input to its output, and then apply it to the test "
              "input to give the final output.\n\nReply using the format of the training output examples" + MARKERS),
    # a control with the original's sentences in a different order (same words, unfamiliar sequence)
    "shuffled": ("Below is a list of input and output pairs with a pattern. You are an expert at solving puzzles. "
                 "You are participating in a puzzle solving competition.\n\nRespond in the format of the training "
                 "output examples. Your goal is to identify the pattern or transformation in the training examples "
                 "that maps the input to the output, then apply that pattern to the test input to give a final output."
                 + MARKERS),
}


def prefill(base, model, text):
    body = {"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": 1, "temperature": 0,
            "prompt_logprobs": 0}
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    out = json.loads(urllib.request.urlopen(req, timeout=600).read())
    toks = []
    for entry in out["prompt_logprobs"]:
        if not entry:
            continue
        if len(entry) != 1:  # prompt_logprobs=0: only the actual prompt token
            raise SystemExit(f"expected one logprob entry per prompt token, got {len(entry)}")
        v = next(iter(entry.values()))
        toks.append((v.get("decoded_token") or "", v["logprob"]))
    return toks


def segments(toks, text):
    """Mean log-prob per token for instruction / markers / grids, by character offsets of the decoded tokens."""
    full = "".join(t for t, _ in toks)
    start = full.find(text[:40])
    if start < 0:
        raise SystemExit("could not locate the user text in the decoded prompt")
    instr_end = start + text.index("--Training Examples--")
    grid_spans = []
    for a, b in (("--Training Examples--\n", "\n--End of Training Examples--"), ("--Test Input--\n", "\n--End of Test Input--")):
        i = text.index(a) + len(a)
        grid_spans.append((start + i, start + text.index(b)))
    end = start + len(text)
    seg = {"instruction": [], "markers": [], "grids": []}
    pos = 0
    for t, lp in toks:
        mid = pos + len(t) / 2
        pos += len(t)
        if mid < start or mid > end:
            continue
        if mid < instr_end:
            seg["instruction"].append(lp)
        elif any(a <= mid < b for a, b in grid_spans):
            seg["grids"].append(lp)
        else:
            seg["markers"].append(lp)
    return {k: (round(statistics.mean(v), 4), len(v)) for k, v in seg.items() if v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="fnx")
    ap.add_argument("--challenges", default=str(Path(__file__).resolve().parents[1] / "data/arc-agi-2_evaluation_challenges.json"))
    ap.add_argument("--tasks", type=int, default=12)
    ap.add_argument("--max-chars", type=int, default=12000, help="skip tasks whose prompt is longer (prefill cost)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ch = json.load(open(a.challenges))
    picked = [t for t in sorted(ch) if len(da.build_prompt(TEMPLATES["arcprize"], ch[t], 0)) <= a.max_chars][:a.tasks]
    rows = []
    for t in picked:
        for name, tpl in TEMPLATES.items():
            text = da.build_prompt(tpl, ch[t], 0)
            rows.append({"task": t, "template": name, **segments(prefill(a.base_url, a.model, text), text)})
            print(json.dumps(rows[-1]), flush=True)
    summary = {}
    for name in TEMPLATES:
        rs = [r for r in rows if r["template"] == name]
        summary[name] = {k: round(statistics.mean(r[k][0] for r in rs), 4) for k in ("instruction", "markers", "grids")}
    Path(a.out).write_text(json.dumps({"rows": rows, "summary": summary}, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
