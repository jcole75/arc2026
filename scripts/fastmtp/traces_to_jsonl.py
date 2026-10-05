#!/usr/bin/env python3
"""Turn direct_arm.py --save-traces files into pre-tokenized Speculators rows (input_ids + loss_mask).

Each trace is rendered exactly as the server saw it: chat template with the xhigh system line and the
generation prompt ending in "<think>\n", then the reasoning, "\n</think>\n\n", the answer and <|im_end|>.
Loss is on generated tokens only. Long traces yield several rows: row k is prompt + generated[:end_k] with the
loss mask on its last `window` generated tokens, so deep-reasoning positions are trained with full context.

usage: traces_to_jsonl.py --tokenizer DIR --traces DIR [DIR ...] --out rows.jsonl [--max-len 32768] [--window 16384]
"""
import argparse, glob, gzip, json, os

from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--traces", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-len", type=int, default=32768, help="longest row (prompt + generated prefix)")
    ap.add_argument("--window", type=int, default=16384, help="loss-masked generated tokens per row")
    ap.add_argument("--effort", default="xhigh")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    files = sorted(f for d in a.traces for f in glob.glob(os.path.join(d, "*.json.gz")))
    rows = gen_tokens = 0
    with open(a.out, "w") as fo:
        for f in files:
            tr = json.load(gzip.open(f, "rt"))
            if not tr.get("reasoning") and not tr.get("content"):
                continue
            prompt = tok.apply_chat_template(tr["messages"], tokenize=False, add_generation_prompt=True,
                                             reasoning_effort=a.effort)
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            if tr.get("reasoning"):
                text = tr["reasoning"].strip("\n") + "\n</think>\n\n" + (tr.get("content") or "").strip()
            else:  # server without a reasoning parser: the content already holds "...</think>\n\nanswer"
                text = tr["content"]
            g_ids = tok(text + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
            room = a.max_len - len(p_ids)
            if room < 1024:
                continue
            # Rows end at the window boundaries; only the first row can use more than `window` tokens when the
            # prefix fits, the rest train on the window just before their end.
            end, prev_end = min(len(g_ids), room), 0
            while True:
                start = prev_end
                if end <= room:
                    ids, start_in = p_ids + g_ids[:end], len(p_ids) + start
                else:  # deeper than max-len: prompt + the most recent `room` generated tokens
                    ids = p_ids + g_ids[end - room:end]
                    start_in = len(ids) - (end - start)
                mask = [0] * start_in + [1] * (len(ids) - start_in)
                fo.write(json.dumps({"input_ids": ids, "loss_mask": mask}) + "\n")
                rows += 1; gen_tokens += end - start
                if end >= len(g_ids):
                    break
                prev_end, end = end, min(len(g_ids), end + a.window)
    print(json.dumps({"traces": len(files), "rows": rows, "trained_tokens": gen_tokens}))


if __name__ == "__main__":
    main()
