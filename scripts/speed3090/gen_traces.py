#!/usr/bin/env python3
"""Generate real xhigh ARC-2 reasoning traces (direct-phase prompt) and keep the full text (3090 speed study).

Each record: task, test_index, prompt_text (chat template rendered up to and including '<think>\\n'),
reasoning (raw continuation text), completion_tokens, finish_reason, seconds. Also logs server-side throughput
samples so the run doubles as a natural-workload measurement.

usage: gen_traces.py --n 8 --concurrency 4 --max-tokens 100000 --out traces.jsonl
"""
import argparse
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from direct_arm import build_prompt  # noqa: E402

CH = "/home/jcole75/arc2026/dist/kaggle-datasets/arc2-holdout30-drm-test/arc-agi-2_evaluation_holdout30_challenges.json"
TEMPLATE = "/home/jcole75/arc2026/scripts/arcprize_system_prompt.txt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:18090")
    ap.add_argument("--model", default="q27")
    ap.add_argument("--tokenizer", default="/home/jcole75/models/qwen38-27b-nvfp4-hf-snapshot-v2")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=100000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    ch = json.load(open(CH)); template = Path(TEMPLATE).read_text()
    jobs = [(t, 0) for t in sorted(ch)][args.skip:args.skip + args.n]
    lock = threading.Lock(); it = iter(jobs)

    def worker():
        while True:
            with lock:
                job = next(it, None)
            if job is None:
                return
            t, j = job
            user = build_prompt(template, ch[t], j)
            prompt_text = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                                  add_generation_prompt=True, reasoning_effort="xhigh")
            body = {"model": args.model, "prompt": prompt_text, "max_tokens": args.max_tokens, "seed": 7 + len(t), "temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0,
                    "stream": True, "stream_options": {"include_usage": True}, "skip_special_tokens": False}
            t0 = time.time(); text = []; usage = None; fin = None
            rq = urllib.request.Request(args.base_url + "/v1/completions", data=json.dumps(body).encode(),
                                        headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(rq, timeout=14400) as resp:
                    for line in resp:
                        line = line.decode().strip()
                        if not line.startswith("data:") or line == "data: [DONE]":
                            continue
                        ev = json.loads(line[5:])
                        for c in ev.get("choices") or []:
                            text.append(c.get("text") or "")
                            fin = c.get("finish_reason") or fin
                        if ev.get("usage"):
                            usage = ev["usage"]
            except Exception as e:  # noqa: BLE001
                fin = f"error: {e}"
            full = "".join(text)
            rec = {"task": t, "test_index": j, "prompt_text": prompt_text, "reasoning": full.split("</think>")[0],
                   "full_text": full, "completion_tokens": (usage or {}).get("completion_tokens"),
                   "finish_reason": fin, "seconds": round(time.time() - t0, 1)}
            with lock:
                with open(args.out, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
            print(t, rec["completion_tokens"], fin, rec["seconds"], flush=True)

    ws = [threading.Thread(target=worker) for _ in range(args.concurrency)]
    for w in ws:
        w.start()
    for w in ws:
        w.join()


if __name__ == "__main__":
    main()
