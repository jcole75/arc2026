#!/usr/bin/env python3
"""Teacher-forcing corpus for the KL probe: the full model's own held-out reasoning traces as token ids.

Each trace (from fnx_capture --save-traces: messages, reasoning, content) becomes the chat-templated prompt plus
the assistant turn the model wrote (<think> reasoning </think> answer), cut at --max-tokens. Run in the vLLM venv
(the model's tokenizer). Usage: tf_corpus.py TRACES.json.gz MODEL_DIR OUT.json [--max-tokens 24576]
"""
import argparse
import gzip
import json
from pathlib import Path

from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", type=Path)
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--max-tokens", type=int, default=24576)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(str(a.model_dir))
    traces = json.load(gzip.open(a.traces))
    items = []
    for t in traces:
        prompt = tok.apply_chat_template(t["messages"], add_generation_prompt=True, tokenize=False)
        opened = prompt.rstrip().endswith("<think>")
        completion = ("" if opened else "<think>\n") + (t.get("reasoning") or "") + "\n</think>\n\n" + (
            t.get("content") or "")
        p_ids = tok.encode(prompt, add_special_tokens=False)
        c_ids = tok.encode(completion, add_special_tokens=False)
        ids = (p_ids + c_ids)[: a.max_tokens]
        if len(ids) - len(p_ids) < 64:
            continue
        items.append({"key": f"{t['task']}_{t.get('test_index', 0)}_a{t.get('attempt', 1)}", "prompt_len": len(p_ids),
                      "ids": ids})
    a.out.write_text(json.dumps(items))
    print(json.dumps({"traces": len(traces), "items": len(items), "tokens": sum(len(i["ids"]) for i in items),
                      "scored": sum(len(i["ids"]) - i["prompt_len"] for i in items)}))


if __name__ == "__main__":
    main()
