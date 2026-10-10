#!/usr/bin/env python3
"""Generated tokens per Haiku subagent run, from the subagent transcript files (task output JSONL): sum of output_tokens
(thinking included) over distinct assistant messages, keyed variant/task from the prompt path in the first user turn.
Also writes OUT_turns.json (tokens per user turn: first prompt, then each SendMessage follow-up) and OUT_models.json.
usage: haiku_tokens.py TASKS_DIR OUT.json
"""
import glob, json, re, sys

res = {}; patched = {}; turns = {}
models = {}
for p in glob.glob(sys.argv[1].rstrip("/") + "/*.output"):
    try:
        L = [x for x in (json.loads(l) for l in open(p)) if isinstance(x, dict)]
    except (ValueError, OSError):
        continue
    first = next((l for l in L if l.get("type") == "user"), None)
    txt = json.dumps(first.get("message", {})) if first else ""
    m = re.search(r"promptopt/haiku2?/prompts/([\w\-]+)/(\w+)\.txt", txt)
    if not m:
        continue
    msgs = {}; final = {}; order = []; cc = {}; writes = set(); turn_of = {}; turn = -1
    model = next((l["message"].get("model") for l in L if l.get("type") == "assistant" and isinstance(l.get("message"), dict)), None)
    for l in L:
        msg = l.get("message")
        if l.get("type") == "user" and isinstance(msg, dict) and not (isinstance(msg.get("content"), list) and any(
                isinstance(b, dict) and b.get("type") == "tool_result" for b in msg["content"])):
            if not json.dumps(msg.get("content"))[:40].startswith('"Output token limit hit'):
                turn += 1  # a new user turn (the first prompt or a SendMessage follow-up), not a tool result or the
                # harness's automatic continuation after the 32k output cap
        if l.get("type") == "assistant" and isinstance(msg, dict) and msg.get("usage"):
            mid = msg.get("id") or id(msg)
            if mid not in msgs:
                order.append(mid); turn_of[mid] = turn
            msgs[mid] = max(msgs.get(mid, 0), msg["usage"].get("output_tokens", 0))
            final[mid] = final.get(mid) or msg.get("stop_reason") is not None
            cc[mid] = msg["usage"].get("cache_creation_input_tokens", 0)
            if any(isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name") == "Write" for b in msg.get("content", [])):
                writes.add(mid)
    # Some transcripts keep only a mid-stream usage snapshot (output_tokens 2-3, no stop_reason) for the message that
    # writes the reply. Its true output (thinking included) is what the next request adds to the cache: the next message's
    # cache_creation_input_tokens minus the short Write tool result (~100 tokens).
    fixed = 0
    for i, mid in enumerate(order):
        if mid in writes and not final[mid] and i + 1 < len(order):
            est = cc[order[i + 1]] - 100
            if est > msgs[mid]:
                msgs[mid] = est; fixed += 1
    res[f"{m.group(1)}/{m.group(2)}"] = sum(msgs.values())
    per = [0] * (max(turn_of.values(), default=0) + 1)
    for mid, v in msgs.items():
        per[turn_of[mid]] += v
    turns[f"{m.group(1)}/{m.group(2)}"] = per
    if fixed:
        patched[f"{m.group(1)}/{m.group(2)}"] = fixed
    models[f"{m.group(1)}/{m.group(2)}"] = model
json.dump(res, open(sys.argv[2], "w"), indent=0)
json.dump(turns, open(sys.argv[2].replace(".json", "_turns.json"), "w"), indent=0)
json.dump(models, open(sys.argv[2].replace(".json", "_models.json"), "w"), indent=0)
print(len(res), "runs;", len(patched), "with a patched truncated usage record")
