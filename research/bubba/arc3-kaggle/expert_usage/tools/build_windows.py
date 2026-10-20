"""
Author: Claude Opus 5.5 (Bubba sub-agent, arc-expert-usage)
Date: 28-September-2026
PURPOSE: Cut the ARC-3 game transcripts (distill/extract_sft.py output, game granularity, held-out
  games already fenced out) into serve-shaped request windows for the expert-usage measurement:
  system prompt + up to 30 assistant turns (the harness's history depth) with their user/tool turns,
  reasoning kept as reasoning_content (the chat template renders it), board images kept. Samples
  windows evenly across game codes up to a token budget. Asserts no held-out game survives.
SRP/DRY check: Pass - message reconstruction and image rendering are the harness's (extract_sft.py);
  this only windows and samples.
"""
import json, random, sys, collections, re
HELD_OUT = {"vc33", "ar25", "sb26", "re86", "su15", "tr87", "tu93", "as66"}
src, out, budget = sys.argv[1], sys.argv[2], int(sys.argv[3])
# Optional: a previous windows file whose windows must not be reused (replicate pass), and a seed.
skip = set()
if len(sys.argv) > 4:
    skip = {json.dumps(json.loads(l)["messages"][1:3]) for l in open(sys.argv[4])}
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
WIN, MAXCH = 30, 240_000  # assistant turns per window; char cap keeps prompts under the 102,400 context


def est(msgs):
    t = 0
    for m in msgs:
        c = m.get("content")
        if isinstance(c, list):
            for p in c:
                t += len(p.get("text", "")) / 3.2 if p.get("type") == "text" else 70
        elif c:
            t += len(c) / 3.2
        t += len(m.get("reasoning") or "") / 3.2
        t += len(json.dumps(m.get("tool_calls") or "")) / 3.2
    return int(t)


def windows(msgs):
    sysm = msgs[0]; body = msgs[1:]
    cur, n = [], 0
    for m in body:
        if m["role"] == "user" and n >= WIN:
            yield [sysm] + cur; cur, n = [], 0
        cur.append(m); n += m["role"] == "assistant"
    if cur and any(m["role"] == "assistant" for m in cur):
        yield [sysm] + cur


by_code = collections.defaultdict(list)
for line in open(src):
    r = json.loads(line)
    code = r["game_id"].split("-")[0]
    assert code not in HELD_OUT, code
    for w in windows(r["messages"]):
        if w[1]["role"] != "user":
            continue
        # trim from the front (keeping system) if too long
        while len(json.dumps(w)) > MAXCH and len(w) > 3:
            i = next((j for j in range(2, len(w)) if w[j]["role"] == "user"), None)
            if i is None: break
            w = [w[0]] + w[i:]
        if json.dumps(w[1:3]) in skip:
            continue
        by_code[code].append({"game_id": r["game_id"], "record": r["id"], "messages": w, "est_tokens": est(w)})
rng = random.Random(seed)
for v in by_code.values(): rng.shuffle(v)
per_code = budget // len(by_code)
picked = []
for code, v in sorted(by_code.items()):
    tot = 0
    for w in v:
        if tot >= per_code: break
        picked.append(w); tot += w["est_tokens"]
rng.shuffle(picked)
with open(out, "w") as f:
    for w in picked: f.write(json.dumps(w) + "\n")
stats = {c: (len(v), sum(w["est_tokens"] for w in v)) for c, v in sorted(by_code.items())}
print("codes", len(by_code), "available windows/tokens", stats)
print("picked windows", len(picked), "est tokens", sum(w["est_tokens"] for w in picked))
print("held-out codes present:", sorted(HELD_OUT & set(by_code)))
