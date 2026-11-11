"""
Author: Claude Opus 5.5 (Bubba sub-agent, arc-expert-usage)
Date: 28-September-2026
PURPOSE: Feed the calibration windows (build_windows.py) to the measurement server as prefill-only
  chat requests (max_tokens=1): board images inline as data URLs, reasoning as the `reasoning` field,
  the harness's python tool declared. The server-side hook counts expert picks; this script only
  sends and logs prompt token counts / timings to a JSONL progress log. Resumable (skips done ids).
SRP/DRY check: Pass - transport only; statistics live in the server hook.
"""
import base64, json, sys, time, urllib.request, os
url, windows, log = sys.argv[1], sys.argv[2], sys.argv[3]
limit = int(sys.argv[4]) if len(sys.argv) > 4 else 10**9
TOOL_DESC = ("Run one ephemeral Python snippet against the current game. Core globals are `current_frame`, "
             "`previous_frame`, `history`, `last_transition`, `last_action_result`, `valid_actions`, "
             "`last_animation`, and `action(actions)`.")
TOOLS = [{"type": "function", "function": {"name": "python", "description": TOOL_DESC, "parameters": {
    "type": "object", "properties": {"code": {"type": "string", "description": "Python code to run."}},
    "required": ["code"]}}}]
_img = {}


def img(path):
    if path not in _img:
        _img[path] = "data:image/png;base64," + base64.b64encode(open(path, "rb").read()).decode()
    return _img[path]


def convert(msgs):
    out = []
    for m in msgs:
        m = dict(m)
        c = m.get("content")
        if isinstance(c, list):
            m["content"] = [{"type": "image_url", "image_url": {"url": img(p["image"])}} if p.get("type") == "image"
                            else {"type": "text", "text": p.get("text", "")} for p in c]
        if m["role"] == "assistant":
            # vLLM hands the assistant's `reasoning` field to the template (checked with /tokenize:
            # `reasoning_content` is silently dropped on this build).
            if m.get("content") is None:
                m["content"] = ""
        out.append(m)
    return out


done = set()
if os.path.exists(log):
    for l in open(log):
        d = json.loads(l)
        if d.get("ok"): done.add(d["i"])
n = 0
for i, line in enumerate(open(windows)):
    if n >= limit: break
    if i in done: continue
    w = json.loads(line)
    msgs = w["messages"]
    t = time.time()
    rec = {"i": i, "game_id": w["game_id"], "est_tokens": w["est_tokens"], "trimmed": 0}
    while True:
        body = {"model": "qwen3.8-flash-next", "messages": convert(msgs), "tools": TOOLS,
                "max_tokens": 1, "temperature": 0}
        try:
            req = urllib.request.Request(url + "/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            d = json.loads(urllib.request.urlopen(req, timeout=1800).read())
            rec.update(ok=True, prompt_tokens=d["usage"]["prompt_tokens"])
            break
        except Exception as e:
            err = e.read().decode()[:300] if hasattr(e, "read") else str(e)[:300]
            # Too long for the 102,400 context: drop the oldest user-turn block (serve-time behaviour).
            nxt = next((j for j in range(2, len(msgs)) if msgs[j]["role"] == "user"), None)
            if "context" in err.lower() and nxt is not None and len(msgs) > 3:
                msgs = [msgs[0]] + msgs[nxt:]; rec["trimmed"] += 1; continue
            rec.update(ok=False, error=err)
            break
    rec["secs"] = round(time.time() - t, 1)
    with open(log, "a") as f: f.write(json.dumps(rec) + "\n")
    print(rec, flush=True)
    n += 1
