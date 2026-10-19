#!/usr/bin/env python3
"""Extract rejection-sampling fine-tuning examples from an ARCsmith (R56-harness) run.

Accept a task only if EVERY test output is exactly correct (top-2) against host solutions.
For accepted tasks, emit one example per tool-bearing model request in that task's OpenCode
sessions (matched via the x-session-id header): the request's messages+tools as context and the
reassembled streamed reply (reasoning, content, tool_calls) as the target. Auxiliary requests
without tools (compaction, titles) are dropped. At most --max-sessions sessions per task.

Usage: extract_arcsmith_rft_examples.py <run_eval_dir> <solutions.json> <out.jsonl> [--exclude ids.json]
"""
import argparse
import json
import os
from collections import defaultdict
from pathlib import Path


def sse_reply(body: str):
    reasoning, content, calls = [], [], {}
    finish = None
    for line in body.splitlines():
        if not line.startswith("data: ") or line.strip() == "data: [DONE]":
            continue
        try:
            ev = json.loads(line[6:])
        except ValueError:
            continue
        for ch in ev.get("choices") or []:
            d = ch.get("delta") or {}
            if d.get("reasoning") or d.get("reasoning_content"):
                reasoning.append(d.get("reasoning") or d.get("reasoning_content"))
            if d.get("content"):
                content.append(d["content"])
            for tc in d.get("tool_calls") or []:
                slot = calls.setdefault(tc.get("index", 0), {"id": None, "type": "function",
                                                            "function": {"name": "", "arguments": ""}})
                slot["id"] = tc.get("id") or slot["id"]
                fn = tc.get("function") or {}
                slot["function"]["name"] += fn.get("name") or ""
                slot["function"]["arguments"] += fn.get("arguments") or ""
            finish = ch.get("finish_reason") or finish
    return {"reasoning": "".join(reasoning), "content": "".join(content),
            "tool_calls": [calls[i] for i in sorted(calls)], "finish_reason": finish}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("solutions")
    ap.add_argument("out")
    ap.add_argument("--exclude", help="json list/dict of task ids that must never be used (e.g. holdout30)")
    ap.add_argument("--max-sessions", type=int, default=2)
    args = ap.parse_args()
    run = Path(args.run_dir)
    sols = json.loads(Path(args.solutions).read_text())
    excluded = set(json.loads(Path(args.exclude).read_text())) if args.exclude else set()
    records = json.loads((run / "records.json").read_text())["records"]
    sub = json.loads((run / "submission.json").read_text())
    ok = {}
    for t, rows in sols.items():
        if t in sub and t not in excluded:
            ok[t] = all(sol in (sub[t][j].get("attempt_1"), sub[t][j].get("attempt_2"))
                        for j, sol in enumerate(rows) if j < len(sub[t]))
    sessions = defaultdict(list)
    for r in records:
        t = r.get("task_id")
        if not ok.get(t):
            continue
        for st in r.get("stages") or []:
            sid = st.get("session_id")
            if sid and sid not in sessions[t]:
                sessions[t].append(sid)
    keep = {sid: t for t, sids in sessions.items() for sid in sids[: args.max_sessions]}
    n = dropped_aux = 0
    with open(args.out, "w") as fh:
        for d in sorted(os.listdir(run / "capture")):
            c = run / "capture" / d
            try:
                meta = json.loads((c / "request.json").read_text())
            except (OSError, ValueError):
                continue
            sid = dict((k.lower(), v) for k, v in meta.get("headers", [])).get("x-session-id")
            if sid not in keep or "_post_" not in d:
                continue
            body = json.loads((c / "request.body").read_text() or "{}")
            if not body.get("tools"):
                dropped_aux += 1
                continue
            if not (c / "response.body").is_file():
                continue  # request still in flight at shutdown
            reply = sse_reply((c / "response.body").read_text(errors="ignore"))
            if reply["finish_reason"] not in ("stop", "tool_calls"):
                continue
            fh.write(json.dumps({"task_id": keep[sid], "session_id": sid, "capture": d,
                                 "messages": body["messages"], "tools": body["tools"],
                                 "target": reply}) + "\n")
            n += 1
    print(json.dumps({"tasks_correct": sum(ok.values()), "tasks_scored": len(ok),
                      "sessions_kept": len(keep), "examples": n, "aux_dropped": dropped_aux}))


if __name__ == "__main__":
    main()
