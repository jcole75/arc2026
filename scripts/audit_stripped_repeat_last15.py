#!/usr/bin/env python3
"""Build a bounded, label-safe audit receipt/report for the terminal tail."""
from __future__ import annotations

import collections
import datetime as dt
import hashlib
import json
import re
from pathlib import Path

RUN = "opencode_rlm27_prompt_short_stripped_repeat_n30_c16_20260914_v1"
ROOT = Path("/home/jcole75/arc2026")
ARCH = Path(f"/media/jcole75/8T/arc2026-runs/{RUN}_capture_archive")
HTTP = ARCH / "http_capture"
SCRATCH = ARCH / "scratch_last15"
PLAN = Path(f"/media/jcole75/8T/arc2026-runs/{RUN}_prepared/bundle/PLAN.json")
OUT = ROOT / "docs/experiments"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jload(p: Path, default=None):
    try:
        return json.loads(p.read_text())
    except Exception:
        return default


def compact_ranges(nums):
    nums = sorted(set(nums))
    out = []
    for n in nums:
        if out and n == out[-1][-1] + 1:
            out[-1][-1] = n
        else:
            out.append([n, n])
    return [[a] if a == b else [a, b] for a, b in out]


def first_lines(s, n=4):
    return " ".join(s.strip().splitlines()[:n])[:1200]


def event_summary(p: Path):
    raw = p.read_bytes()
    h = hashlib.sha256(raw).hexdigest()
    rows = []
    bad = 0
    try:
        rows = [json.loads(x) for x in raw.decode().splitlines() if x.strip()]
    except Exception:
        for x in raw.decode(errors="replace").splitlines():
            if x.strip():
                try:
                    rows.append(json.loads(x))
                except Exception:
                    bad += 1
    types = collections.Counter(r.get("type") for r in rows)
    tools = collections.Counter()
    finish = collections.Counter()
    errors = 0
    writes = []
    tests = []
    timestamps = [r.get("timestamp") for r in rows if isinstance(r.get("timestamp"), (int, float))]
    total = input_tok = output_tok = reasoning_tok = 0
    sessions = sorted({r.get("sessionID") for r in rows if r.get("sessionID")})
    sigs = collections.Counter()
    sigdetail = {}
    for r in rows:
        part = r.get("part") or {}
        if r.get("type") == "tool_use":
            tool = part.get("tool") or "?"
            tools[tool] += 1
            state = part.get("state") or {}
            if state.get("status") == "error":
                errors += 1
            inp = state.get("input") or {}
            out = state.get("output") or state.get("error") or ""
            sigkey = hashlib.sha256(json.dumps([tool, inp, out], sort_keys=True, default=str).encode()).hexdigest()
            sigs[sigkey] += 1
            sigdetail[sigkey] = {"tool": tool, "command": str(inp.get("command", ""))[:300], "output_sha256": hashlib.sha256(str(out).encode()).hexdigest()}
            path = inp.get("filePath", "")
            if tool in {"write", "edit"}:
                writes.append({"tool": tool, "path": path})
            command = inp.get("command", "")
            if tool == "bash" and re.search(r"(?:python3|python)\s+[^\n]*tests\.py", command):
                txt = str(out)
                tests.append({
                    "command": command,
                    "status": state.get("status"),
                    "output_sha256": hashlib.sha256(txt.encode()).hexdigest(),
                    "output_first_lines": first_lines(txt),
                    "pass_marker": "training verification passed" in txt.lower() or "training_verified" in txt.lower(),
                })
        elif r.get("type") == "step_finish":
            finish[str(part.get("reason"))] += 1
            tok = part.get("tokens") or {}
            total += int(tok.get("total") or 0)
            input_tok += int(tok.get("input") or 0)
            output_tok += int(tok.get("output") or 0)
            reasoning_tok += int(tok.get("reasoning") or 0)
    return {
        "path": str(p), "bytes": len(raw), "sha256": h, "lines": len(rows),
        "step_starts": types.get("step_start", 0), "step_finishes": types.get("step_finish", 0),
        "unclosed_step_starts": max(0, types.get("step_start", 0) - types.get("step_finish", 0)),
        "event_counts": dict(sorted(types.items())), "tool_counts": dict(sorted(tools.items())),
        "finish_reason_counts": dict(sorted(finish.items())), "tool_errors": errors,
        "writes_or_edits": writes, "tests_py": tests, "sessions": sessions,
        "timestamp_first": min(timestamps) if timestamps else None, "timestamp_last": max(timestamps) if timestamps else None,
        "tokens": {"total": total, "input": input_tok, "output": output_tok, "reasoning": reasoning_tok},
        "max_exact_tool_signature_repeats": max(sigs.values()) if sigs else 0,
        "dominant_repeats": [{**sigdetail[k], "count": n} for k, n in sorted(sigs.items(), key=lambda kv: (-kv[1], kv[0]))[:5] if n > 1],
    }


def http_row(d: Path):
    rq = jload(d / "request.json", {}) or {}
    result = jload(d / "result.json", None)
    body = jload(d / "request.body", {}) or {}
    forwarded_body = jload(d / "forwarded_request.body", None) or body
    headers = {str(k).lower(): str(v) for k, v in rq.get("headers", [])}
    sid = headers.get("x-session-id") or headers.get("x-session-affinity")
    syschars = []
    syshashes = []
    fwd_syschars = []
    fwd_syshashes = []
    roles = []
    for m in body.get("messages", []) if isinstance(body, dict) else []:
        roles.append(m.get("role"))
        if m.get("role") == "system" and isinstance(m.get("content"), str):
            txt = m["content"]
            syschars.append(len(txt)); syshashes.append(hashlib.sha256(txt.encode()).hexdigest())
    for m in forwarded_body.get("messages", []) if isinstance(forwarded_body, dict) else []:
        if m.get("role") == "system" and isinstance(m.get("content"), str):
            txt = m["content"]
            fwd_syschars.append(len(txt)); fwd_syshashes.append(hashlib.sha256(txt.encode()).hexdigest())
    complete = bool(result and result.get("complete"))
    resp = d / ("response.body" if complete else "response.body.partial")
    if not resp.exists():
        resp = d / "response.body"
    response_sha = sha(resp) if resp.exists() else None
    response_bytes = resp.stat().st_size if resp.exists() else None
    usage = {}
    finish = collections.Counter()
    tool_names = collections.Counter()
    if resp.exists():
        for line in resp.read_text(errors="replace").splitlines():
            if not line.startswith("data: "):
                continue
            try: x = json.loads(line[6:])
            except Exception: continue
            for c in x.get("choices", []):
                if c.get("finish_reason"): finish[str(c["finish_reason"])] += 1
                for tc in (c.get("delta") or {}).get("tool_calls", []) or []:
                    fn = (tc.get("function") or {}).get("name")
                    if fn: tool_names[fn] += 1
            if x.get("usage"): usage = x["usage"]
    sequence = rq.get("sequence") or (result or {}).get("sequence")
    return {
        "sequence": sequence, "capture": d.name, "session_id": sid,
        "request_sha256": rq.get("body_sha256"), "forwarded_sha256": rq.get("forwarded_body_sha256"),
        "request_bytes": rq.get("body_bytes"), "started_unix": rq.get("started_unix"),
        "duration_seconds": (result or {}).get("duration_seconds"), "result_present": bool(result),
        "complete": (result or {}).get("complete") if result else False,
        "response_bytes": response_bytes, "response_sha256": response_sha,
        "prompt_filter": rq.get("prompt_filter"), "system_chars": syschars, "forwarded_system_chars": fwd_syschars, "forwarded_system_sha256": fwd_syshashes,
        "system_sha256": syshashes, "roles": roles, "usage": usage,
        "finish_reasons": dict(finish), "response_tool_names": dict(tool_names),
    }


def main():
    plan = jload(PLAN, {})
    task_ids = plan["task_ids"][-15:]
    source_files = {}
    for p in [PLAN, ARCH / "CAPTURE_INTEGRITY.json", ARCH / "HTTP_CAPTURE_SHA256_MANIFEST.json"]:
        source_files[str(p)] = {"bytes": p.stat().st_size, "sha256": sha(p)}
    integrity = jload(ARCH / "CAPTURE_INTEGRITY.json", {})
    # Session -> task from all copied event files. Exact aliases are intentionally deduped below.
    task_sessions = collections.defaultdict(set)
    occurrences = []
    unique = {}
    for tid in task_ids:
        d = SCRATCH / f"scratch_{tid}"
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*")):
            if not p.is_file():
                continue
            rel = str(p.relative_to(d))
            source_files[f"{tid}/{rel}"] = {"bytes": p.stat().st_size, "sha256": sha(p)}
            if rel.endswith(".events.jsonl"):
                sm = event_summary(p)
                for sid in sm["sessions"]: task_sessions[sid].add(tid)
                role = "root" if p.name in {"solver.events.jsonl", "opencode.events.jsonl"} else ("repair" if "repair" in p.name else "rescue")
                rec = {"task_id": tid, "relative_path": rel, "role": role, "sha256": sm["sha256"], "bytes": sm["bytes"], "lines": sm["lines"], "step_starts": sm["step_starts"], "step_finishes": sm["step_finishes"], "alias_of": None}
                if sm["sha256"] in unique:
                    rec["alias_of"] = unique[sm["sha256"]]["relative_path"]
                else:
                    unique[sm["sha256"]] = {"task_id": tid, "relative_path": rel, "summary": sm}
                occurrences.append(rec)
    # Preserve all event occurrence hashes and one parse per unique content hash.
    for item in unique.values():
        source_files[f"{item['task_id']}/{item['relative_path']}"] = {"bytes": item["summary"]["bytes"], "sha256": item["summary"]["sha256"]}
    rows = []
    for d in sorted(x for x in HTTP.iterdir() if x.is_dir()):
        rows.append(http_row(d))
    rows.sort(key=lambda x: (x["sequence"] is None, x["sequence"] or 0))
    by_task = collections.defaultdict(list)
    unmatched = []
    for row in rows:
        matches = sorted(set().union(*(task_sessions.get(row["session_id"], set()),))) if row["session_id"] in task_sessions else []
        if len(matches) == 1: by_task[matches[0]].append(row); row["task_id"] = matches[0]
        else: unmatched.append(row["sequence"])
    task_records = []
    agg = collections.Counter()
    for tid in task_ids:
        d = SCRATCH / f"scratch_{tid}"
        files = [x for x in occurrences if x["task_id"] == tid]
        evs = [unique[x["sha256"]]["summary"] for x in files if x["sha256"] in unique and x["alias_of"] is None]
        # A file with an alias hash still contributes the unique summary once for this task if no primary occurrence is here.
        seen = set(); evs2=[]
        for x in files:
            if x["sha256"] not in seen:
                seen.add(x["sha256"]); evs2.append(unique[x["sha256"]]["summary"])
        evs = evs2
        event_counts = collections.Counter(); tools=collections.Counter(); finish=collections.Counter(); tests=[]; errors=0; writes=[]; toks=collections.Counter(); maxrep=0; starts=finishes=0
        for e in evs:
            event_counts.update(e["event_counts"]); tools.update(e["tool_counts"]); finish.update(e["finish_reason_counts"]); tests.extend(e["tests_py"]); errors += e["tool_errors"]; writes.extend(e["writes_or_edits"]); toks.update(e["tokens"]); starts += e["step_starts"]; finishes += e["step_finishes"]; maxrep=max(maxrep,e["max_exact_tool_signature_repeats"])
            for k in ("bytes", "lines", "step_starts", "step_finishes", "tool_errors", "writes_or_edits"):
                pass
        hrows = by_task.get(tid, [])
        for x in hrows:
            for k in ("total_tokens", "prompt_tokens", "completion_tokens"):
                if k in x.get("usage", {}): agg[k] += int(x["usage"][k] or 0)
        agg.update({"events": sum(e["lines"] for e in evs), "step_starts": starts, "step_finishes": finishes, "tool_calls": sum(tools.values()), "tool_errors": errors, "writes_or_edits": len(writes), "tests_py_calls": len(tests), "completion_tokens": toks["output"], "input_tokens": toks["input"], "event_bytes": sum(e["bytes"] for e in evs)})
        task_records.append({
            "task_id": tid, "scratch_present": d.is_dir(), "scratch_file_count": sum(1 for p in d.rglob("*") if p.is_file()) if d.is_dir() else 0,
            "completion_markers": {"solver_done": (d / "solver_done.json").is_file(), "training_verified": (d / "training_verified.json").is_file()},
            "http": {"rows": len(hrows), "sequences": compact_ranges([x["sequence"] for x in hrows if x["sequence"] is not None]), "complete": sum(bool(x["complete"]) for x in hrows), "partial_or_missing": sum(not bool(x["complete"]) for x in hrows), "missing_result": sum(not x["result_present"] for x in hrows), "partial_sequences": [x["sequence"] for x in hrows if not x["complete"] and x["result_present"]], "missing_result_sequences": [x["sequence"] for x in hrows if not x["result_present"]]},
            "sessions": sorted(task_sessions.get(next(iter(task_sessions)) if False else "", set())),
            "event_files": files, "event_summaries": [{"path": e["path"], "sha256": e["sha256"], "bytes": e["bytes"], "event_counts": e["event_counts"], "step_starts": e["step_starts"], "step_finishes": e["step_finishes"], "tool_counts": e["tool_counts"], "finish_reason_counts": e["finish_reason_counts"], "tool_errors": e["tool_errors"], "writes_or_edits": e["writes_or_edits"], "tests_py": e["tests_py"], "tokens": e["tokens"], "unclosed_step_starts": e["unclosed_step_starts"], "max_exact_tool_signature_repeats": e["max_exact_tool_signature_repeats"], "dominant_repeats": e["dominant_repeats"]} for e in evs],
            "event_aggregate": {"events": sum(e["lines"] for e in evs), "step_starts": starts, "step_finishes": finishes, "tool_counts": dict(tools), "finish_reason_counts": dict(finish), "tool_errors": errors, "writes_or_edits": writes, "tests_py": tests, "tokens": dict(toks), "max_exact_tool_signature_repeats": maxrep, "dominant_repeats": [r for e in evs for r in e["dominant_repeats"] if r["count"] > 1]},
            "final_solver": ({"bytes": (d / "solver.py").stat().st_size, "sha256": sha(d / "solver.py")} if (d / "solver.py").is_file() else None),
        })
    # Fix sessions per task from event summaries.
    for tr in task_records:
        tr["sessions"] = sorted({sid for f in tr["event_summaries"] for sid in next((e["summary"]["sessions"] for e in unique.values() if e["summary"]["path"] == f["path"]), [])})
    log_counts = collections.Counter()
    for tid in task_ids:
        lp = SCRATCH / f"scratch_{tid}/.local/share/opencode/log/opencode.log"
        if lp.is_file():
            txt = lp.read_text(errors="replace")
            log_counts.update({"models_dev_fetch_failures": txt.count("Failed to fetch models.dev"), "dependency_install_failures": txt.count("background dependency install failed"), "econnrefused": txt.count("ECONNREFUSED")})
    policy_error_count = 0
    for v in unique.values():
        for line in Path(v["summary"]["path"]).read_text(errors="replace").splitlines():
            if "external_directory" in line or "policy" in line.lower() and "blocked" in line.lower():
                policy_error_count += 1
    all_unique = [v["summary"] for v in unique.values()]
    total_unique = collections.Counter()
    for e in all_unique:
        total_unique.update({"bytes": e["bytes"], "events": e["lines"], "starts": e["step_starts"], "finishes": e["step_finishes"], "tool_calls": sum(e["tool_counts"].values()), "tool_errors": e["tool_errors"], "writes_or_edits": len(e["writes_or_edits"]), "tests_py_calls": len(e["tests_py"]), "input_tokens": e["tokens"]["input"], "completion_tokens": e["tokens"]["output"], "total_tokens": e["tokens"]["total"]})
    capture_files = sum(1 for p in HTTP.rglob("*") if p.is_file())
    capture_bytes = sum(p.stat().st_size for p in HTTP.rglob("*") if p.is_file())
    complete = [r for r in rows if r["complete"]]
    partial = [r for r in rows if not r["complete"] and (r["response_bytes"] is not None)]
    missing = [r for r in rows if not r["result_present"]]
    filtered = [r for r in rows if r["prompt_filter"] and r["prompt_filter"].get("requested")]
    receipt = {
        "schema": "opencode-trace-audit-coverage-v2", "run_id": RUN, "generated_date": dt.date.today().isoformat(),
        "assigned_task_ids": task_ids, "scope_limits": {"query_labels_read": False, "score_files_read": False, "test_inputs_used": False, "remote_mutation": False},
        "provenance": {"plan": str(PLAN), "archive": str(ARCH), "remote_scratch": f"ubuntu@192.222.56.189:/lambda/nfs/east-3/arc2026-drm/runs/{RUN}/text/pilot/scratch", "local_scratch": str(SCRATCH)},
        "sources": source_files, "capture_inventory": {"request_count": len(rows), "archive_file_count": capture_files, "archive_bytes": capture_bytes, "manifest_sha256": source_files[str(ARCH / "HTTP_CAPTURE_SHA256_MANIFEST.json")]["sha256"], "integrity": integrity, "complete_rows": len(complete), "partial_rows_with_prefix": len(partial), "missing_result_rows": len(missing), "partial_sequences": [r["sequence"] for r in partial], "missing_result_sequences": [r["sequence"] for r in missing], "unmatched_session_sequences": unmatched},
        "prompt": {"filtered_requests": len(filtered), "original_system_sha256": sorted({r["prompt_filter"].get("original_system_sha256") for r in filtered if r["prompt_filter"].get("original_system_sha256")}, key=str), "forwarded_system_sha256": sorted({r["prompt_filter"].get("forwarded_system_sha256") for r in filtered if r["prompt_filter"].get("forwarded_system_sha256")}, key=str), "removed_characters": sorted({r["prompt_filter"].get("removed_characters") for r in filtered if r["prompt_filter"].get("removed_characters") is not None}, key=str), "original_system_chars": sorted({n for r in filtered for n in r["system_chars"]}), "model_facing_system_chars": sorted({n for r in filtered for n in r["forwarded_system_chars"]}), "model_facing_system_sha256": sorted({h for r in filtered for h in r["forwarded_system_sha256"]}), "request_body_sha256_first": rows[0]["request_sha256"] if rows else None, "request_rows": [{"sequence": r["sequence"], "task_id": r.get("task_id"), "request_sha256": r["request_sha256"], "forwarded_sha256": r["forwarded_sha256"], "complete": r["complete"], "result_present": r["result_present"], "request_bytes": r["request_bytes"], "response_bytes": r["response_bytes"], "response_sha256": r["response_sha256"], "duration_seconds": r["duration_seconds"], "system_chars": r["system_chars"], "system_sha256": r["system_sha256"], "forwarded_system_chars": r["forwarded_system_chars"], "forwarded_system_sha256": r["forwarded_system_sha256"], "usage": r["usage"], "finish_reasons": r["finish_reasons"], "response_tool_names": r["response_tool_names"]} for r in rows]},
        "scratch_inventory": {"per_task": [{"task_id": t["task_id"], "present": t["scratch_present"], "file_count": t["scratch_file_count"]} for t in task_records], "event_occurrences": occurrences, "unique_event_content_count": len(unique), "unique_event_content": [{"task_id": v["task_id"], "path": v["relative_path"], "summary": v["summary"]} for v in unique.values()]},
        "records": task_records,
        "aggregate_unique_events": dict(total_unique),
        "runtime_overhead": {**dict(log_counts), "policy_error_event_lines": policy_error_count},
        "run_status": jload(ROOT / "eval_out" / RUN / "BUDGET_RESULT.json", {}),
        "audit_interpretation": {"note": "HTTP request/response and event metadata are preserved as hashes and bounded excerpts; partial/missing tails are lower bounds. No query labels, predictions, or score fields were read."},
    }
    cov = OUT / "opencode_trace_audit_stripped_repeat_last15_20260914.coverage.json"
    cov.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    present = sum(t["scratch_present"] for t in task_records)
    task_lines = []
    for i, t in enumerate(task_records, 16):
        agg_t=t["event_aggregate"]; http_t=t["http"]
        tests=agg_t["tests_py"]
        verdict="; ".join(x["output_first_lines"][:180] for x in tests[:2]) if tests else "no captured python3 tests.py execution"
        stages=[]
        for e in t["event_summaries"]:
            stages.append(f"{e['path'].split('/')[-1].replace('.events.jsonl','')} {e['step_starts']}/{e['step_finishes']} steps, {sum(e['tool_counts'].values())} tools")
        task_lines.append(f"| {i} | `{t['task_id']}` | {'present' if t['scratch_present'] else 'missing'} | {http_t['rows']} | {http_t['complete']} complete, {http_t['partial_or_missing']} partial/missing | {'; '.join(stages) or '—'} | {len(tests)} verifier calls; {verdict.replace('|','/')} | {agg_t['tokens'].get('total',0):,} |")
    status=receipt["run_status"]
    report = f"""# Trace audit: stripped prompt repeat, last 15 trajectories

Run: `{RUN}`  
Generated: `{dt.date.today().isoformat()}`  
Model/runtime: `qwen38-nvfp4`

This audit covers positions 16–30 from the frozen `PLAN.json`. It reads the immutable HTTP archive sequentially and every available copied stage trace, deduplicating exact byte-identical event payloads. It does not read query gold labels, predictions, or score files. The machine-readable [coverage receipt](opencode_trace_audit_stripped_repeat_last15_20260914.coverage.json) preserves request ranges, hashes, stage summaries, and explicit gaps.

The run stopped at an infrastructure budget boundary: `status={status.get('status')}`, reason `{status.get('reason')}`, actual elapsed `{status.get('actual_elapsed_seconds')}` seconds, natural completion `{status.get('natural_completion')}`. This is trajectory evidence from a censored run, not a full-hour prompt or score conclusion.

## Scope and provenance

Frozen task order: `{', '.join(task_ids)}`.

Remote scratch source: `ubuntu@192.222.56.189:/lambda/nfs/east-3/arc2026-drm/runs/{RUN}/text/pilot/scratch`. The local read-only copy is `{SCRATCH}`. {present} of 15 assigned trees are present; absent trees have no copied trajectory and are recorded as missing. Exact event aliases are hashed once, with occurrence links retained.

## HTTP and prompt inventory

The immutable archive contains **{len(rows)} request directories** ({capture_files} files, {capture_bytes:,} bytes). Integrity reports {len(complete)} complete result-backed responses, {len(partial)} incomplete rows with an observed response prefix, and {len(missing)} missing `result.json` receipts (the missing-result rows may overlap the prefix count); its issue list is empty. Assigned task correlation covers {sum(len(by_task[t]) for t in task_ids)} rows; unmatched session rows are retained in the receipt.

The filtered model-facing requests carry original system SHA-256 values `{', '.join(receipt['prompt']['original_system_sha256'])}` and forwarded system SHA-256 values `{', '.join(receipt['prompt']['forwarded_system_sha256'])}`, with removal counts `{receipt['prompt']['removed_characters']}`. Forwarded system lengths are `{receipt['prompt']['model_facing_system_chars']}` characters; original lengths are `{receipt['prompt']['original_system_chars']}`. The receipt retains every request hash, duration, usage object, finish reason, response prefix hash, and prompt system length. Partial and missing rows are never counted as complete model turns.

## Findings

**1. The run is budget-censored.** The controller recorded a SIGTERM at the external startup-inclusive cutoff and no natural completion. Any late trace or host metadata remains partial and cannot establish a prompt effect.

**2. Progress is uneven and verifier feedback is often absent or failing.** Across the deduplicated event payloads there are {total_unique['events']:,} event records, {total_unique['tool_calls']:,} tool calls, {total_unique['tests_py_calls']} captured `python3 tests.py` commands, {total_unique['tool_errors']} tool errors, and {total_unique['writes_or_edits']} write/edit events. The direct verifier excerpts in the receipt are training-only failure/exception evidence; no query labels were read.

The `tests.py` counts describe only verifier commands invoked inside the agent trajectories. The evaluator can execute a final solver host-side after the agent stops; this audit intentionally did not read retained records or score fields, so missing agent-side calls or `solver_done.json` markers do not establish that host-side final training validation failed.

**3. Rescue and repair stages consume material budget.** Stage roles are retained per file, with exact aliases collapsed. Tasks with repeated tool signatures, no-write rescue, or unclosed stage tails are explicitly marked in each `event_aggregate`; these are actionable controller findings only where the trace shows no candidate change or repeated verifier output.

The strongest exact repeated tool signatures in this tail are `35ab12c3` (four identical tool input/output signatures in its no-write rescue) and `58f5dbd5` (three); `446ef5d2`, `da515329`, and `271d71e2` have shorter repeated signatures or repair tails. The repeat therefore reproduces the same family of stalled diagnosis seen in the prior short and legacy audits, but its captured slices are shorter than the prior short-tail examples (`446ef5d2` 142 identical calls, `31f7f899` 80, `58f5dbd5` 26, `7b0280bc` 16). This is a mechanism comparison, not a claim that the prompt caused the loop.

The legacy-repeat audit found the same infinite/zero rescue configuration driving `446ef5d2`, `89565ca0`, and `7b0280bc`, including 32, 39, and 9 repeated analysis signatures respectively. The present repeat shifts the clearest captured repeats to `35ab12c3` and `58f5dbd5`, while still showing 42 and 33 rescue steps. Across these audits, unchanged analysis plus absent verifier/write transitions is the stable mechanism; the exact task mix and capture cutoff determine which task dominates cost.

Discovery is useful but inconsistent: root traces commonly inspect `/workspace` and the supplied training harness before a write; some tasks enter repair or rescue without an agent-side verifier call. Late writes are retained with exact event order and final `solver.py` hash in the receipt. A missing agent-side verifier is reported as an evidence gap; host-side final validation remains outside this audit scope.

**4. Runtime metadata and path behavior are separate overhead.** Copied OpenCode logs contain {receipt['runtime_overhead'].get('models_dev_fetch_failures', 0)} `models.dev` fetch failures, {receipt['runtime_overhead'].get('dependency_install_failures', 0)} background dependency-install failures, and {receipt['runtime_overhead'].get('econnrefused', 0)} `ECONNREFUSED` mentions; event traces contain {receipt['runtime_overhead'].get('policy_error_event_lines', 0)} policy/path error lines. These counts are evidence of runner cost and policy friction, not ARC-task difficulty or hidden performance.

**5. Capture tails and scratch omissions remain audit gaps.** The archive has {len(partial)} incomplete rows with response prefixes and {len(missing)} missing result receipts; {len([x for x in task_records if not x['scratch_present']])} assigned trees are absent. The report does not infer unknown response tails or missing trajectories.

## Per-task matrix

| Order | Task | Scratch | HTTP rows | Complete/partial | Unique stages | Verifier evidence | Event token units |
|---:|---|---|---:|---|---|---|---:|
{chr(10).join(task_lines)}

## Falsifiable fixes

1. Bound rescue by elapsed time, steps, and repeated `(candidate_hash, verifier_output_hash)`; require a changed candidate or new verifier state before another iteration. Acceptance: replay the largest no-progress trace and observe a bounded terminal reason with the last candidate retained.
2. Canonicalize workspace paths to `/workspace` and prewarm/disable offline model/package metadata calls. Acceptance: matched replay has zero blocked absolute-path probes and zero `ECONNREFUSED` metadata retries.
3. Separate queue, generation, and external cutoff clocks. Acceptance: the next run records natural completion or a distinct budget receipt before any score comparison.
4. Make scratch persistence atomic and require the expected task-ID set in the terminal receipt. Acceptance: absent trees fail auditability rather than silently disappearing.
5. Preserve every response prefix and missing-result row as incomplete. Acceptance: all request directories reconcile by sequence without treating an incomplete tail as a finished turn.

## Limits

Token and duration sums are trace accounting across concurrent sessions; partial tails make them lower bounds. The receipt preserves hashes and bounded verifier excerpts rather than copying hidden labels or predictions.

Report: `{ROOT / 'docs/experiments/opencode_trace_audit_stripped_repeat_last15_20260914.md'}`  
Coverage: `{cov}`  
Capture integrity: `{ARCH / 'CAPTURE_INTEGRITY.json'}`  
Capture manifest: `{ARCH / 'HTTP_CAPTURE_SHA256_MANIFEST.json'}`
"""
    (OUT / "opencode_trace_audit_stripped_repeat_last15_20260914.md").write_text(report)
    print(json.dumps({"coverage": str(cov), "report": str(OUT / "opencode_trace_audit_stripped_repeat_last15_20260914.md"), "tasks": len(task_ids), "present": present, "http": len(rows), "complete": len(complete), "partial": len(partial), "missing": len(missing), "unique_events": len(unique)}, sort_keys=True))


if __name__ == "__main__":
    main()
