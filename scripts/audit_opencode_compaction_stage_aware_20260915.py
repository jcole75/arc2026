#!/usr/bin/env python3
"""Correct the compaction payload audit by joining request session IDs to stages.

The earlier text-only classifier lost the no-write-rescue marker after native
compaction. This audit uses x-session-id plus host records to distinguish
sessions known to enter the common nonthinking rescue from known no-rescue
sessions. Incomplete/censored sessions remain explicitly unknown.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path
import shlex
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
HOST = "ubuntu@192.222.56.189"
REMOTE = "/lambda/nfs/east-3/arc2026-drm/runs"
OUT = ROOT / "docs/experiments/opencode_c15_compaction_stage_aware_audit_20260915.json"

RUNS = {
    "default": "opencode_rlm27_ctx65k_n30_c15_default_compaction_seed20260910_20260914_v1",
    "matched": "opencode_rlm27_ctx65k_n30_c15_matched_compaction_seed20260910_20260914_v1",
}

REMOTE_CODE = r'''import collections,json,pathlib,sys
root=pathlib.Path(sys.argv[1]); out=collections.defaultdict(collections.Counter)
for meta_path in root.glob("*/request.json"):
 try:
  meta=json.loads(meta_path.read_text()); forwarded=meta_path.parent/"forwarded_request.body"
  body=json.loads((forwarded if forwarded.is_file() else meta_path.parent/"request.body").read_text())
 except Exception: continue
 headers={k.lower():v for k,v in meta.get("headers",[])}; session=headers.get("x-session-id")
 messages=body.get("messages") or []
 system="\n".join(str(m.get("content") or "") for m in messages if m.get("role")=="system")
 users=[str(m.get("content") or "") for m in messages if m.get("role")=="user"]
 role="compactor" if system.startswith("You are a context summarization agent") else ("root" if system.startswith("You are opencode") else "other")
 resumed=bool(role=="root" and users and users[0].strip()=="What did we do so far?")
 kwargs=json.dumps(body.get("chat_template_kwargs"),sort_keys=True,separators=(",",":"))
 out[session][role+"|"+("resumed" if resumed else "other")+"|"+kwargs]+=1
print(json.dumps({k:dict(v) for k,v in out.items()}))'''


def remote_sessions(run_id: str) -> dict:
    encoded = base64.b64encode(REMOTE_CODE.encode()).decode()
    loader = f"import base64;exec(base64.b64decode({encoded!r}))"
    path = f"{REMOTE}/{run_id}/text/http_capture"
    cmd = f"python3 -c {shlex.quote(loader)} {shlex.quote(path)}"
    raw = subprocess.check_output(["ssh", "-o", "BatchMode=yes", HOST, cmd], text=True, timeout=60)
    return json.loads(raw)


def recorded_sessions(run_id: str) -> dict[str, dict]:
    path = ROOT / "eval_out" / run_id / "text/pilot/records.json"
    rows = json.loads(path.read_text())["records"]
    tasks = {}
    for row in rows:
        tasks.setdefault(row["task_id"], row)
    result = {}
    for task_id, row in tasks.items():
        if not row.get("stages") or not row["stages"][0].get("session_id"):
            continue
        result[row["stages"][0]["session_id"]] = {
            "task_id": task_id,
            "no_write_rescue_ran": row.get("no_write_rescue_ran") is True,
            "stage_names": [stage.get("name") for stage in row["stages"]],
        }
    return result


def main() -> None:
    arms = {}
    for arm, run_id in RUNS.items():
        requests = remote_sessions(run_id); known = recorded_sessions(run_id)
        groups = {name: {} for name in ("known_rescue_session", "known_no_rescue_session", "unmapped_censored_or_auxiliary_session")}
        for session, counts in requests.items():
            meta = known.get(session)
            group = ("unmapped_censored_or_auxiliary_session" if meta is None else
                     "known_rescue_session" if meta["no_write_rescue_ran"] else "known_no_rescue_session")
            for key, value in counts.items():
                groups[group][key] = groups[group].get(key, 0) + value
        false_resumed = "root|resumed|{\"enable_thinking\":false}"
        arms[arm] = {
            "run_id": run_id,
            "captured_sessions": len(requests),
            "mapped_terminal_task_sessions": len(set(requests) & set(known)),
            "groups": groups,
            "known_no_rescue_resumed_root_false_count": groups["known_no_rescue_session"].get(false_resumed, 0),
            "known_rescue_resumed_root_false_count": groups["known_rescue_session"].get(false_resumed, 0),
            "unknown_resumed_root_false_count": groups["unmapped_censored_or_auxiliary_session"].get(false_resumed, 0),
        }
    result = {
        "schema": "opencode-c15-compaction-stage-aware-audit-v1",
        "created_unix": time.time(), "status": "corrected_label_free_session_join",
        "arms": arms,
        "finding": {
            "known_no_rescue_sessions_show_false_resumed_root": any(v["known_no_rescue_resumed_root_false_count"] for v in arms.values()),
            "old_text_only_spillover_claim_supported": False,
            "reason": ("Both arms intentionally set build-agent thinking false during a same-session no-write rescue. "
                       "The original rescue text is removed by compaction, so message-content classification cannot "
                       "distinguish a rescued resumed root from policy spillover. No known no-rescue session emitted "
                       "a false resumed-root request in either arm."),
        },
        "supporting_native_fixture": {
            "implicit": "docs/experiments/opencode_compaction_root_policy_probe_implicit_20260915.json",
            "explicit": "docs/experiments/opencode_compaction_root_policy_probe_explicit_20260915.json",
            "result": "OpenCode 1.18.21 restored both implicit and explicit root policies after a real synthetic overflow compaction cycle.",
        },
        "limits": ("Session membership identifies whether a terminal task ever entered rescue, not exact request-stage timing. "
                   "Unmapped sessions include censored tasks and cannot be stage-classified from copied terminal records. "
                   "This audit invalidates the earlier leakage inference; it does not attribute the one-seed score difference."),
        "query_labels_read": False,
    }
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status":result["status"], "finding":result["finding"],
                      "counts":{a:{k:v[k] for k in ("known_no_rescue_resumed_root_false_count","known_rescue_resumed_root_false_count","unknown_resumed_root_false_count")} for a,v in arms.items()}}, indent=2))


if __name__ == "__main__":
    main()
