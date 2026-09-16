#!/usr/bin/env python3
"""Audit the effective default/matched compaction traffic at the model boundary.

The preparation contract changes only the hidden compaction-agent options.  A
native OpenCode continuation can nevertheless carry those options into later
root-agent requests.  This read-only audit classifies forwarded requests from
the two frozen arms and records that broader effective treatment explicitly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess


ROOT = Path(__file__).resolve().parents[1]
HOST = "ubuntu@192.222.56.189"
REMOTE_RUNS = Path("/lambda/nfs/east-3/arc2026-drm/runs")
RUNS = {
    "default": "opencode_rlm27_ctx65k_n30_c15_default_compaction_seed20260910_20260914_v1",
    "matched": "opencode_rlm27_ctx65k_n30_c15_matched_compaction_seed20260910_20260914_v1",
}
OUTPUT = ROOT / "docs/experiments/opencode_c15_compaction_effective_payload_20260914.json"

REMOTE_EXTRACTOR = r'''import hashlib,json,pathlib,sys
root=pathlib.Path(sys.argv[1])
rows=[]
for original in sorted(root.glob("*/request.body")):
    forwarded=original.with_name("forwarded_request.body")
    path=forwarded if forwarded.is_file() else original
    try: body=json.loads(path.read_text())
    except (OSError,ValueError): continue
    messages=body.get("messages") or []
    systems=[str(m.get("content") or "") for m in messages if m.get("role")=="system"]
    users=[str(m.get("content") or "") for m in messages if m.get("role")=="user"]
    system="\n".join(systems)
    if system.startswith("You are a context summarization agent"):
        role="compactor"
    elif system.startswith("You are opencode"):
        role="root"
    else:
        role="other"
    resumed=role=="root" and bool(users) and users[0].strip()=="What did we do so far?"
    rescue=any("The initial exploration budget ended before solver.py was changed." in text for text in users)
    kwargs=body.get("chat_template_kwargs")
    rows.append({
        "request":path.parent.name,
        "request_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
        "role":role,
        "resumed_after_compaction":resumed,
        "no_write_rescue_present":rescue,
        "chat_template_kwargs":kwargs,
        "model":body.get("model"),
        "max_tokens":body.get("max_tokens"),
    })
print(json.dumps(rows,separators=(",",":")))
'''


def collect(run_id: str, host: str) -> list[dict]:
    capture = REMOTE_RUNS / run_id / "text/http_capture"
    command = shlex.join(["python3", "-c", REMOTE_EXTRACTOR, str(capture)])
    raw = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", host, command],
        text=True,
        timeout=45,
    )
    rows = json.loads(raw)
    if not rows:
        raise RuntimeError(f"no captured requests for {run_id}")
    return rows


def key(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def summarize(rows: list[dict]) -> dict:
    counts: dict[str, int] = {}
    for row in rows:
        label = "|".join(
            [
                row["role"],
                "resumed" if row["resumed_after_compaction"] else "not_resumed",
                "rescue" if row["no_write_rescue_present"] else "not_rescue",
                f"kwargs={key(row['chat_template_kwargs'])}",
            ]
        )
        counts[label] = counts.get(label, 0) + 1
    compactors = [row for row in rows if row["role"] == "compactor"]
    resumed = [row for row in rows if row["role"] == "root" and row["resumed_after_compaction"]]
    return {
        "captured_request_count": len(rows),
        "counts": dict(sorted(counts.items())),
        "compactor_count": len(compactors),
        "compactor_kwargs": sorted({key(row["chat_template_kwargs"]) for row in compactors}),
        "resumed_root_count": len(resumed),
        "resumed_root_kwargs_counts": {
            kwargs: sum(key(row["chat_template_kwargs"]) == kwargs for row in resumed)
            for kwargs in sorted({key(row["chat_template_kwargs"]) for row in resumed})
        },
        "models": sorted({str(row["model"]) for row in rows}),
        "max_tokens": sorted({row["max_tokens"] for row in rows if row["max_tokens"] is not None}),
        "request_set_sha256": hashlib.sha256(
            "\n".join(sorted(row["request_sha256"] for row in rows)).encode()
        ).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=HOST)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    raw = {name: collect(run_id, args.host) for name, run_id in RUNS.items()}
    arms = {name: summarize(rows) for name, rows in raw.items()}
    terminal = {
        name: (ROOT / "eval_out" / run_id / "TERMINAL").exists()
        and (ROOT / "eval_out" / run_id / "BUDGET_RESULT.json").exists()
        for name, run_id in RUNS.items()
    }
    sealed = all(terminal.values())

    default_compactor = arms["default"]["compactor_kwargs"]
    matched_compactor = arms["matched"]["compactor_kwargs"]
    default_resumed = arms["default"]["resumed_root_kwargs_counts"]
    matched_resumed = arms["matched"]["resumed_root_kwargs_counts"]
    false_key = key({"enable_thinking": False})
    finding = {
        "default_compactor_has_no_override": default_compactor == ["null"],
        "matched_compactor_has_only_nonthinking_override": matched_compactor == [false_key],
        "matched_override_also_reaches_resumed_root_requests": matched_resumed.get(false_key, 0) > 0,
        "resumed_root_override_count_default": default_resumed.get(false_key, 0),
        "resumed_root_override_count_matched": matched_resumed.get(false_key, 0),
    }
    finding["preparation_one_factor_does_not_equal_effective_compactor_only_treatment"] = (
        finding["matched_override_also_reaches_resumed_root_requests"]
        and finding["resumed_root_override_count_matched"] > finding["resumed_root_override_count_default"]
    )
    result = {
        "schema": "opencode-c15-compaction-effective-payload-v1",
        "status": "sealed_label_free_payload_audit" if sealed else "live_read_only_payload_audit",
        "runs": RUNS,
        "terminal_runs": terminal,
        "arms": arms,
        "finding": finding,
        "classification": {
            "compactor": "system prompt begins with the native context-summarization instruction",
            "root": "system prompt begins with the native OpenCode root instruction",
            "resumed_after_compaction": "first user message is exactly 'What did we do so far?'",
            "rescue": "a user message contains the frozen initial-exploration rescue instruction",
        },
        "decision_limit": (
            "Both arms are terminal, so these are final captured-request counts. This proves the "
            "effective matched arm changed post-compaction root decoding as well as compactor "
            "decoding. It does not isolate the score effect of either component."
            if sealed else
            "This proves the effective matched arm changes post-compaction root decoding as well as "
            "compactor decoding. It does not determine the score effect, and request counts can grow "
            "until both arms seal. Regenerate after terminal before final adjudication."
        ),
        "query_labels_read": False,
    }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
