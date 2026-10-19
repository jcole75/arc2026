#!/usr/bin/env python3
"""Mirror authoritative remote status for the smoke-gated RL campaign."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HOST = "ubuntu@192.222.56.189"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", HOST]
DEFAULT_RUN_ID = "arc2_rlvr_harness_dense_r15_20260919"


def command(*argv: str, timeout=30) -> subprocess.CompletedProcess:
    return subprocess.run(
        [*SSH, shlex.join(argv)], text=True, capture_output=True, timeout=timeout,
    )


def read_remote(path: str):
    result = command("cat", path)
    if result.returncode:
        return None
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError:
        return {"unparseable": True, "text": result.stdout[-2000:]}


def read_remote_jsonl(path: str):
    result = command("cat", path)
    if result.returncode:
        return []
    rows = []
    for line in result.stdout.splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def summarize_group(path: str):
    code = r'''import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
if not p.is_file():
    raise SystemExit(3)
d = json.loads(p.read_text())
episodes = d.get("episodes") or []
value = {
    "task_id": (d.get("identity") or {}).get("task_id"),
    "valid": d.get("valid"),
    "valid_siblings": d.get("valid_siblings"),
    "rewards": [x.get("reward") for x in episodes if x.get("valid")],
    "generated_tokens": [x.get("generated_tokens") for x in episodes if x.get("valid")],
    "query_exact_fraction": [x.get("query_exact_fraction") for x in episodes if x.get("valid")],
    "training_perfect": [bool((x.get("training_metrics") or {}).get("training_perfect")) for x in episodes if x.get("valid")],
}
print(json.dumps(value))'''
    result = command("python3", "-c", code, path)
    if result.returncode:
        return None
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError:
        return None


def standalone_update_events(campaign_path: str):
    """Recover verified smoke updates which predate campaign event logging."""
    code = '''import json,pathlib,sys
events=[]; elapsed=0
for path in sorted(pathlib.Path(sys.argv[1]).glob("update_*/RESULT.json")):
 result=json.loads(path.read_text())
 if result.get("status")!="PASS":continue
 elapsed+=float(result.get("elapsed_seconds") or 0)
 events.append(dict(phase="update_verified",completed_updates=result["optimizer_updates"],
  elapsed_seconds=elapsed,elapsed_basis="update_duration_only",result=result,
  source_group=result.get("source_group"),result_path=str(path)))
print(json.dumps(events))'''
    result = command("python3", "-c", code, campaign_path)
    if result.returncode:
        return []
    return json.loads(result.stdout)


def sibling_counts(group_summary):
    # Missing historical group evidence is unknown, not zero correct siblings.
    training = group_summary.get("training_perfect")
    query = group_summary.get("query_exact_fraction")
    return {
        "training_perfect_siblings": sum(value is True for value in training) if training else None,
        "query_exact_siblings": sum(float(value or 0) >= 1.0 for value in query) if query else None,
    }


def write(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    parser.add_argument("--unit")
    parser.add_argument("--once", action="store_true")
    parser.add_argument(
        "--work-subdir",
        default="work",
        help="Run-root-relative directory containing orchestrator/smoke/campaign state",
    )
    parser.add_argument(
        "--history-campaign",
        action="append",
        default=[],
        help="Earlier immutable campaign directory to prepend to training history",
    )
    args = parser.parse_args()
    unit = args.unit or args.run_id.replace("arc2_", "arc-").replace("_", "-") + ".service"
    work_subdir = args.work_subdir.strip("/")
    remote = f"/lambda/nfs/east-3/arc2026-drm/runs/{args.run_id}/{work_subdir}"
    local = ROOT / "eval_out" / args.run_id
    history_group_cache = {}
    while True:
        state_result = command(
            "systemctl", "--user", "show", unit,
            "-p", "ActiveState", "-p", "SubState", "-p", "ExecMainStatus",
            "--output=json",
        )
        state = state_result.stdout.strip()
        orchestrator = read_remote(remote + "/ORCHESTRATOR_STATUS.json")
        smoke = read_remote(remote + "/smoke/STATUS.json")
        campaign = read_remote(remote + "/campaign/STATUS.json")
        active_name, active = ("campaign", campaign) if campaign else ("smoke", smoke)
        campaign_events = read_remote_jsonl(remote + "/campaign/EVENTS.jsonl") if campaign else []
        training_history = []
        history_campaigns = [*args.history_campaign, remote + "/campaign"]
        elapsed_offset = 0.0
        all_campaign_events = []
        groups_seen_total = 0
        for campaign_path in history_campaigns:
            events = read_remote_jsonl(campaign_path + "/EVENTS.jsonl") or standalone_update_events(campaign_path)
            all_campaign_events.extend(events)
            groups_seen_total += 1 + max(
                (int(event["group"]) for event in events if event.get("group") is not None),
                default=-1,
            )
            for event in events:
                if event.get("phase") != "update_verified":
                    continue
                group_index = event.get("group")
                cache_key = (campaign_path, group_index)
                group_summary = history_group_cache.get(cache_key)
                if group_summary is None:
                    group_path = event.get("source_group") or (
                        f"{campaign_path}/group_{int(group_index):03d}/GROUP.json"
                        if group_index is not None else None
                    )
                    group_summary = (summarize_group(group_path) or {}) if group_path else {}
                    history_group_cache[cache_key] = group_summary
                result = event.get("result") or {}
                backend = result.get("backend_audit") or {}
                selection = backend.get("gradient_selection") or {}
                query_values = group_summary.get("query_exact_fraction") or []
                training_values = group_summary.get("training_perfect") or []
                training_history.append({
                    "update": int(event.get("completed_updates") or result.get("optimizer_updates") or 0),
                    "group": group_index,
                    "elapsed_seconds": elapsed_offset + float(event.get("elapsed_seconds") or 0),
                    "elapsed_basis": event.get("elapsed_basis", "campaign_elapsed"),
                    "update_seconds": result.get("elapsed_seconds"),
                    "task_id": group_summary.get("task_id"),
                    "valid_siblings": group_summary.get("valid_siblings"),
                    **sibling_counts(group_summary),
                    "rewards": result.get("rewards") or event.get("rewards") or [],
                    "gradient_norm": result.get("gradient_norm"),
                    "rollout_tokens": backend.get("tokens"),
                    "selected_tokens": selection.get("selected_tokens"),
                    "selected_fraction": selection.get("selected_fraction"),
                    "full_gradient_coverage": result.get("full_gradient_coverage"),
                    "training_runtime": result.get("training_runtime"),
                    "total_requests": selection.get("total_requests"),
                    "selected_requests": selection.get("selected_requests"),
                    "adapter_sha256": result.get("adapter_sha256"),
                    "history_campaign": campaign_path,
                })
            elapsed_offset += max(
                (float(event.get("elapsed_seconds") or 0) for event in events),
                default=0.0,
            )
        training_history = list({row["update"]: row for row in training_history}.values())
        training_history.sort(key=lambda row: row["update"])
        campaign_group_stats = {
            "linked_campaigns": len(history_campaigns),
            "groups_seen": groups_seen_total,
            "invalid_groups": sum(
                event.get("phase") == "group_invalid" for event in all_campaign_events
            ),
            "low_contrast_skips": sum(
                event.get("phase") == "skip_low_dense_reward_contrast"
                for event in all_campaign_events
            ),
        }
        group_summary = None
        update_result = None
        backend_audit = None
        if active and active.get("group") is not None:
            group_index = int(active["group"])
            group_summary = summarize_group(
                f"{remote}/{active_name}/group_{group_index:03d}/GROUP.json"
            )
            update_index = int(active.get("completed_updates") or 0)
            if active.get("phase") == "updating":
                update_index += 1
            if update_index > 0:
                update_result = read_remote(
                    f"{remote}/{active_name}/update_{update_index:03d}/RESULT.json"
                )
                backend_audit = read_remote(
                    f"{remote}/{active_name}/update_{update_index:03d}/BACKEND_AUDIT.json"
                )
        elif orchestrator and orchestrator.get("source_group"):
            group_summary = summarize_group(str(orchestrator["source_group"]))
            update_result = read_remote(remote + "/smoke/update_001/RESULT.json")
            backend_audit = read_remote(remote + "/smoke/update_001/BACKEND_AUDIT.json")
        snapshot = {
            "observed_unix": time.time(),
            "remote_unit_observation_returncode": state_result.returncode,
            "remote_unit": state,
            "run_id": args.run_id,
            "unit": unit,
            "orchestrator": orchestrator,
            "smoke": smoke,
            "smoke_started": read_remote(remote + "/smoke/STARTED.json"),
            "campaign": campaign,
            "campaign_started": read_remote(remote + "/campaign/STARTED.json"),
            "active_group_summary": group_summary,
            "active_update_result": update_result,
            "active_backend_audit": backend_audit,
            "training_diagnostics": read_remote(remote + "/campaign/TRAINING_DIAGNOSTICS.json"),
            "training_plan": read_remote(remote + "/campaign/PLAN.json"),
            "active_update_progress": read_remote(
                f"{remote}/{active_name}/update_{update_index:03d}/PROGRESS.json"
            ) if active and active.get("group") is not None and update_index > 0 else None,
            "training_history": training_history,
            "campaign_group_stats": campaign_group_stats,
        }
        write(local / "LIVE_STATUS.json", snapshot)
        terminal = any(
            token in state for token in ("ActiveState=inactive", "ActiveState=failed")
        )
        if terminal:
            write(local / "TERMINAL_OBSERVATION.json", snapshot)
        if terminal or args.once:
            return 0
        time.sleep(15)


if __name__ == "__main__":
    raise SystemExit(main())
