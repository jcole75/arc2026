#!/usr/bin/env python3
"""C14's task-scoped Vast guard, reusing the tested C10b creation/SSH fix.

At most two recorded creation attempts, one instance at a time, local Vast
credential only. A $0.60 reserve and $1.35 floor leave settlement margin. The
nominal runtime allowance is deliberately below the $26 authorization.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import task_c10_vast_20261012 as api
import task_c10b_vast_20261012 as old

PREFIX = "task-c14-20261013-l4x4"
BUDGET = 26.0
FLOOR = 1.35
RESERVE = 0.60
DELIVERY_CUTOFF = datetime(2026, 10, 14, 7, 20, tzinfo=ZoneInfo("America/Chicago")).timestamp()


def configure():
    old.PREFIX = PREFIX
    old.CREDIT_CAP = BUDGET
    old.TRANSFER_RESERVE = RESERVE
    api.CREDIT_FLOOR = FLOOR
    api.MAX_HOURS = min(22.0, max(0, (DELIVERY_CUTOFF - time.time()) / 3600))
    old.choose = choose


def choose(offers):
    suitable = [r for r in offers if api.eligible(r)]
    if len(suitable) != 1:
        raise RuntimeError("authorized offer 53820327 is unavailable within the $1.15/h/disk gates")
    return suitable[0]


def watch(token, root):
    root.mkdir(parents=True, exist_ok=True)
    errors = 0
    while not (root / "finished.json").exists():
        api.save(root / "heartbeat.json", {"unix": time.time(), "at_utc": api.stamp()})
        try:
            paths = old.attempts(root)
            if paths:
                credit = float(api.api(token, "/v0/users/current/")["credit"])
                session = json.loads((root / "session.json").read_text())
                conservative = old.initial_remaining(root)
                debit = session["initial_account_credit"] - credit
                for path in paths:
                    directory = path.parent
                    if (directory / "destroyed.json").exists():
                        continue
                    receipt = json.loads(path.read_text())
                    reason = old.gate_reason(receipt, min(credit, conservative), time.time(),
                                             (directory / "ssh_verified.json").exists())
                    if debit >= BUDGET - 0.45:
                        reason = "observed_debit_limit_with_settlement_margin"
                    if not (directory / "rental.json").exists() and time.time() - receipt["created_unix"] > 120:
                        reason = "ambiguous_creation_without_receipt"
                    status = {"at_utc": api.stamp(), "account_credit": credit,
                              "conservative_credit": conservative, "observed_debit": debit,
                              "remaining_seconds": receipt["destroy_by_unix"] - time.time(), "reason": reason}
                    api.save(directory / "budget_status.json", status)
                    with (root / "credit_samples.jsonl").open("a") as stream:
                        stream.write(json.dumps(status, sort_keys=True) + "\n")
                    if reason:
                        old.destroy_attempt(token, directory, reason)
            errors = 0
        except Exception as exc:
            errors += 1
            api.log(root, {"event": "watch_error", "type": type(exc).__name__, "consecutive": errors})
            if errors >= 3:
                for path in old.attempts(root):
                    try:
                        old.destroy_attempt(token, path.parent, "fail_closed_budget_api_errors")
                    except Exception as error:
                        api.log(root, {"event": "destroy_retry", "type": type(error).__name__})
        time.sleep(15)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("rent", "watch", "verify-ssh", "status", "destroy", "close"))
    p.add_argument("--state-dir", type=Path, required=True)
    p.add_argument("--attempt", type=int, choices=(1, 2))
    p.add_argument("--env-file", type=Path, default=Path("/home/jcole75/arc2026/.env"))
    args = p.parse_args()
    configure()
    token = api.key(args.env_file)
    root = args.state_dir
    if args.action == "watch":
        watch(token, root)
        return
    if args.action == "rent":
        if DELIVERY_CUTOFF - time.time() < 12 * 3600:
            raise RuntimeError("insufficient time for full Run A before the delivery cutoff; stop")
        result = old.rent(token, root)
    elif args.action == "verify-ssh":
        if args.attempt is None:
            p.error("verify-ssh requires --attempt")
        result = old.verify_ssh(token, root / f"attempt{args.attempt}")
    elif args.action in ("destroy", "close"):
        result = [old.destroy_attempt(token, path.parent, "explicit_c14_cleanup") for path in old.attempts(root)
                  if args.attempt is None or path.parent.name == f"attempt{args.attempt}"]
        if args.action == "close":
            if any(r.get("label", "").startswith(PREFIX) for r in api.list_instances(token)):
                raise RuntimeError("cannot close with a live C14 contract")
            api.save(root / "finished.json", {"at_utc": api.stamp(), "destruction": result})
    else:
        result = {"at_utc": api.stamp(), "credit": api.api(token, "/v0/users/current/")["credit"],
                  "instances": [{k: r.get(k) for k in ("id", "label", "actual_status", "status_msg",
                                "ssh_host", "ssh_port", "public_ipaddr", "ports", "dph_total", "onstart")}
                                for r in api.list_instances(token)]}
        api.save(root / "provider_status.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
