#!/usr/bin/env python3
"""C19 task-scoped Vast guard; local credentials, two attempts, $12 maximum.

Reuses C10b's intent-before-PUT, SSH ownership repair, and absence verification.
The independent watcher fails closed, freezes the first deadline, and reserves
transfer/settlement costs. Later credit additions cannot extend this task.
"""
import argparse
import json
from pathlib import Path
import time

import task_c10_vast_20261012 as api
import task_c10b_vast_20261012 as old
import task_c14_vast_20261013 as previous

PREFIX = "task-c19-20261014-l4x4"
BUDGET = 12.0
FLOOR = 1.35
RESERVE = 1.00  # two anonymous checkpoint downloads plus small receipt upload
DISK_GB = 300
MAX_HOURS = 9.90  # six-minute teardown margin inside the 10 h authorization


def choose(offers):
    suitable = [r for r in offers if api.eligible(r)
                and float(r.get("cpu_ram", 0)) >= 190000
                and float(r.get("cuda_max_good", 0)) >= 12.9]
    if len(suitable) != 1:
        raise RuntimeError("offer 53820327 is unavailable within the C19 gates; stop")
    return suitable[0]


def configure():
    api.DISK_GB = DISK_GB
    api.MAX_HOURS = MAX_HOURS
    api.CREDIT_FLOOR = FLOOR
    old.PREFIX = PREFIX
    old.CREDIT_CAP = BUDGET
    old.TRANSFER_RESERVE = RESERVE
    old.choose = choose
    previous.BUDGET = BUDGET
    previous.PREFIX = PREFIX
    # Watcher uses old.gate_reason and initial_remaining, as in C14.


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
        previous.watch(token, root)
        return
    if args.action == "rent":
        result = old.rent(token, root)
    elif args.action == "verify-ssh":
        if args.attempt is None:
            p.error("verify-ssh requires --attempt")
        result = old.verify_ssh(token, root / f"attempt{args.attempt}")
    elif args.action in ("destroy", "close"):
        result = [old.destroy_attempt(token, path.parent, "explicit_c19_cleanup") for path in old.attempts(root)
                  if args.attempt is None or path.parent.name == f"attempt{args.attempt}"]
        if args.action == "close":
            if any(r.get("label", "").startswith(PREFIX) for r in api.list_instances(token)):
                raise RuntimeError("cannot close with a live C19 contract")
            api.save(root / "finished.json", {"at_utc": api.stamp(), "destruction": result})
    else:
        result = {"at_utc": api.stamp(), "credit": api.api(token, "/v0/users/current/")["credit"],
                  "instances": [{k: r.get(k) for k in ("id", "label", "actual_status", "status_msg",
                                "ssh_host", "ssh_port", "public_ipaddr", "ports", "dph_total")}
                                for r in api.list_instances(token)]}
        api.save(root / "provider_status.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
