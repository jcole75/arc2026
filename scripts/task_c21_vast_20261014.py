#!/usr/bin/env python3
"""C21b: chained existing credit only, $2.50 cap, $1 floor, <=2 h, two PUTs."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import time

import task_c10_vast_20261012 as api
import task_c10b_vast_20261012 as old

PREFIX = "task-c21-20261014-l4x4"
BUDGET = 2.50
FLOOR = 1.15  # Settlement margin before the authorized absolute $1 floor.
RESERVE = .25  # Anonymous model/image ingress plus delayed billing.
MAX_HOURS = 1.95
IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"
CHAIN_STATE = Path("/media/jcole75/8T/arc2026-runs/task_c19c_20261014/state")


def configure():
    api.DISK_GB = 150
    api.CREDIT_FLOOR = FLOOR
    api.MAX_HOURS = MAX_HOURS
    old.PREFIX = PREFIX
    old.CREDIT_CAP = BUDGET
    old.TRANSFER_RESERVE = RESERVE
    old.IMAGES = (IMAGE, IMAGE)


def allowance(credit, remaining):
    return min(credit - FLOOR, remaining) - RESERVE


def choose(offers):
    candidates = [r for r in offers if r.get("gpu_name") == "L4" and r.get("num_gpus") == 4
                  and r.get("rentable") is True and r.get("rented") is False
                  and float(r.get("cpu_ram", 0)) >= 100000
                  and float(r.get("disk_space", 0)) >= api.DISK_GB
                  and float(r.get("reliability2", 0)) >= .95
                  and float(r.get("inet_down", 0)) >= 500
                  and float(r.get("cuda_max_good", 0)) >= 13
                  and 0 < api.hourly(r) <= 1.15]
    if not candidates:
        raise RuntimeError("no 53820327-type 4xL4 offer within $1.15/h and reliability/download gates")
    return min(candidates, key=lambda r: (r["id"] != api.OFFER_ID, api.hourly(r)))


def destroy(token, root, reason):
    return [old.destroy_attempt(token, p.parent, reason) for p in old.attempts(root)]


def rent(token, root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / "creation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        paths = old.attempts(root)
        if len(paths) >= 2 or (root / "finished.json").exists():
            raise RuntimeError("creation authorization exhausted or task closed")
        if not (CHAIN_STATE / "finished.json").exists() or not (CHAIN_STATE / "attempt1/destroyed.json").exists():
            raise RuntimeError("C19c has not finished with verified destruction")
        chain_balance = float(json.loads((CHAIN_STATE / "closeout.json").read_text())["account_credit_after"])
        if time.time() - json.loads((root / "heartbeat.json").read_text())["unix"] > 40:
            raise RuntimeError("independent guard is not live")
        for p in paths:
            if not (p.parent / "destroyed.json").exists() or not (p.parent / "rental.json").exists():
                raise RuntimeError("prior attempt is live or its PUT outcome is ambiguous")
        if api.list_instances(token):
            raise RuntimeError("an account instance exists; do not rent")
        credit = float(api.api(token, "/v0/users/current/")["credit"])
        if not math.isfinite(credit):
            raise RuntimeError("nonfinite credit")
        offers = api.api(token, "/v0/bundles/", "POST", old.QUERY).get("offers") or []
        directory = root / f"attempt{len(paths)+1}"
        api.save(directory / "offer_search.json", dict(at_utc=api.stamp(), offers=offers, query=old.QUERY))
        offer = choose(offers)
        now = time.time()
        if not (root / "session.json").exists():
            api.save(root / "session.json", dict(initial_account_credit=credit,
                     authorized_initial_credit=min(credit-FLOOR, chain_balance-FLOOR, BUDGET),
                     chain_account_credit=chain_balance, created_unix=now,
                     absolute_destroy_by_unix=now+MAX_HOURS*3600))
        session = json.loads((root / "session.json").read_text())
        remaining = min(old.initial_remaining(root), BUDGET-max(0, session["initial_account_credit"]-credit))
        usable = allowance(credit, remaining)
        if usable / api.hourly(offer) * 60 < 45:
            raise RuntimeError("less than 45 guarded minutes remain; do not spend on setup")
        deadline = min(session["absolute_destroy_by_unix"], now+usable/api.hourly(offer)*3600)
        if "conservative_destroy_by_unix" not in session:
            session["conservative_destroy_by_unix"] = deadline
            api.save(root / "session.json", session)
        payload = old.creation_payload(len(paths)+1)
        intent = dict(attempt=len(paths)+1, created_unix=now, at_utc=api.stamp(),
                      account_credit_before=credit, label=payload["label"], offer=offer,
                      hourly_with_disk=api.hourly(offer), create_payload=payload,
                      ssh_by_unix=now+600, destroy_by_unix=min(deadline, session["conservative_destroy_by_unix"]))
        api.save(directory / "creation_intent.json", intent)
        response = api.api(token, f"/v0/asks/{offer['id']}/", "PUT", payload)
        api.save(directory / "create_response.json", response)
        if not response.get("success") or not response.get("new_contract"):
            raise RuntimeError("ambiguous creation; do not retry PUT")
        receipt = dict(**intent, instance_id=int(response["new_contract"]), offer_id=offer["id"])
        api.save(directory / "rental.json", receipt)
        return receipt


def watch(token, root):
    root.mkdir(parents=True, exist_ok=True)
    errors = 0
    while not (root / "finished.json").exists():
        api.save(root / "heartbeat.json", dict(unix=time.time(), at_utc=api.stamp()))
        try:
            active = [p for p in old.attempts(root) if not (p.parent / "destroyed.json").exists()]
            if active:
                credit = float(api.api(token, "/v0/users/current/")["credit"])
                session = json.loads((root / "session.json").read_text())
                debit = session["initial_account_credit"]-credit
                remaining = old.initial_remaining(root)
                for p in active:
                    r = json.loads(p.read_text())
                    reason = old.gate_reason(r, credit, time.time(), (p.parent / "ssh_verified.json").exists())
                    if remaining <= RESERVE:
                        reason = "conservative_spend_reserve"
                    if debit >= BUDGET-RESERVE:
                        reason = "task_debit_cap_with_margin"
                    if not (p.parent / "rental.json").exists() and time.time()-r["created_unix"] > 120:
                        reason = "ambiguous_creation"
                    status = dict(at_utc=api.stamp(), account_credit=credit, observed_debit=debit,
                                  conservative_remaining=remaining, remaining_seconds=r["destroy_by_unix"]-time.time(), reason=reason)
                    api.save(p.parent / "budget_status.json", status)
                    with (root / "credit_samples.jsonl").open("a") as out:
                        out.write(json.dumps(status)+"\n")
                    if reason:
                        destroy(token, root, reason)
            errors = 0
        except Exception as error:
            errors += 1
            api.log(root, dict(event="watch_error", type=type(error).__name__, consecutive=errors))
            if errors >= 3:
                try:
                    destroy(token, root, "fail_closed_budget_api_errors")
                except Exception as failure:
                    api.log(root, dict(event="destruction_retry", type=type(failure).__name__))
        time.sleep(15)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("rent", "watch", "status", "verify-ssh", "destroy", "close"))
    p.add_argument("--state-dir", type=Path, required=True)
    p.add_argument("--attempt", type=int, choices=(1, 2), default=1)
    args = p.parse_args()
    configure()
    token = api.key(Path("/home/jcole75/arc2026/.env"))
    root = args.state_dir
    if args.action == "watch":
        watch(token, root)
        return
    if args.action == "rent":
        result = rent(token, root)
    elif args.action == "verify-ssh":
        result = old.verify_ssh(token, root / f"attempt{args.attempt}")
    elif args.action in ("destroy", "close"):
        result = destroy(token, root, "explicit_c21_cleanup")
        if args.action == "close":
            if any(r.get("label", "").startswith(PREFIX) for r in api.list_instances(token)):
                raise RuntimeError("cannot close with a live C21 instance")
            api.save(root / "finished.json", dict(at_utc=api.stamp(), destruction=result))
    else:
        result = dict(at_utc=api.stamp(), credit=api.api(token, "/v0/users/current/")["credit"],
                      instances=[{k:r.get(k) for k in ("id", "label", "actual_status", "ssh_host", "ssh_port", "dph_total")}
                                 for r in api.list_instances(token)])
        api.save(root / "provider_status.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
