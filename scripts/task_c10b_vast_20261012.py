#!/usr/bin/env python3
"""C10b: two creation attempts, one live contract, creation-time SSH repair.

Credentials stay local. Every PUT consumes an attempt before it is sent, even
when its outcome is ambiguous. The independent watcher enforces the SSH gate,
the existing-credit budget, and a task-wide deadline that cannot be extended.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import json
import math
from pathlib import Path
import subprocess
import time

import task_c10_vast_20261012 as c10

PREFIX = "task-c10b-20261012-l4x4"
MAX_ATTEMPTS = 2
CREDIT_CAP = 9.16
TRANSFER_RESERVE = 0.25
SSH_SECONDS = 600
IMAGES = (c10.IMAGE, "vastai/base-image:cuda-12.9-mini-py312-2026-09-07")
ONSTART = """#!/bin/bash
set -eu
chown root:root /root/.ssh /root/.ssh/authorized_keys
chmod 700 /root/.ssh
chmod 600 /root/.ssh/authorized_keys
stat -c 'C10B_SSH_FIXED %U:%G %a %n' /root/.ssh /root/.ssh/authorized_keys
"""
QUERY = {"gpu_name": {"eq": "L4"}, "num_gpus": {"eq": 4}, "type": "ondemand",
         "limit": 100, "order": [["dph_total", "asc"]]}


def attempts(root):
    return sorted(root.glob("attempt*/creation_intent.json"))


def choose(offers):
    suitable = [r for r in offers if c10.eligible(r)
                or (r.get("gpu_name") == "L4" and int(r.get("num_gpus", 0)) == 4
                    and r.get("rentable") is True and r.get("rented") is False
                    and float(r.get("disk_space", 0)) >= c10.DISK_GB
                    and float(r.get("cpu_ram", 0)) >= 100000
                    and float(r.get("cuda_max_good", 0)) >= 12.9
                    and c10.hourly(r) <= 1.15)]
    if not suitable:
        raise RuntimeError("no suitable 4xL4 offer within the frozen price/disk limits")
    return min(suitable, key=lambda r: (r["id"] != c10.OFFER_ID, c10.hourly(r)))


def creation_payload(number):
    if number not in (1, 2):
        raise RuntimeError("at most two creation attempts are authorized")
    return {"image": IMAGES[number - 1], "disk": c10.DISK_GB,
            "label": f"{PREFIX}-a{number}", "runtype": "ssh_direct", "onstart": ONSTART,
            "cancel_unavail": True}


def initial_remaining(root):
    session = json.loads((root / "session.json").read_text())
    spent = 0.0
    for path in attempts(root):
        r = json.loads(path.read_text())
        destroyed = path.parent / "destroyed.json"
        finish = json.loads(destroyed.read_text())["verified_unix"] if destroyed.exists() else time.time()
        spent += max(0, finish - r["created_unix"]) * r["hourly_with_disk"] / 3600
    return session["authorized_initial_credit"] - spent


def destroy_attempt(token, directory, reason):
    intent = json.loads((directory / "creation_intent.json").read_text())
    receipt_path = directory / "rental.json"
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else None
    rows = c10.list_instances(token)
    matches = [r for r in rows if r.get("label") == intent["label"]]
    if len(matches) > 1:
        raise RuntimeError("ambiguous contract label")
    matched_id = int(matches[0]["id"]) if matches else None
    if matches:
        row = matches[0]
        if receipt and int(row["id"]) != receipt["instance_id"]:
            raise RuntimeError("contract identity mismatch")
        result = c10.api(token, f"/v0/instances/{int(row['id'])}/", "DELETE")
        c10.log(directory, {"event": "destroy_requested", "id": row["id"],
                            "reason": reason, "success": bool(result.get("success"))})
        if not result.get("success"):
            raise RuntimeError("provider did not acknowledge DELETE")
        rows = c10.list_instances(token)
    if any(r.get("label") == intent["label"] or
           (receipt and int(r["id"]) == receipt["instance_id"]) for r in rows):
        raise RuntimeError("contract still present after DELETE; watcher must retry")
    if (directory / "destroyed.json").exists():
        return json.loads((directory / "destroyed.json").read_text())
    result = {"absent": True, "reason": reason, "verified_at_utc": c10.stamp(),
              "verified_unix": time.time(), "instance_id": receipt["instance_id"] if receipt else matched_id}
    c10.save(directory / "destroyed.json", result)
    return result


def rent(token, root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / "creation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        paths = attempts(root)
        if len(paths) >= MAX_ATTEMPTS or (root / "finished.json").exists():
            raise RuntimeError("creation authorization exhausted or task closed")
        heartbeat = json.loads((root / "heartbeat.json").read_text())
        if time.time() - heartbeat["unix"] > 40:
            raise RuntimeError("independent watcher is not live")
        for path in paths:
            if not (path.parent / "destroyed.json").exists():
                raise RuntimeError("prior attempt lacks independently verified destruction")
            if not (path.parent / "rental.json").exists():
                raise RuntimeError("prior PUT outcome is ambiguous; do not attempt another creation")
        if c10.list_instances(token):
            raise RuntimeError("a Vast contract already exists; do not rent")
        credit = float(c10.api(token, "/v0/users/current/")["credit"])
        if not math.isfinite(credit) or credit < 8.0:
            raise RuntimeError("budget preflight changed: less than $8 credit")
        offers = c10.api(token, "/v0/bundles/", "POST", QUERY).get("offers") or []
        number = len(paths) + 1
        directory = root / f"attempt{number}"
        c10.save(directory / "offer_search.json", {"at_utc": c10.stamp(), "query": QUERY, "offers": offers})
        offer = choose(offers)
        created = time.time()
        if not (root / "session.json").exists():
            c10.save(root / "session.json", {"initial_account_credit": credit,
                     "authorized_initial_credit": min(credit, CREDIT_CAP), "created_unix": created,
                     "absolute_destroy_by_unix": created + c10.MAX_HOURS * 3600})
        session = json.loads((root / "session.json").read_text())
        usable = min(credit, initial_remaining(root)) - c10.CREDIT_FLOOR - TRANSFER_RESERVE
        if usable <= 0:
            raise RuntimeError("no usable authorized credit")
        if "conservative_destroy_by_unix" not in session:
            session["conservative_destroy_by_unix"] = min(session["absolute_destroy_by_unix"],
                                                         created + usable / c10.hourly(offer) * 3600)
            c10.save(root / "session.json", session)
        payload = creation_payload(number)
        intent = {"attempt": number, "created_unix": created, "at_utc": c10.stamp(),
                  "account_credit_before": credit, "label": payload["label"], "offer": offer,
                  "hourly_with_disk": c10.hourly(offer), "create_payload": payload,
                  "ssh_by_unix": created + SSH_SECONDS,
                  "destroy_by_unix": min(session["conservative_destroy_by_unix"],
                                         created + usable / c10.hourly(offer) * 3600)}
        # Never retry a PUT whose result might have been lost.
        c10.save(directory / "creation_intent.json", intent)
        result = c10.api(token, f"/v0/asks/{offer['id']}/", "PUT", payload)
        c10.save(directory / "create_response.json", result)
        if not result.get("success") or not result.get("new_contract"):
            raise RuntimeError("creation not confirmed; watcher will reconcile")
        receipt = {**intent, "instance_id": int(result["new_contract"]), "offer_id": offer["id"]}
        c10.save(directory / "rental.json", receipt)
        return receipt


def gate_reason(receipt, credit, now, ssh_verified):
    if not math.isfinite(credit) or credit <= c10.CREDIT_FLOOR:
        return "credit_floor"
    if now >= receipt["destroy_by_unix"]:
        return "hard_deadline"
    if not ssh_verified and now >= receipt["ssh_by_unix"]:
        return "ssh_not_verified_within_10_minutes"
    return None


def watch(token, root):
    root.mkdir(parents=True, exist_ok=True)
    errors = 0
    while not (root / "finished.json").exists():
        c10.save(root / "heartbeat.json", {"unix": time.time(), "at_utc": c10.stamp()})
        try:
            paths = attempts(root)
            if paths:
                credit = float(c10.api(token, "/v0/users/current/")["credit"])
                conservative = initial_remaining(root)
                for path in paths:
                    directory = path.parent
                    if (directory / "destroyed.json").exists():
                        continue
                    receipt = json.loads(path.read_text())
                    now = time.time()
                    reason = gate_reason(receipt, min(credit, conservative), now,
                                         (directory / "ssh_verified.json").exists())
                    if not (directory / "rental.json").exists() and now - receipt["created_unix"] > 120:
                        reason = "ambiguous_creation_without_receipt"
                    c10.save(directory / "budget_status.json", {"at_utc": c10.stamp(),
                        "account_credit": credit, "conservative_credit": conservative, "reason": reason,
                        "remaining_seconds": receipt["destroy_by_unix"] - now})
                    if reason:
                        destroy_attempt(token, directory, reason)
            errors = 0
        except Exception as exc:
            errors += 1
            c10.log(root, {"event": "watch_error", "type": type(exc).__name__, "consecutive": errors})
            if errors >= 3:
                for path in attempts(root):
                    try:
                        destroy_attempt(token, path.parent, "fail_closed_budget_api_errors")
                    except Exception as error:
                        c10.log(root, {"event": "destroy_retry", "type": type(error).__name__})
        time.sleep(15)


def verify_ssh(token, directory):
    receipt = json.loads((directory / "rental.json").read_text())
    if (directory / "destroyed.json").exists() or time.time() >= receipt["ssh_by_unix"]:
        raise RuntimeError("SSH verification is outside the ten-minute gate")
    rows = [r for r in c10.list_instances(token) if int(r["id"]) == receipt["instance_id"]
            and r.get("label") == receipt["label"]]
    if len(rows) != 1:
        raise RuntimeError("contract identity not found")
    row = rows[0]
    c10.save(directory / "provider_instance.json", row)
    command = ["ssh", "-i", "/home/jcole75/.ssh/vast_ai_ed25519", "-p", str(row["ssh_port"]),
        "-o", "IdentityAgent=none", "-o", "IdentitiesOnly=yes", "-o", "ForwardAgent=no",
        "-o", "UserKnownHostsFile=/tmp/task_c10b_known_hosts", "-o", "StrictHostKeyChecking=accept-new",
        "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "root@" + row["ssh_host"],
        "stat -c '%U:%G %a %n' /root/.ssh /root/.ssh/authorized_keys; "
        "nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader; "
        "df -h /; python3 --version"]
    result = subprocess.run(command, capture_output=True, text=True, timeout=40)
    c10.save(directory / "ssh_last_attempt.json", {"at_utc": c10.stamp(), "argv": command,
              "returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr})
    if result.returncode != 0 or "root:root 700 /root/.ssh\n" not in result.stdout or \
            "root:root 600 /root/.ssh/authorized_keys\n" not in result.stdout:
        raise RuntimeError("SSH or startup permission check failed")
    if time.time() >= receipt["ssh_by_unix"]:
        raise RuntimeError("SSH succeeded after deadline; destroy")
    result = {"verified_at_utc": c10.stamp(), "instance_id": receipt["instance_id"],
              "seconds_from_creation": time.time() - receipt["created_unix"], "stdout": result.stdout}
    c10.save(directory / "ssh_verified.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("rent", "watch", "status", "destroy", "verify-ssh", "close"))
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--attempt", type=int, choices=(1, 2))
    parser.add_argument("--env-file", type=Path, default=Path("/home/jcole75/arc2026/.env"))
    args = parser.parse_args()
    token = c10.key(args.env_file)
    root = args.state_dir
    if args.action == "watch":
        watch(token, root)
        return
    if args.action == "rent":
        result = rent(token, root)
    elif args.action == "verify-ssh":
        if args.attempt is None:
            parser.error("verify-ssh requires --attempt")
        result = verify_ssh(token, root / f"attempt{args.attempt}")
    elif args.action in ("destroy", "close"):
        result = [destroy_attempt(token, p.parent, "explicit_task_cleanup") for p in attempts(root)
                  if args.attempt is None or p.parent.name == f"attempt{args.attempt}"]
        if args.action == "close":
            if any(r.get("label", "").startswith(PREFIX) for r in c10.list_instances(token)):
                raise RuntimeError("cannot close while a C10b contract exists")
            c10.save(root / "finished.json", {"at_utc": c10.stamp(), "destruction": result})
    else:
        result = {"at_utc": c10.stamp(), "credit": c10.api(token, "/v0/users/current/")["credit"],
                  "instances": [{k: r.get(k) for k in ("id", "label", "actual_status", "status_msg",
                       "ssh_host", "ssh_port", "public_ipaddr", "ports", "dph_total", "onstart")}
                       for r in c10.list_instances(token)]}
        c10.save(root / "provider_status.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
