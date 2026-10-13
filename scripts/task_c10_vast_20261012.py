#!/usr/bin/env python3
"""Task C10's one-contract rental and independent credit/deadline watchdog.

Only the local Vast key is read. No credential is written into receipts or sent
to the rented host. The creation intent prevents retrying an ambiguous PUT.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
import urllib.request

API = "https://console.vast.ai/api"
LABEL = "task-c10-20261012-l4x4"
OFFER_ID = 53820327
IMAGE = "vllm/vllm-openai:v0.30.0"
IMAGE_DIGEST = "sha256:5f5e535216848d0c52159c8c13a0af04be5f6fe1a84e79914300610796f76d40"
DISK_GB = 150
MAX_HOURS = 7.4  # six-minute margin before the user's absolute 7.5-hour limit
CREDIT_FLOOR = 1.20  # margin before the user's $1 absolute floor
TRANSFER_RESERVE = 0.15


def key(path: Path) -> str:
    for line in path.read_text().splitlines():
        if line.strip().startswith("VAST_API_KEY="):
            value = line.strip().split("=", 1)[1].strip().strip("\"'")
            if value:
                return value
    raise RuntimeError("VAST_API_KEY is missing")


def api(token: str, endpoint: str, method="GET", body=None):
    request = urllib.request.Request(
        API + endpoint,
        data=None if body is None else json.dumps(body).encode(),
        method=method,
        headers={"Authorization": "Bearer " + token, "Accept": "application/json",
                 "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.load(response)


def save(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def log(directory: Path, event):
    with (directory / "guard_events.jsonl").open("a") as stream:
        stream.write(json.dumps({"at_utc": stamp(), **event}, sort_keys=True) + "\n")


def list_instances(token):
    return api(token, "/v1/instances/").get("instances") or []


def hourly(offer):
    # The search quote defaults to only 10 GB. Vast storage_cost is $/GB/month.
    return float(offer["dph_base"]) + DISK_GB * float(offer["storage_cost"]) / 720


def eligible(offer):
    return (offer.get("id") == OFFER_ID and offer.get("gpu_name") == "L4"
            and int(offer.get("num_gpus", 0)) == 4 and offer.get("rentable") is True
            and offer.get("rented") is False and float(offer.get("disk_space", 0)) >= DISK_GB
            and float(offer.get("cpu_ram", 0)) >= 100000 and hourly(offer) <= 1.15)


def deadline(created, credit, rate):
    if not all(math.isfinite(x) for x in (created, credit, rate)) or rate <= 0:
        raise ValueError("invalid budget inputs")
    hours = min(MAX_HOURS, (min(credit, 9.30) - CREDIT_FLOOR - TRANSFER_RESERVE) / rate)
    if hours <= 0:
        raise ValueError("insufficient usable credit")
    return created + hours * 3600


def stop_reason(receipt, credit, now):
    if not math.isfinite(credit) or credit < CREDIT_FLOOR:
        return "credit_floor"
    if now >= receipt["destroy_by_unix"]:
        return "hard_deadline"
    estimated = receipt["account_credit_before"] - (now - receipt["created_unix"]) * receipt["hourly_with_disk"] / 3600 - TRANSFER_RESERVE
    if estimated <= CREDIT_FLOOR:
        return "conservative_cost_floor"
    return None


def destroy(token, directory, reason):
    receipt_path = directory / "rental.json"
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else None
    matches = [r for r in list_instances(token) if r.get("label") == LABEL]
    if len(matches) > 1:
        raise RuntimeError("ambiguous label: refusing to touch unrelated contracts")
    if not matches:
        if receipt is not None or (directory / "creation_intent.json").exists():
            result = {"absent": True, "verified_at_utc": stamp(), "reason": reason,
                      "instance_id": receipt.get("instance_id") if receipt else None}
            save(directory / "destroyed.json", result)
            return result
        return {"not_created": True}
    row = matches[0]
    if receipt is not None and int(row["id"]) != receipt["instance_id"]:
        raise RuntimeError("contract identity mismatch")
    result = api(token, f"/v0/instances/{int(row['id'])}/", method="DELETE")
    log(directory, {"event": "destroy_requested", "id": row["id"], "reason": reason,
                    "success": bool(result.get("success"))})
    remaining = list_instances(token)
    absent = not any(int(r["id"]) == int(row["id"]) for r in remaining)
    if not absent:
        raise RuntimeError("DELETE not yet independently verified")
    result = {"instance_id": row["id"], "absent": True, "reason": reason,
              "verified_at_utc": stamp(), "account_credit_after": float(api(token, "/v0/users/current/")["credit"])}
    save(directory / "destroyed.json", result)
    return result


def watch(token, directory):
    directory.mkdir(parents=True, exist_ok=True)
    errors = 0
    while True:
        save(directory / "heartbeat.json", {"unix": time.time(), "at_utc": stamp()})
        if (directory / "destroyed.json").exists():
            return
        receipt_path = directory / "rental.json"
        try:
            if receipt_path.exists():
                receipt = json.loads(receipt_path.read_text())
                credit = float(api(token, "/v0/users/current/")["credit"])
                reason = stop_reason(receipt, credit, time.time())
                save(directory / "budget_status.json", {"at_utc": stamp(), "credit": credit,
                     "reason": reason, "remaining_seconds": receipt["destroy_by_unix"] - time.time()})
                if reason:
                    destroy(token, directory, reason)
                    return
            elif (directory / "creation_intent.json").exists():
                intent = json.loads((directory / "creation_intent.json").read_text())
                if time.time() - intent["created_unix"] > 120:
                    destroy(token, directory, "ambiguous_creation_without_receipt")
                    return
            errors = 0
        except Exception as exc:
            errors += 1
            log(directory, {"event": "watch_error", "error_type": type(exc).__name__, "consecutive": errors})
            if errors >= 3:
                try:
                    destroy(token, directory, "fail_closed_budget_api_errors")
                    return
                except Exception as destroy_exc:
                    log(directory, {"event": "destroy_retry", "error_type": type(destroy_exc).__name__})
        time.sleep(15)


def rent(token, directory):
    if (directory / "creation_intent.json").exists() or (directory / "rental.json").exists():
        raise RuntimeError("one-shot creation already attempted; never retry")
    heartbeat = json.loads((directory / "heartbeat.json").read_text())
    if time.time() - heartbeat["unix"] > 40:
        raise RuntimeError("independent watchdog is not live")
    if list_instances(token):
        raise RuntimeError("another Vast contract exists; refusing rental")
    user = api(token, "/v0/users/current/")
    credit = float(user["credit"])
    if credit < 8.0:
        raise RuntimeError("less than $8 credit; task preflight budget changed")
    query = {"gpu_name": {"eq": "L4"}, "num_gpus": {"eq": 4}, "type": "ondemand",
             "limit": 100, "order": [["dph_total", "asc"]]}
    offers = api(token, "/v0/bundles/", "POST", query).get("offers") or []
    choices = [r for r in offers if eligible(r)]
    if len(choices) != 1:
        raise RuntimeError("the authorized suitable offer is unavailable; stop")
    offer = choices[0]
    created = time.time()
    intent = {"created_unix": created, "at_utc": stamp(), "offer": offer, "query": query,
              "account_credit_before": credit, "label": LABEL,
              "hourly_with_disk": hourly(offer),
              "destroy_by_unix": deadline(created, credit, hourly(offer))}
    save(directory / "creation_intent.json", intent)
    payload = {"image": IMAGE, "disk": DISK_GB, "label": LABEL, "runtype": "ssh_direct"}
    result = api(token, f"/v0/asks/{OFFER_ID}/", "PUT", payload)
    if not result.get("success") or not result.get("new_contract"):
        raise RuntimeError("creation failed; the watchdog will reconcile; no second rental")
    receipt = {k: intent[k] for k in ("created_unix", "at_utc", "account_credit_before",
               "hourly_with_disk", "destroy_by_unix", "label")}
    receipt.update(instance_id=int(result["new_contract"]), offer_id=OFFER_ID, disk_gb=DISK_GB,
                   image=IMAGE, image_amd64_digest=IMAGE_DIGEST, create_payload=payload)
    save(directory / "rental.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("rent", "watch", "status", "destroy"))
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--env-file", type=Path, default=Path("/home/jcole75/arc2026/.env"))
    args = parser.parse_args()
    token = key(args.env_file)
    if args.action == "watch":
        watch(token, args.state_dir)
        return
    if args.action == "rent":
        result = rent(token, args.state_dir)
    elif args.action == "destroy":
        result = destroy(token, args.state_dir, "explicit_task_cleanup")
    else:
        result = {"at_utc": stamp(), "credit": api(token, "/v0/users/current/")["credit"],
                  "instances": [{k: r.get(k) for k in ("id", "label", "actual_status", "ssh_host",
                  "ssh_port", "public_ipaddr", "ports", "dph_total", "gpu_name", "num_gpus",
                  "status_msg", "start_date", "image_uuid", "disk_space")} for r in list_instances(token)]}
        save(args.state_dir / "provider_status.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
